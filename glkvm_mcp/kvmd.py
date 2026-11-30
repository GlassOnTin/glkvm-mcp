# glkvm-mcp: MCP server for a GL.iNet GLKVM (PiKVM kvmd fork) over HTTPS.
#
# Empirically verified protocol (GLKVM kvmd 4.82 fork, firmware quirk noted):
#   auth     POST /api/auth/login   form user=<u>&passwd=<p> -> {"ok":true,"result":{"token":...}}
#            endpoint auth: ?auth_token=<token> query param (also "token" header)
#   mouse    POST /api/hid/events/send_mouse_move?to_x=&to_y=        device int16 abs coords
#            POST /api/hid/events/send_mouse_button?button=left      no state -> press+release
#            POST /api/hid/events/send_mouse_wheel?delta_x=&delta_y= int8, -y scrolls down
#   keyboard POST /api/hid/events/send_key?key=KeyA&state=1|0        KeyboardEvent.code names
#            POST /api/hid/print                                     body=utf-8 text, server-side keysym typing
#            POST /api/hid/events/send_shortcut?keys=MetaLeft,KeyE   press-all, release-reverse
#            typing: /api/hid/print assumes a US target layout; on UK targets
#            it mangles text (" -> @, \ -> #) and ignores a layout= query
#            param. So text is typed client-side from a layout table
#            (see _LAYOUTS) via send_key; only unmapped chars use /api/hid/print.
#   video    GET  /streamer/snapshot                                 live JPEG of target display
#   state    GET  /api/hid, GET /api/hid/inactivity
#
# Absolute-mouse calibration (measured, +-1px):
#   The USB HID digitizer spans [-32768..32767] across the target's active desktop.
#   On a native 16:9 target, active_left_px = 0 and active_width_px = W.
#   When a 16:10 laptop panel (e.g. 1920x1200 or 2304x1440) is mirrored inside a
#   16:9 HDMI signal (1920x1080 or 2560x1440), symmetric pillarbox bars appear on
#   each side (e.g. 96px left/right -> active_width_px = 1728 = 0.90*W), and the OS
#   maps [-32768..32767] across [active_left_px, active_left_px + active_width_px].

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import ssl
import time
from typing import Any

import anyio
import anyio.lowlevel
import httpx
from PIL import Image as PILImage

HOST = os.environ.get("GLKVM_HOST", "glkvm.lan")
USER = os.environ.get("GLKVM_USER", "admin")
PASSWORD = os.environ.get("GLKVM_PASSWORD", "")
BASE = os.environ.get("GLKVM_BASE", f"https://{HOST}")
# Target machine's OS keyboard layout, used to synthesise text correctly:
# /api/hid/print assumes US unless a native kvmd keymap is configured.
LAYOUT = os.environ.get("GLKVM_KEYBOARD_LAYOUT", "uk").lower()
# Optional native kvmd keymap name (validated against GET /api/hid/keymaps and
# passed to POST /api/hid/print?keymap=...). Unset/empty preserves the
# client-side LAYOUT table path above.
KEYMAP = os.environ.get("GLKVM_KEYMAP", "").strip()

_MAX_TYPE_TEXT_CHARS = 9_000
_MAX_TYPE_TEXT_DELAY_S = 0.1
_MAX_TYPE_TEXT_OPERATION_TIMEOUT_S = 300.0
_KEY_RELEASE_TIMEOUT_S = 5.0
# GLKVM firmware 4.82 ignores `delay` on /api/hid/print unless `slow=1` is set
# (~30 ms per HID event); fast mode can drop characters on Windows targets.
_PRINT_EVENT_DELAY_FLOOR_S = 0.03
_PRINT_EVENTS_PER_CHAR_BUDGET = 10
_MAX_PRINT_CHUNK_CHARS = 900
_PRINT_CHUNK_TIMEOUT_S = 60.0

_TOKEN_FILE = os.path.expanduser(f"~/.cache/glkvm-mcp/{HOST}.token.json")

# Studio/limited-range HDMI black (BT.709 YCbCr 16..235 -> RGB ~16) + 4:2:0 JPEG ringing tolerance.
PILLARBOX_BLACK_MAX = 22
PILLARBOX_CHROMA_SPREAD_MAX = 8

# -- target-layout tables ---------------------------------------------------
# /api/hid/print does server-side keysym printing with a US layout baked
# in; GL firmware 4.82 accepts a layout= query param but ignores it. So we
# synthesise keys ourselves: send_key carries position codes (KeyboardEvent
# .code), and the target OS applies ITS layout to them.
#
# GL kvmd also knows the ISO 102nd key as "IntlBackslash"; on a UK Windows
# target one press types a real "\" (verified live) and shift+press "|", so
# the uk table covers \ and | through it.

_LETTERS = {
    **{chr(ord("a") + i): (f"Key{chr(ord('A') + i)}", False) for i in range(26)},
    **{chr(ord("A") + i): (f"Key{chr(ord('A') + i)}", True) for i in range(26)},
}

_UK_PUNCT = {
    " ": ("Space", False), "\t": ("Tab", False), "\n": ("Enter", False),
    "1": ("Digit1", False), "!": ("Digit1", True),
    "2": ("Digit2", False), '"': ("Digit2", True),
    "3": ("Digit3", False),   # UK shifted 3 is £ (non-ASCII, printer path)
    "4": ("Digit4", False), "$": ("Digit4", True),
    "5": ("Digit5", False), "%": ("Digit5", True),
    "6": ("Digit6", False), "^": ("Digit6", True),
    "7": ("Digit7", False), "&": ("Digit7", True),
    "8": ("Digit8", False), "*": ("Digit8", True),
    "9": ("Digit9", False), "(": ("Digit9", True),
    "0": ("Digit0", False), ")": ("Digit0", True),
    "-": ("Minus", False), "_": ("Minus", True),
    "=": ("Equal", False), "+": ("Equal", True),
    "[": ("BracketLeft", False), "{": ("BracketLeft", True),
    "]": ("BracketRight", False), "}": ("BracketRight", True),
    ";": ("Semicolon", False), ":": ("Semicolon", True),
    "'": ("Quote", False), "@": ("Quote", True),
    # UK: the ANSI backslash position carries # and ~
    "#": ("Backslash", False), "~": ("Backslash", True),
    # ISO 102nd key: UK Windows maps it to \ (shift: |)
    "\\": ("IntlBackslash", False), "|": ("IntlBackslash", True),
    ",": ("Comma", False), "<": ("Comma", True),
    ".": ("Period", False), ">": ("Period", True),
    "/": ("Slash", False), "?": ("Slash", True),
    "`": ("Backquote", False),   # UK shifted is ¬ (non-ASCII)
}

_US_PUNCT = {
    " ": ("Space", False), "\t": ("Tab", False), "\n": ("Enter", False),
    "1": ("Digit1", False), "!": ("Digit1", True),
    "2": ("Digit2", False), "@": ("Digit2", True),
    "3": ("Digit3", False), "#": ("Digit3", True),
    "4": ("Digit4", False), "$": ("Digit4", True),
    "5": ("Digit5", False), "%": ("Digit5", True),
    "6": ("Digit6", False), "^": ("Digit6", True),
    "7": ("Digit7", False), "&": ("Digit7", True),
    "8": ("Digit8", False), "*": ("Digit8", True),
    "9": ("Digit9", False), "(": ("Digit9", True),
    "0": ("Digit0", False), ")": ("Digit0", True),
    "-": ("Minus", False), "_": ("Minus", True),
    "=": ("Equal", False), "+": ("Equal", True),
    "[": ("BracketLeft", False), "{": ("BracketLeft", True),
    "]": ("BracketRight", False), "}": ("BracketRight", True),
    ";": ("Semicolon", False), ":": ("Semicolon", True),
    "'": ("Quote", False), '"': ("Quote", True),
    "\\": ("Backslash", False), "|": ("Backslash", True),
    ",": ("Comma", False), "<": ("Comma", True),
    ".": ("Period", False), ">": ("Period", True),
    "/": ("Slash", False), "?": ("Slash", True),
    "`": ("Backquote", False), "~": ("Backquote", True),
}

_LAYOUTS = {
    "uk": {**_LETTERS, **_UK_PUNCT},
    "us": {**_LETTERS, **_US_PUNCT},
}


def detect_horizontal_pillarbox(img: PILImage.Image) -> tuple[int, int]:
    """Detect symmetric horizontal pillarbox bars (e.g. 16:10 panel mirrored in 16:9 HDMI).

    Returns (active_left_px, active_width_px). Returns (0, w) when no symmetric bars exist."""
    import numpy as np

    w, h = img.width, img.height
    if w < 64 or h < 64:
        return (0, max(0, w))
    sample_ys = [min(h - 1, max(0, int((i + 0.5) * h / 16))) for i in range(16)]
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    rows = np.asarray(rgb, dtype=np.int16)[sample_ys, :, :3]  # (16, w, 3)
    max_ch = rows.max(axis=2)
    min_ch = rows.min(axis=2)
    col_black = ((max_ch <= PILLARBOX_BLACK_MAX) & ((max_ch - min_ch) <= PILLARBOX_CHROMA_SPREAD_MAX)).all(axis=0)

    max_margin = int(w * 0.20)
    left_bar = 0
    while left_bar < max_margin and bool(col_black[left_bar]):
        left_bar += 1
    right_bar = 0
    while right_bar < max_margin and bool(col_black[w - 1 - right_bar]):
        right_bar += 1

    min_margin = max(8, int(w * 0.02))
    tolerance = max(6, int(w * 0.005))
    if left_bar >= min_margin and right_bar >= min_margin and abs(left_bar - right_bar) <= tolerance:
        margin = min(left_bar, right_bar)
        active_w = w - 2 * margin
        if active_w > w // 2:
            return (margin, active_w)
    return (0, w)


def v_from_px_x(
    x: float,
    w: int,
    active_left_px: int = 0,
    active_width_px: int | None = None,
) -> int:
    span = max(1, active_width_px if active_width_px is not None else w)
    return max(-32768, min(32767, round((x - active_left_px) * 65535 / span) - 32768))


def v_from_px_y(y: float, h: int) -> int:
    return max(-32768, min(32767, round(y * 65535 / max(1, h)) - 32768))


def px_from_v(
    vx: int,
    vy: int,
    w: int,
    h: int,
    active_left_px: int = 0,
    active_width_px: int | None = None,
) -> tuple[float, float]:
    span = max(1, active_width_px if active_width_px is not None else w)
    x = active_left_px + span * (vx + 32768) / 65535
    y = h * (vy + 32768) / 65535
    return (x, y)


class GlkvmError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _validate_key_name(key: str) -> str:
    if not isinstance(key, str) or not key or any(ch.isspace() for ch in key):
        raise GlkvmError(f"invalid key name: {key!r}")
    return key


class GlkvmClient:
    """Async HTTP driver for the GLKVM kvmd API. All coordinates are target-screen px."""

    def __init__(self) -> None:
        self._http: httpx.AsyncClient | None = None
        self._ssl = ssl._create_unverified_context()
        self._token: str | None = None
        self._login_lock = asyncio.Lock()
        self._w = 2560
        self._h = 1440
        self._active_left_px = 0
        self._active_width_px = 2560
        self._geometry_initialized = False
        self._inactivity_supported: bool | None = None
        self.last_input_ts = 0.0  # time of last HID event WE sent
        self._motion_ref: tuple[float, list[float]] | None = None

    # -- plumbing ----------------------------------------------------------

    async def client(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                base_url=BASE, verify=self._ssl, timeout=httpx.Timeout(20.0),
            )
        return self._http

    async def login(self, force: bool = False) -> str:
        if not PASSWORD:
            raise GlkvmError("set GLKVM_PASSWORD (device web-admin password) in the server env")
        async with self._login_lock:
            if not force and self._token:
                return self._token
            if not force:
                tok = self._load_token_file()
                if tok:
                    self._token = tok
                    return tok
            if force:
                self._inactivity_supported = None
            http = await self.client()
            r = await http.post("/api/auth/login", data={"user": USER, "passwd": PASSWORD})
            r.raise_for_status()
            j = r.json()
            if not j.get("ok"):
                raise GlkvmError(f"login failed: {j.get('message') or j}")
            self._token = j["result"]["token"]
            self._save_token_file(self._token)
            return self._token

    def _token_file(self) -> str:
        d = os.path.expanduser("~/.cache/glkvm-mcp")
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, f"{HOST}.token.json")

    def _load_token_file(self) -> str | None:
        try:
            with open(self._token_file()) as f:
                j = json.load(f)
            tok = j.get("token")
            return tok if isinstance(tok, str) and len(tok) >= 32 else None
        except Exception:
            return None

    def _save_token_file(self, tok: str) -> None:
        try:
            with open(self._token_file(), "w") as f:
                json.dump({"token": tok, "ts": time.time()}, f)
        except Exception:
            pass

    async def request(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        raw_content: bytes | None = None,
        files: dict[str, Any] | None = None,
        timeout_s: float | None = None,
        _retry: bool = True,
    ) -> httpx.Response:
        tok = await self.login()
        http = await self.client()
        q = dict(query or {})
        q.setdefault("auth_token", tok)
        kw: dict[str, Any] = {}
        if data is not None:
            kw["data"] = data
        if json_body is not None:
            # Some GL-fork endpoints (e.g. /api/hid/set_jiggler_schedule) read
            # request.json and 500 on a form body; send a real JSON body for those.
            kw["json"] = json_body
        if raw_content is not None:
            kw["content"] = raw_content
        if files is not None:
            kw["files"] = files
        if timeout_s is not None:
            kw["timeout"] = httpx.Timeout(timeout_s)
        r = await http.request(method, path, params=q, headers={"token": tok}, **kw)
        if r.status_code == 401 and _retry:
            await self.login(force=True)
            return await self.request(method, path, query=query, data=data,
                                      json_body=json_body, raw_content=raw_content,
                                      files=files, timeout_s=timeout_s, _retry=False)
        if r.status_code == 403 and _retry and "ForbiddenError" in r.text:
            # GL fork: an unknown but format-valid token returns 403
            # ForbiddenError (kvmd restart invalidates the cached token;
            # genuinely denied permissions come back 401 or 400 instead).
            await self.login(force=True)
            return await self.request(method, path, query=query, data=data,
                                      json_body=json_body, raw_content=raw_content,
                                      files=files, timeout_s=timeout_s, _retry=False)
        if r.status_code >= 400:
            snippet = r.text[:200]
            raise GlkvmError(
                f"{method} {path} -> {r.status_code}: {snippet}",
                status_code=r.status_code,
            )
        return r

    async def get_json(self, path: str, *, query: dict[str, Any] | None = None) -> Any:
        r = await self.request("GET", path, query=query)
        return r.json()

    async def post_ok(
        self,
        path: str,
        *,
        query: dict[str, Any] | None = None,
        raw_content: bytes | None = None,
        timeout_s: float | None = None,
    ) -> dict:
        r = await self.request(
            "POST",
            path,
            query=query,
            raw_content=raw_content,
            timeout_s=timeout_s,
        )
        try:
            j = r.json()
        except Exception:
            j = {"ok": r.is_success}
        if isinstance(j, dict) and j.get("ok") is False:
            raise GlkvmError(f"{path}: {j.get('message') or j}")
        return j if isinstance(j, dict) else {"ok": True}

    # -- keyboard ----------------------------------------------------------

    async def key_down(self, key: str) -> None:
        key = _validate_key_name(key)
        await self.post_ok("/api/hid/events/send_key", query={"key": key, "state": 1})
        self.last_input_ts = time.time()

    async def key_up(self, key: str) -> None:
        key = _validate_key_name(key)
        await self.post_ok("/api/hid/events/send_key", query={"key": key, "state": 0})
        self.last_input_ts = time.time()

    async def key_tap(self, key: str, hold_s: float = 0.03) -> None:
        key = _validate_key_name(key)
        primary_error: BaseException | None = None
        try:
            await self.key_down(key)
            if hold_s > 0:
                await asyncio.sleep(hold_s)
        except BaseException as exc:
            primary_error = exc

        cleanup_error: BaseException | None = None
        cleanup_signal: BaseException | None = None
        cleanup_timed_out = False
        with anyio.move_on_after(_KEY_RELEASE_TIMEOUT_S, shield=True) as cleanup:
            try:
                await self.key_up(key)
            except BaseException as exc:
                if cleanup.cancel_called:
                    cleanup_timed_out = True
                elif isinstance(exc, Exception):
                    cleanup_error = exc
                else:
                    cleanup_signal = exc

        if primary_error is not None:
            raise primary_error
        if cleanup_signal is not None:
            raise cleanup_signal
        await anyio.lowlevel.checkpoint_if_cancelled()
        if cleanup_timed_out:
            raise GlkvmError(
                f"key release timed out after pressing {key}; inspect target keyboard state"
            )
        if cleanup_error is not None:
            raise GlkvmError(
                f"key release failed after pressing {key}: {cleanup_error}"
            ) from cleanup_error

    async def key_combo(self, keys: list[str], hold_s: float = 0.06) -> None:
        """Press all keys (e.g. MetaLeft+KeyE), release in reverse.

        Uses a bounded, cancellation-shielded cleanup so interrupted presses
        still attempt a reverse-order release of every attempted key."""
        if not isinstance(keys, list):
            raise GlkvmError("keys must be a list of key names")
        validated = [_validate_key_name(k) for k in keys]
        if not validated:
            return

        attempted: list[str] = []
        primary_error: BaseException | None = None
        try:
            for k in validated:
                # Record before awaiting so a timed-out/cancelled press is still released.
                attempted.append(k)
                await self.key_down(k)
                await asyncio.sleep(0.02)
            if hold_s > 0:
                await asyncio.sleep(hold_s)
        except BaseException as exc:
            primary_error = exc

        cleanup_error: BaseException | None = None
        cleanup_signal: BaseException | None = None
        cleanup_timed_out = False
        pending = attempted.copy()
        with anyio.move_on_after(_KEY_RELEASE_TIMEOUT_S, shield=True) as cleanup:
            while pending:
                k = pending.pop()
                try:
                    await self.key_up(k)
                except BaseException as exc:
                    if cleanup.cancel_called:
                        cleanup_timed_out = True
                        break
                    if isinstance(exc, Exception):
                        if cleanup_error is None:
                            cleanup_error = exc
                    elif cleanup_signal is None:
                        cleanup_signal = exc
                if pending:
                    try:
                        await asyncio.sleep(0.02)
                    except BaseException as exc:
                        if cleanup.cancel_called:
                            cleanup_timed_out = True
                            break
                        if isinstance(exc, Exception):
                            if cleanup_error is None:
                                cleanup_error = exc
                        elif cleanup_signal is None:
                            cleanup_signal = exc

        if primary_error is not None:
            raise primary_error
        if cleanup_signal is not None:
            raise cleanup_signal
        await anyio.lowlevel.checkpoint_if_cancelled()
        if cleanup_timed_out:
            raise GlkvmError(
                "key combo release timed out; inspect target keyboard state before retrying"
            )
        if cleanup_error is not None:
            raise GlkvmError(
                f"key combo release failed: {cleanup_error}"
            ) from cleanup_error

    def _validate_type_text(self, text: str, delay: float) -> None:
        if not 0.0 <= delay <= _MAX_TYPE_TEXT_DELAY_S:
            raise GlkvmError(f"typing delay must be in 0..{_MAX_TYPE_TEXT_DELAY_S}s")
        if len(text) > _MAX_TYPE_TEXT_CHARS:
            raise GlkvmError(
                f"typing request exceeds {_MAX_TYPE_TEXT_CHARS} character limit"
            )
        try:
            text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise GlkvmError("typing request contains invalid Unicode") from exc

    async def keymaps(self) -> list[str]:
        """Return advertised native kvmd keymap names from GET /api/hid/keymaps."""
        j = await self.get_json("/api/hid/keymaps")
        if not isinstance(j, dict) or j.get("ok") is not True:
            raise GlkvmError("keyboard keymap list unavailable")
        result = j.get("result")
        km = result.get("keymaps") if isinstance(result, dict) else None
        available = km.get("available") if isinstance(km, dict) else None
        if not isinstance(available, list) or not all(isinstance(n, str) for n in available):
            raise GlkvmError("keyboard keymap list malformed")
        return available

    async def _validate_native_keymap(self, keymap: str) -> None:
        available = await self.keymaps()
        if keymap not in available:
            raise GlkvmError(
                f"configured keyboard keymap {keymap!r} is not advertised by kvmd "
                f"(available: {', '.join(available[:12])})"
            )

    async def _require_keyboard_ready(self) -> None:
        """Require keyboard online with CapsLock off before native keymap printing."""
        j = await self.get_json("/api/hid")
        result = j.get("result") if isinstance(j, dict) else None
        keyboard = result.get("keyboard") if isinstance(result, dict) else None
        leds = keyboard.get("leds") if isinstance(keyboard, dict) else None
        caps = leds.get("caps") if isinstance(leds, dict) else None
        if (
            not isinstance(j, dict)
            or j.get("ok") is not True
            or not isinstance(keyboard, dict)
            or keyboard.get("online") is not True
            or type(caps) is not bool
            or caps
        ):
            raise GlkvmError(
                "keyboard must be online with CapsLock off for native keymap typing"
            )

    async def _print_chunks(
        self,
        text: str,
        *,
        delay: float,
        keymap: str | None = None,
    ) -> None:
        """Send UTF-8 text to /api/hid/print with slow pacing and bounded chunks."""
        effective_delay = max(delay, _PRINT_EVENT_DELAY_FLOOR_S)
        char_budget = effective_delay * _PRINT_EVENTS_PER_CHAR_BUDGET
        chunk_size = min(
            _MAX_PRINT_CHUNK_CHARS,
            max(1, int((_PRINT_CHUNK_TIMEOUT_S - 5.0) / char_budget)),
        )
        chunks = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
        estimated_total = 15.0 + len(text) * char_budget + len(chunks) * 5.0
        if estimated_total > _MAX_TYPE_TEXT_OPERATION_TIMEOUT_S:
            raise GlkvmError("typing request exceeds the operation time limit")

        for chunk in chunks:
            timeout_s = min(
                _PRINT_CHUNK_TIMEOUT_S,
                max(20.0, 5.0 + len(chunk) * char_budget),
            )
            query: dict[str, Any] = {
                "delay": effective_delay,
                "slow": 1,
            }
            if keymap:
                query["keymap"] = keymap
            await self.post_ok(
                "/api/hid/print",
                query=query,
                raw_content=chunk.encode("utf-8"),
                timeout_s=timeout_s,
            )

    async def type_text(
        self,
        text: str,
        delay: float = 0.004,
        *,
        keymap: str | None = None,
    ) -> None:
        """Type text on the target.

        When `keymap` (or env `GLKVM_KEYMAP`) is configured, validates the name
        against GET /api/hid/keymaps, requires the keyboard to be online with
        CapsLock off, and forwards UTF-8 to kvmd's /api/hid/print with slow
        pacing (slow=1, delay>=0.03s).

        Otherwise, types mapped characters via send_key position codes using
        GLKVM_KEYBOARD_LAYOUT (default 'uk') with ShiftLeft coalesced across
        runs, falling back to paced /api/hid/print for unmapped characters."""
        self._validate_type_text(text, delay)
        effective_keymap = (keymap if keymap is not None else KEYMAP).strip() or None
        if effective_keymap is not None:
            await self._validate_native_keymap(effective_keymap)
            await self._require_keyboard_ready()
            if not text:
                return
            await self._print_chunks(text, delay=delay, keymap=effective_keymap)
            self.last_input_ts = time.time()
            return

        if not text:
            return
        tbl = _LAYOUTS[LAYOUT]
        runs: list[tuple[bool, str]] = []
        buf, mapped = "", None
        for ch in text:
            if mapped is None or (ch in tbl) == mapped:
                buf += ch
                mapped = ch in tbl
            else:
                runs.append((mapped, buf))
                buf, mapped = ch, ch in tbl
        if buf:
            runs.append((mapped, buf))
        shift = "ShiftLeft"
        shift_held = False
        try:
            for is_mapped, chunk in runs:
                if not is_mapped:
                    if shift_held:
                        await self.key_up(shift)
                        shift_held = False
                    await self._print_chunks(chunk, delay=delay, keymap=None)
                    continue
                for ch in chunk:
                    code, sh = tbl[ch]
                    if sh != shift_held:
                        if sh:
                            await self.key_down(shift)
                        else:
                            await self.key_up(shift)
                        shift_held = sh
                    await self.key_tap(code, hold_s=max(0.0, delay / 2))
                    if delay > 0:
                        await asyncio.sleep(delay)
        finally:
            if shift_held:
                with anyio.move_on_after(_KEY_RELEASE_TIMEOUT_S, shield=True):
                    try:
                        await self.key_up(shift)
                    except Exception:
                        pass
        self.last_input_ts = time.time()

    # -- mouse ---------------------------------------------------------------

    async def mouse_move(self, x: float, y: float) -> tuple[int, int]:
        vx = v_from_px_x(x, self._w, self._active_left_px, self._active_width_px)
        vy = v_from_px_y(y, self._h)
        await self.post_ok("/api/hid/events/send_mouse_move",
                           query={"to_x": vx, "to_y": vy})
        self.last_input_ts = time.time()
        return (vx, vy)

    async def mouse_button(self, button: str, state: bool) -> None:
        await self.post_ok("/api/hid/events/send_mouse_button",
                           query={"button": button, "state": 1 if state else 0})
        self.last_input_ts = time.time()

    async def mouse_click(self, x: float | None = None, y: float | None = None,
                          button: str = "left") -> None:
        if x is not None or y is not None:
            await self.mouse_move(x, y)
            await asyncio.sleep(0.02)
        await self.post_ok("/api/hid/events/send_mouse_button", query={"button": button})
        self.last_input_ts = time.time()

    async def scroll(self, notches: int = 3, direction: str = "down") -> None:
        step = 3  # measured: device y=-3 == one wheel notch down
        per = {"down": (0, -step), "up": (0, step), "right": (step, 0), "left": (-step, 0)}[direction]
        for _ in range(abs(notches)):
            await self.post_ok("/api/hid/events/send_mouse_wheel",
                               query={"delta_x": per[0], "delta_y": per[1]})
            await asyncio.sleep(0.03)
        self.last_input_ts = time.time()

    # -- MSD / mass-storage file transfer -------------------------------------

    async def _authed_params(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        tok = await self.login()
        q = {"auth_token": tok}
        q.update(extra or {})
        return q

    async def msd_write_image(self, local_path: str, image: str) -> int:
        """Upload a local disk image into MSD storage (kvmd stores disk images,
        not files - wrap files in a FAT image first). Streams the file in 1 MiB
        chunks. Returns bytes written."""
        size = os.path.getsize(local_path)
        if size <= 0:
            raise GlkvmError(f"empty image file: {local_path}")
        tok = await self.login()
        http = await self.client()
        q = await self._authed_params({"image": image, "remove_incomplete": True})
        # manual Content-Length because generator content has no length
        headers = {"token": tok, "Content-Length": str(size)}

        async def chunks():
            f = await asyncio.to_thread(open, local_path, "rb")
            try:
                while True:
                    b = await asyncio.to_thread(f.read, 1 << 20)
                    if not b:
                        break
                    yield b
            finally:
                await asyncio.to_thread(f.close)

        r = await http.request("POST", "/api/msd/write", params=q, headers=headers,
                               content=chunks())
        if r.status_code == 401:
            await self.login(force=True)
            return await self.msd_write_image(local_path, image)
        if r.status_code >= 400:
            raise GlkvmError(f"msd/write -> {r.status_code}: {r.text[:200]}")
        j = r.json()
        written = int(j.get("result", {}).get("image", {}).get("written", -1))
        if written != size:
            raise GlkvmError(f"msd/write wrote {written} of {size}")
        return written

    async def msd_download_image(self, image: str, out_path: str,
                                 compress: str = "zstd") -> int:
        """Stream an MSD image back to a local file ("reversed" transfer).
        compress: "" (raw), "zstd" or "lzma". Returns bytes written."""
        tok = await self.login()
        http = await self.client()
        q = await self._authed_params({"image": image, "compress": compress})
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        total = 0
        async with http.stream("GET", "/api/msd/read", params=q,
                               headers={"token": tok}) as r:
            if r.status_code == 401:
                await self.login(force=True)
                return await self.msd_download_image(image, out_path, compress)
            if r.status_code >= 400:
                body = (await r.aread()).decode(errors="replace")[:200]
                raise GlkvmError(f"msd/read -> {r.status_code}: {body}")
            with open(out_path, "wb") as f:
                async for chunk in r.aiter_bytes(1 << 20):
                    f.write(chunk)
                    total += len(chunk)
        return total

    async def msd_connect(self, image: str | None = None, cdrom: bool = False,
                          rw: bool = False, connected: bool = True) -> dict:
        """Attach a stored image to the target as a USB drive (cdrom=False),
        or detach (connected=False). GL fork has both a cdrom drive and an rw
        partition drive; params land on the active one."""
        if image is None or not connected:
            return await self.post_ok("/api/msd/set_connected",
                                      query={"connected": 1 if connected else 0})
        await self.post_ok("/api/msd/set_params",
                           query={"image": image, "cdrom": 1 if cdrom else 0,
                                  "rw": 1 if rw else 0})
        return await self.post_ok("/api/msd/set_connected", query={"connected": 1})

    async def msd_state(self) -> dict:
        st = await self.get_json("/api/msd")
        return st.get("result", st) if isinstance(st, dict) else st

    async def msd_remove(self, image: str) -> None:
        await self.post_ok("/api/msd/remove", query={"image": image})
        # note: GL fork's state listing may briefly keep showing the removed
        # image (state-cache race observed); re-check after ~1s if needed.

    def _update_frame_geometry(self, img: PILImage.Image) -> None:
        same_res = self._geometry_initialized and (img.width, img.height) == (self._w, self._h)
        left, active_w = detect_horizontal_pillarbox(img)
        if same_res and abs(left - self._active_left_px) <= 2 and abs(active_w - self._active_width_px) <= 4:
            return
        self._w, self._h = img.width, img.height
        self._active_left_px = left
        self._active_width_px = active_w
        self._geometry_initialized = True

    async def snapshot(self) -> tuple[PILImage.Image, str]:
        r = await self.request("GET", "/streamer/snapshot")
        img = PILImage.open(io.BytesIO(r.content))
        img.load()
        self._update_frame_geometry(img)
        sha = hashlib.sha256(r.content).hexdigest()[:12]
        return (img, sha)

    @property
    def resolution(self) -> tuple[int, int]:
        return (self._w, self._h)

    @property
    def active_bounds(self) -> tuple[int, int]:
        return (self._active_left_px, self._active_width_px)

    # -- video state / EDID ---------------------------------------------------

    async def video_state(self) -> dict:
        """HDMI/capture state from the streamer API: signal, resolution, fps."""
        j = await self.get_json("/api/streamer")
        st = (j.get("result") or {}).get("streamer") or {} if isinstance(j, dict) else {}
        src = st.get("source") or {}
        return {
            "signal": (st.get("hdmi") or {}).get("signal"),
            "resolution": src.get("real_resolution"),
            "fps": src.get("captured_fps"),
        }

    async def edid_get(self) -> str:
        """Current configured EDID preset, e.g. "E2560x1440" ("" = device default)."""
        j = await self.get_json("/api/upgrade/get_edid")
        if isinstance(j, dict):
            r = j.get("result")
            r = r if isinstance(r, dict) else j
            v = r.get("edid")
            return v if isinstance(v, str) else ""
        return ""

    async def edid_set(self, value: str) -> dict:
        """Re-apply an EDID preset (Settings > Device Identity > EDID in the GL
        UI). POST /api/upgrade/edid as multipart form field "edid" - the browser
        UI sends the same FormData. Returns the parsed JSON response."""
        r = await self.request("POST", "/api/upgrade/edid", files={"edid": (None, value)})
        try:
            j = r.json()
        except Exception:
            j = {"status": r.status_code, "text": r.text[:200]}
        return j

    async def edid_prod(self, timeout_s: float = 15.0) -> dict:
        """Re-emit the current EDID preset to pulse HPD and wake a target whose
        GPU dropped its HDMI output (seen after KVM reboots: Windows still shows
        'duplicate' on, but no signal reaches the KVM). Equivalent to flicking
        the EDID setting in the GL web UI. Polls up to timeout_s for the signal
        to return."""
        before = await self.video_state()
        cur = await self.edid_get()
        value = cur or "E2560x1440"  # GL default preset for this model (RM10)
        resp = await self.edid_set(value)
        after = await self.video_state()
        deadline = time.time() + timeout_s
        polls = 0
        while not after.get("signal") and time.time() < deadline:
            await asyncio.sleep(2)
            after = await self.video_state()
            polls += 1
        return {"ok": bool(after.get("signal")),
                "edid": f"{value[:16]}.. ({len(value)} hex chars)",
                "edid_reapplied_same_blob": cur == value,
                "before": before, "after": after, "polls": polls, "response": resp}

    # -- state / activity --------------------------------------------------------

    async def inactivity(self) -> float:
        j = await self.get_json("/api/hid/inactivity")
        return float(j.get("inactivity", -1))

    async def hid_state(self) -> dict:
        j = await self.get_json("/api/hid")
        return j.get("result", j) if isinstance(j, dict) else j

    async def jiggler_state(self) -> dict:
        """The GL-fork mouse jiggler {enabled, active, interval, schedule} from
        GET /api/hid. Empty dict on firmware that does not expose it."""
        return (await self.hid_state()).get("jiggler", {}) or {}

    async def set_jiggler_schedule(self, periods: list[dict]) -> dict:
        """Persist + activate a jiggler schedule (list of {start,end} HH:MM
        day-windows). JSON-body endpoint; survives reboots, unlike the web-UI
        button state which is runtime-only."""
        r = await self.request("POST", "/api/hid/set_jiggler_schedule",
                               json_body={"periods": periods})
        return r.json()

    async def motion_probe(self, span_s: float = 1.2, n: int = 3) -> dict:
        """Fraction of changed pixels between consecutive downscaled frames."""
        import numpy as np

        frames: list[np.ndarray] = []
        t0 = time.time()
        for _ in range(n):
            img, _ = await self.snapshot()
            g = img.convert("L").resize((160, 90))
            frames.append(np.asarray(g, dtype=np.int16))
            if len(frames) < n:
                await asyncio.sleep(max(0.0, (span_s / (n - 1)) - 0.05))
        diffs = []
        for a, b in zip(frames, frames[1:]):
            diffs.append(float((abs(b - a) > 24).mean()))
        return {"span_s": round(time.time() - t0, 2), "diffs": [round(d, 5) for d in diffs]}

    async def interference_check(self) -> dict:
        """Detect concurrent human input.

        Preferred signal is kvmd's HID inactivity counter (any input - ours, a
        human's physical KVM input, or another kvmd client like the browser UI).
        The GL firmware 404s that endpoint, so the fallback is screen motion:
        frames changing while this tool was idle (quiet) imply an active person
        or another client on the target.

        The KVM's own mouse jiggler confounds both signals: it sends HID events
        (resetting the inactivity counter) and moves the cursor (screen motion).
        When it is active we report its state and avoid blaming it for a human."""
        inact: float | None = None
        if self._inactivity_supported is not False:
            try:
                inact = await self.inactivity()
                self._inactivity_supported = True
            except Exception as e:
                if isinstance(e, GlkvmError) and e.status_code == 404:
                    self._inactivity_supported = False
        try:
            jig = await self.jiggler_state()
        except Exception:
            jig = {}
        jig_active = bool(jig.get("active"))
        quiet = time.time() - self.last_input_ts
        out: dict[str, Any] = {
            "hid_inactivity_s": round(inact, 1) if inact is not None and inact >= 0 else None,
            "mcp_quiet_s": round(quiet, 1),
        }
        if jig:
            out["jiggler"] = {"active": jig.get("active"), "enabled": jig.get("enabled"),
                              "interval": jig.get("interval")}
        if inact is not None:
            if jig_active:
                # The jiggler itself sends HID events, so a low counter is expected
                # and is not evidence of a person; don't raise a false warning.
                out["verdict"] = ("HID inactivity counter includes the KVM's own jiggler "
                                  "events; not a reliable human-input signal while active")
                out["warning"] = False
                return out
            foreign = quiet > 3.0 and inact < 3.0
            out["verdict"] = ("foreign HID input detected (not from this tool)" if foreign
                              else "quiet (no input outside this tool in the last few seconds)")
            out["warning"] = foreign
            return out
        # screen-motion fallback
        motion = await self.motion_probe(span_s=1.0, n=2)
        top = max(motion["diffs"], default=0.0)
        out["screen"] = {"changed_frac": round(top, 4)}
        # screen visibly moving while this tool has been idle >3s -> someone else
        foreign = quiet > 3.0 and top > 0.004  # >0.4% of a 160x90 thumbnail changed
        if foreign:
            verdict = ("target screen is moving while this tool is idle - a human "
                       "or another KVM client may be working on it")
            if jig_active:
                verdict += ("; the KVM jiggler is active and explains cursor wobble, "
                            "but not larger screen changes")
            out["verdict"] = verdict
        elif quiet <= 3.0:
            out["verdict"] = "recent tool input; motion is probably ours"
        else:
            out["verdict"] = "quiet (screen static while this tool is idle)"
        out["warning"] = foreign
        return out