from __future__ import annotations

import json
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np
from PIL import Image as PILImage

from glkvm_mcp import kvmd, server, vision


def _make_frame(w: int, h: int, bar_px: int = 0, bar_rgb=(16, 16, 16), body_rgb=(40, 44, 52)) -> PILImage.Image:
    arr = np.full((h, w, 3), body_rgb, dtype=np.uint8)
    if bar_px > 0:
        arr[:, :bar_px] = bar_rgb
        arr[:, w - bar_px:] = bar_rgb
    return PILImage.fromarray(arr, mode="RGB")


class PillarboxAndGeometryTests(unittest.TestCase):
    def test_native_16_9_uses_full_frame_width(self):
        img = _make_frame(2560, 1440, bar_px=0)
        left, active_w = kvmd.detect_horizontal_pillarbox(img)
        self.assertEqual((left, active_w), (0, 2560))
        self.assertEqual(kvmd.v_from_px_x(0, 2560, left, active_w), -32768)
        self.assertGreater(kvmd.v_from_px_x(64, 2560, left, active_w), -32768)
        self.assertEqual(kvmd.v_from_px_x(2560, 2560, left, active_w), 32767)

    def test_16_10_pillarboxed_in_1080p_detects_studio_black_bars(self):
        img = _make_frame(1920, 1080, bar_px=96, bar_rgb=(16, 16, 16))
        left, active_w = kvmd.detect_horizontal_pillarbox(img)
        self.assertEqual((left, active_w), (96, 1728))
        self.assertEqual(kvmd.v_from_px_x(96, 1920, left, active_w), -32768)
        self.assertEqual(kvmd.v_from_px_x(1824, 1920, left, active_w), 32767)
        rx, ry = kvmd.px_from_v(0, 0, 1920, 1080, left, active_w)
        self.assertAlmostEqual(rx, 960.0, delta=1.0)
        self.assertAlmostEqual(ry, 540.0, delta=1.0)

    def test_pillarbox_hysteresis_ignores_1px_jpeg_ringing(self):
        c = kvmd.GlkvmClient()
        c._update_frame_geometry(_make_frame(1920, 1080, bar_px=96))
        self.assertEqual(c.active_bounds, (96, 1728))
        # 1px JPEG ringing on next tick must not shift active_bounds
        c._update_frame_geometry(_make_frame(1920, 1080, bar_px=95))
        self.assertEqual(c.active_bounds, (96, 1728))
        # Genuine transition to full-width 16:9 updates immediately
        c._update_frame_geometry(_make_frame(1920, 1080, bar_px=0))
        self.assertEqual(c.active_bounds, (0, 1920))


class ClientBehaviourTests(unittest.IsolatedAsyncioTestCase):
    async def test_type_text_coalesces_shift_across_uppercase_run(self):
        c = kvmd.GlkvmClient()
        events: list[tuple[str, int]] = []

        async def fake_post_ok(path: str, *, query=None, raw_content=None, timeout_s=None):
            if path == "/api/hid/events/send_key":
                events.append((query["key"], query["state"]))
            return {"ok": True}

        c.post_ok = fake_post_ok  # type: ignore[method-assign]
        await c.type_text("AZa", delay=0.0)
        self.assertEqual(
            events,
            [
                ("ShiftLeft", 1),
                ("KeyA", 1),
                ("KeyA", 0),
                ("KeyZ", 1),
                ("KeyZ", 0),
                ("ShiftLeft", 0),
                ("KeyA", 1),
                ("KeyA", 0),
            ],
        )

    async def test_inactivity_404_is_cached_and_non_404_is_not(self):
        c = kvmd.GlkvmClient()
        inact_calls = 0

        async def fake_inactivity_500():
            nonlocal inact_calls
            inact_calls += 1
            raise kvmd.GlkvmError("GET /api/hid/inactivity -> 500: error 404 in body", status_code=500)

        c.inactivity = fake_inactivity_500  # type: ignore[method-assign]
        c.motion_probe = AsyncMock(return_value={"span_s": 0.1, "diffs": [0.0]})  # type: ignore[method-assign]
        await c.interference_check()
        await c.interference_check()
        self.assertEqual(inact_calls, 2)
        self.assertIsNone(c._inactivity_supported)

        async def fake_inactivity_404():
            nonlocal inact_calls
            inact_calls += 1
            raise kvmd.GlkvmError("GET /api/hid/inactivity -> 404: Not Found", status_code=404)

        c.inactivity = fake_inactivity_404  # type: ignore[method-assign]
        await c.interference_check()
        await c.interference_check()
        self.assertEqual(inact_calls, 3)
        self.assertFalse(c._inactivity_supported)

    async def test_unmapped_print_fallback_uses_slow_mode_and_delay_floor(self):
        c = kvmd.GlkvmClient()
        print_calls: list[tuple[dict, bytes]] = []

        async def fake_post_ok(path: str, *, query=None, raw_content=None, timeout_s=None):
            if path == "/api/hid/print":
                print_calls.append((dict(query or {}), raw_content or b""))
            return {"ok": True}

        c.post_ok = fake_post_ok  # type: ignore[method-assign]
        await c.type_text("£", delay=0.004)
        self.assertEqual(len(print_calls), 1)
        query, body = print_calls[0]
        self.assertEqual(query["slow"], 1)
        self.assertGreaterEqual(query["delay"], 0.03)
        self.assertNotIn("keymap", query)
        self.assertEqual(body, "£".encode("utf-8"))

    async def test_native_keymap_validates_keymaps_and_caps_and_sends_slow_print(self):
        c = kvmd.GlkvmClient()
        print_calls: list[tuple[dict, bytes]] = []

        async def fake_get_json(path: str, *, query=None):
            if path == "/api/hid/keymaps":
                return {"ok": True, "result": {"keymaps": {"available": ["en-us", "en-gb", "de"]}}}
            if path == "/api/hid":
                return {"ok": True, "result": {"keyboard": {"online": True, "leds": {"caps": False}}}}
            raise AssertionError(f"unexpected GET {path}")

        async def fake_post_ok(path: str, *, query=None, raw_content=None, timeout_s=None):
            if path == "/api/hid/print":
                print_calls.append((dict(query or {}), raw_content or b""))
            return {"ok": True}

        c.get_json = fake_get_json  # type: ignore[method-assign]
        c.post_ok = fake_post_ok  # type: ignore[method-assign]
        await c.type_text("Hello £", delay=0.004, keymap="en-gb")
        self.assertEqual(len(print_calls), 1)
        query, body = print_calls[0]
        self.assertEqual(query["keymap"], "en-gb")
        self.assertEqual(query["slow"], 1)
        self.assertGreaterEqual(query["delay"], 0.03)
        self.assertEqual(body, "Hello £".encode("utf-8"))

    async def test_native_keymap_rejects_capslock_on_or_unknown_keymap(self):
        c = kvmd.GlkvmClient()

        async def fake_get_json_caps(path: str, *, query=None):
            if path == "/api/hid/keymaps":
                return {"ok": True, "result": {"keymaps": {"available": ["en-gb"]}}}
            if path == "/api/hid":
                return {"ok": True, "result": {"keyboard": {"online": True, "leds": {"caps": True}}}}
            raise AssertionError(f"unexpected GET {path}")

        c.get_json = fake_get_json_caps  # type: ignore[method-assign]
        c.post_ok = AsyncMock()  # type: ignore[method-assign]
        with self.assertRaises(kvmd.GlkvmError):
            await c.type_text("abc", keymap="en-gb")
        with self.assertRaises(kvmd.GlkvmError):
            await c.type_text("abc", keymap="fr")
        c.post_ok.assert_not_awaited()

    async def test_key_combo_releases_attempted_keys_in_reverse_on_mid_failure(self):
        c = kvmd.GlkvmClient()
        events: list[tuple[str, int]] = []

        async def fake_post_ok(path: str, *, query=None, raw_content=None, timeout_s=None):
            key, state = query["key"], query["state"]
            events.append((key, state))
            if key == "KeyT" and state == 1:
                raise kvmd.GlkvmError("simulated timeout")
            return {"ok": True}

        c.post_ok = fake_post_ok  # type: ignore[method-assign]
        with self.assertRaises(kvmd.GlkvmError):
            await c.key_combo(["ControlLeft", "ShiftLeft", "KeyT"], hold_s=0.0)
        self.assertEqual(
            events,
            [
                ("ControlLeft", 1),
                ("ShiftLeft", 1),
                ("KeyT", 1),
                ("KeyT", 0),
                ("ShiftLeft", 0),
                ("ControlLeft", 0),
            ],
        )

    async def test_key_combo_rejects_whitespace_key_name(self):
        c = kvmd.GlkvmClient()
        c.post_ok = AsyncMock()  # type: ignore[method-assign]
        with self.assertRaises(kvmd.GlkvmError):
            await c.key_combo(["ControlLeft", "Key A"])
        c.post_ok.assert_not_awaited()

    async def test_key_tap_releases_on_press_failure(self):
        c = kvmd.GlkvmClient()
        events: list[tuple[str, int]] = []

        async def fake_post_ok(path: str, *, query=None, raw_content=None, timeout_s=None):
            events.append((query["key"], query["state"]))
            if query["state"] == 1:
                raise kvmd.GlkvmError("ambiguous press failure")
            return {"ok": True}

        c.post_ok = fake_post_ok  # type: ignore[method-assign]
        with self.assertRaises(kvmd.GlkvmError):
            await c.key_tap("Enter", hold_s=0.0)
        self.assertEqual(events, [("Enter", 1), ("Enter", 0)])


class ServerStreamliningTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        server._tree_cache.clear()
        server._last_lines_snapshot.clear()

    async def test_click_at_skips_slow_interference_probe_by_default(self):
        with (
            patch.object(server.client, "interference_check", new=AsyncMock()) as mock_inter,
            patch.object(server.client, "mouse_click", new=AsyncMock()) as mock_click,
        ):
            res = await server.click_at(x=500, y=400)
            self.assertTrue(res["ok"])
            mock_click.assert_awaited_once_with(500, 400, "left")
            mock_inter.assert_not_awaited()

    async def test_screenshot_returns_1_to_1_1080p_and_structured_meta(self):
        img = _make_frame(1920, 1080, bar_px=96)

        async def fake_snap():
            server.client._update_frame_geometry(img)
            return img, "abc123def456"

        with patch.object(server.client, "snapshot", new=fake_snap):
            out = await server.screenshot()
            meta = out.structured_content
            self.assertEqual(meta["width"], 1920)
            self.assertEqual(meta["height"], 1080)
            self.assertEqual(meta["image_width"], 1920)
            self.assertEqual(meta["image_height"], 1080)
            self.assertEqual(meta["scale"], 1.0)
            self.assertEqual(meta["active_left_px"], 96)
            self.assertEqual(meta["active_width_px"], 1728)

    async def test_screen_elements_modes_region_offset_and_diff(self):
        img = _make_frame(1920, 1080, bar_px=96)
        ocr_frame_1 = [
            [[[10, 20], [110, 20], [110, 40], [10, 40]], "Apply changes", 0.98],
            [[[10, 60], [90, 60], [90, 80], [10, 80]], "Cancel", 0.97],
        ]
        ocr_frame_2 = [
            [[[10, 20], [110, 20], [110, 40], [10, 40]], "Apply changes", 0.98],
            [[[10, 95], [140, 95], [140, 115], [10, 115]], "Saved ok", 0.99],
        ]

        with (
            patch.object(server.client, "snapshot", new=AsyncMock(side_effect=[(img, "sha001"), (img, "sha002")])),
            patch.object(server.ocr, "run", side_effect=[(ocr_frame_1, 12.5), (ocr_frame_2, 11.0)]),
        ):
            r1 = await server.screen_elements(
                mode="lines", region=[300, 400, 500, 200], include_image=False
            )
            d1 = r1.structured_content
            self.assertEqual(len(r1.content), 1)  # JSON only when include_image=False
            self.assertEqual(d1["lines"][0]["text"], "Apply changes")
            # Region offset [300, 400] added back into full-screen coordinates
            self.assertEqual(d1["lines"][0]["bbox"], [310, 420, 100, 20])

            r2 = await server.screen_elements(
                mode="diff", region=[300, 400, 500, 200], include_image=False
            )
            d2 = r2.structured_content
            self.assertTrue(d2["changed"])
            self.assertEqual([l["text"] for l in d2["added_lines"]], ["Saved ok"])
            self.assertEqual([l["text"] for l in d2["removed_lines"]], ["Cancel"])

    async def test_click_text_anchor_offset_and_post_inspect(self):
        img = _make_frame(1920, 1080, bar_px=0)
        ocr_before = [[[[200, 100], [300, 100], [300, 130], [200, 130]], "Duplicate", 0.99]]
        ocr_after = [
            [[[200, 100], [300, 100], [300, 130], [200, 130]], "Duplicate", 0.99],
            [[[200, 150], [340, 150], [340, 180], [200, 180]], "Keep changes", 0.96],
        ]
        with (
            patch.object(server.client, "snapshot", new=AsyncMock(side_effect=[(img, "s1"), (img, "s2")])),
            patch.object(server.ocr, "run", side_effect=[(ocr_before, 10.0), (ocr_after, 10.0)]),
            patch.object(server.client, "mouse_click", new=AsyncMock()) as mock_click,
        ):
            res = await server.click_text(
                query="Duplicate", anchor="right", dx=12, dy=0, inspect_after="diff", settle_ms=0
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["clicked"], [312, 115])
            mock_click.assert_awaited_once_with(312, 115, "left")
            self.assertEqual([l["text"] for l in res["inspection"]["added_lines"]], ["Keep changes"])

    async def test_read_scrollable_dedupes_and_restores_scroll(self):
        img = _make_frame(1920, 1080, bar_px=0)
        frames = [
            [(img, "f1"), ([[[[10, 10], [80, 10], [80, 30], [10, 30]], "line 3", 0.99],
                           [[[10, 40], [80, 40], [80, 60], [10, 60]], "line 4", 0.99]], 8.0)],
            [(img, "f2"), ([[[[10, 10], [80, 10], [80, 30], [10, 30]], "line 1", 0.99],
                           [[[10, 40], [80, 40], [80, 60], [10, 60]], "line 3", 0.99]], 8.0)],
            [(img, "f2"), ([[[[10, 10], [80, 10], [80, 30], [10, 30]], "line 1", 0.99],
                           [[[10, 40], [80, 40], [80, 60], [10, 60]], "line 3", 0.99]], 8.0)],
        ]
        snaps = [f[0] for f in frames]
        ocrs = [f[1] for f in frames]
        scroll_calls: list[tuple[int, str]] = []

        async def fake_scroll(notches: int = 3, direction: str = "down"):
            scroll_calls.append((notches, direction))

        with (
            patch.object(server.client, "snapshot", new=AsyncMock(side_effect=snaps)),
            patch.object(server.ocr, "run", side_effect=ocrs),
            patch.object(server.client, "mouse_move", new=AsyncMock()),
            patch.object(server.client, "scroll", new=fake_scroll),
        ):
            out = await server.read_scrollable(
                x=600, y=500, direction="up", steps=4, notches_per_step=6, settle_ms=0, restore=True
            )
            self.assertTrue(out["ok"])
            # Ordered top-to-bottom when scrolling up: older lines above newer lines
            self.assertEqual(out["lines"], ["line 1", "line 3", "line 4"])
            # Scrolled up twice (12 notches) before clamping, then restored 12 notches down
            up_total = sum(n for n, d in scroll_calls if d == "up")
            down_total = sum(n for n, d in scroll_calls if d == "down")
            self.assertEqual(up_total, down_total)

    async def test_drag_releases_mouse_button_when_move_fails(self):
        button_events: list[tuple[str, bool]] = []
        move_calls = 0

        async def fake_move(x: float, y: float):
            nonlocal move_calls
            move_calls += 1
            if move_calls >= 3:
                raise kvmd.GlkvmError("network blip mid-drag")
            return (0, 0)

        async def fake_btn(button: str, state: bool):
            button_events.append((button, state))

        with (
            patch.object(server.client, "mouse_move", new=fake_move),
            patch.object(server.client, "mouse_button", new=fake_btn),
        ):
            with self.assertRaises(kvmd.GlkvmError):
                await server.drag(10, 10, 100, 100, steps=4, settle_ms=0)
        self.assertEqual(button_events, [("left", True), ("left", False)])

    async def test_post_action_observation_failure_preserves_action_ok(self):
        with (
            patch.object(server.client, "mouse_click", new=AsyncMock()),
            patch.object(server.client, "snapshot", new=AsyncMock(side_effect=kvmd.GlkvmError("timeout"))),
            patch.object(server.client, "video_state", new=AsyncMock(return_value={"signal": True})),
        ):
            res = await server.click_at(x=100, y=200, inspect_after="lines", settle_ms=0)
            self.assertTrue(res["ok"])
            self.assertIn("post_action_error", res)

    async def test_type_text_echo_suppression_and_enter_failure_reporting(self):
        with (
            patch.object(server.client, "type_text", new=AsyncMock()),
            patch.object(server.client, "key_tap", new=AsyncMock(side_effect=kvmd.GlkvmError("enter failed"))),
        ):
            res_no_echo = await server.type_text("s3cr3t", echo_text=False)
            self.assertTrue(res_no_echo["ok"])
            self.assertNotIn("typed", res_no_echo)
            self.assertEqual(res_no_echo["chars"], 6)

            res_enter_fail = await server.type_text("hello", press_enter=True)
            self.assertFalse(res_enter_fail["ok"])
            self.assertTrue(res_enter_fail["typed_completed"])
            self.assertFalse(res_enter_fail["press_enter"])
            self.assertIn("Enter failed", res_enter_fail["error"])


if __name__ == "__main__":
    unittest.main()
