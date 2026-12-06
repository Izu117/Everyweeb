"""Offline unit tests for Everyweeb server, redraw, SFW prompts, and overlay helpers."""

import base64
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from aiohttp.test_utils import TestClient, TestServer
import httpx
import numpy as np
from PIL import Image, ImageDraw

from app import overlay, server
from app.profiles import PROFILES
from app.vision import detector, fast_redraw


def _rectangular_region(box, **fields):
    return SimpleNamespace(xyxy=box, lines=[detector.rect_quad(box)], **fields)


def _png_bytes(color=(255, 255, 255), size=(120, 120)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class RedrawTests(unittest.IsolatedAsyncioTestCase):
    async def test_solid_white_bubble_wipes_missed_glyph_without_lama(self):
        image = Image.new("RGB", (180, 144), (78, 85, 62))
        draw = ImageDraw.Draw(image)
        draw.ellipse((18, 13, 143, 109), fill=(255, 255, 255), outline="black", width=3)
        clean = np.array(image)
        draw.rectangle((49, 53, 60, 68), fill="black")
        draw.rectangle((70, 52, 82, 68), fill="black")  # Missed glyph inside white bubble
        rgb = np.array(image)
        raw = np.zeros(rgb.shape[:2], dtype=np.uint8)
        raw[53:69, 49:61] = 255
        region = _rectangular_region((44, 46, 66, 76), bubble_box=(18, 13, 144, 110))
        region.lines = [detector.rect_quad((49, 53, 60, 68))]
        inpaint = AsyncMock(side_effect=lambda img, *_: img)

        repaired, metrics = await fast_redraw.redraw_hybrid(
            rgb, [region], raw, SimpleNamespace(inpaint=inpaint), SimpleNamespace
        )
        self.assertEqual(metrics["bubble_fill_count"], 1)
        self.assertEqual(metrics["crop_lama_count"], 0)
        inpaint.assert_not_awaited()
        np.testing.assert_array_equal(repaired, clean)

    async def test_native_dpi_clusters_feather_non_uniform_regions(self):
        rgb = np.full((400, 600, 3), 200, dtype=np.uint8)
        raw = np.zeros(rgb.shape[:2], dtype=np.uint8)
        boxes = [(100, 100, 130, 130), (160, 100, 190, 130)]
        regions = [_rectangular_region(box) for box in boxes]
        for x, y, _, _ in boxes:
            raw[y + 5:y + 25, x + 5:x + 25] = 255

        def paint_mask(img, mask, config, size):
            out = img.copy()
            out[mask > 0] = 40
            return out

        inpaint = AsyncMock(side_effect=paint_mask)
        repaired, metrics = await fast_redraw.redraw_hybrid(
            rgb, regions, raw, SimpleNamespace(inpaint=inpaint), SimpleNamespace, std_threshold=0
        )
        self.assertEqual(metrics["crop_lama_count"], 2)
        self.assertEqual(metrics["cluster_count"], 1)
        self.assertEqual(inpaint.await_count, 1)
        self.assertEqual(repaired[115, 115, 0], 40)


class ServerAndLlamaTests(unittest.IsolatedAsyncioTestCase):
    def test_llama_command_adapts_to_gtx_pascal_vs_rtx_high(self):
        pascal_mgr = server.ResidentLlamaManager(Path("root"), PROFILES["gtx_pascal"])
        pascal_cmd = pascal_mgr.build_command(Path("llama-server.exe"), "qwen3_4b", Path("model.gguf"), 9001, "k")
        self.assertEqual(pascal_cmd[pascal_cmd.index("--flash-attn") + 1], "off")
        self.assertNotIn("--cache-type-k", pascal_cmd)
        self.assertEqual(pascal_cmd[-4:], ["--reasoning", "off", "--reasoning-budget", "0"])

        rtx_mgr = server.ResidentLlamaManager(Path("root"), PROFILES["rtx_high"])
        rtx_cmd = rtx_mgr.build_command(Path("llama-server.exe"), "qwen3.5_9b", Path("model.gguf"), 9002, "k")
        self.assertEqual(rtx_cmd[rtx_cmd.index("--flash-attn") + 1], "on")
        self.assertEqual(rtx_cmd[rtx_cmd.index("--cache-type-k") + 1], "q8_0")
        self.assertEqual(rtx_cmd[rtx_cmd.index("--cache-type-v") + 1], "q8_0")
        self.assertEqual(rtx_cmd[-4:], ["--reasoning", "off", "--reasoning-budget", "0"])

        q25_cmd = rtx_mgr.build_command(Path("llama-server.exe"), "qwen2.5_7b", Path("model.gguf"), 9003, "k")
        self.assertNotIn("--reasoning", q25_cmd)

    def test_prompts_are_strictly_sfw_and_neutral(self):
        forbidden = ("uncensored", "adult", "profanity", "abliterat", "18+", "succubus")
        for lang in ("ja", "zh-Hans"):
            for target in ("en", "vi"):
                for tagged in (False, True):
                    prompt = server._translation_system_prompt(lang, target, tagged=tagged).lower()
                    for word in forbidden:
                        self.assertNotIn(word, prompt)

    async def test_tagged_english_parsing_and_isolated_cjk_retry(self):
        mgr = server.ResidentLlamaManager(Path("root"), PROFILES["rtx_8gb"])
        self.addAsyncCleanup(mgr.close)
        req = httpx.Request("POST", "http://127.0.0.1/v1/chat/completions")
        responses = [
            httpx.Response(
                200,
                request=req,
                json={"choices": [{"message": {"content": "<b001>Let's go!</b001>\n<b002>Wait ちょっと</b002>\n<b003>Okay!</b003>"}}]},
            ),
            httpx.Response(
                200,
                request=req,
                json={"choices": [{"message": {"content": '{"b002":"Wait a second!"}'}}]},
            ),
        ]
        mgr.client = Mock(aclose=AsyncMock(), post=AsyncMock(side_effect=responses))
        with patch.object(mgr, "ensure", new_callable=AsyncMock):
            out = await mgr.translate(
                "qwen3_4b",
                "ja",
                {"b001": "行こう！", "b002": "ちょっと待って", "b003": "わかった！"},
                {},
                [],
                target_lang="en",
            )
        self.assertEqual(out, {"b001": "Let's go!", "b002": "Wait a second!", "b003": "Okay!"})

    async def test_http_health_and_translate_caching(self):
        fake_engine = SimpleNamespace(
            profile=PROFILES["mid_6gb"],
            assets_root=Path("nonexistent_root"),
            language="ja",
            model="qwen3_4b",
            start=AsyncMock(),
            close=AsyncMock(),
            vram=Mock(return_value=(2048, 6144)),
            translate_page=AsyncMock(
                return_value={
                    "status": "ok",
                    "mode": "web_redraw",
                    "width": 120,
                    "height": 120,
                    "language": "ja",
                    "target_lang": "en",
                    "model": "qwen3_4b",
                    "bubbles": [],
                    "context_out": [],
                    "image_base64": base64.b64encode(_png_bytes()).decode("ascii"),
                    "image_mime": "image/webp",
                    "render_warning": False,
                    "render_warning_count": 0,
                    "timings": {"total_ms": 100.0},
                }
            ),
        )
        app = server.create_app(engine=fake_engine, default_model="auto", preload_models=False)
        async with TestClient(TestServer(app)) as client:
            health = await client.get("/health")
            self.assertEqual(health.status, 200)
            body = await health.json()
            self.assertTrue(body["ready"])
            self.assertEqual(body["profile"], "mid_6gb")
            self.assertEqual(body["backend"], "cuda-12.4")
            self.assertEqual(body["default_model"], "qwen3_4b")
            self.assertIn("qwen3_4b", body["models_available"])

            payload = {
                "image_base64": base64.b64encode(_png_bytes()).decode("ascii"),
                "target_lang": "en",
                "model": "auto",
            }
            first = await client.post("/v1/translate-page", json=payload)
            self.assertEqual(first.status, 200)
            self.assertFalse((await first.json())["cached"])

            second = await client.post("/v1/translate-page", json=payload)
            self.assertEqual(second.status, 200)
            self.assertTrue((await second.json())["cached"])
            self.assertEqual(fake_engine.translate_page.await_count, 1)

            denied = await client.post(
                "/v1/translate-page",
                json=payload,
                headers={"Origin": "https://evil.example"},
            )
            self.assertEqual(denied.status, 403)

    def test_overlay_geometry_helpers(self):
        self.assertEqual(overlay.bubble_pixel_box([0.1, 0.2, 0.5, 0.6], 1000, 1000), (100, 200, 500, 600))
        self.assertEqual(overlay.selection_bbox((200, 300), (50, 100), (0, 0, 1920, 1080)), (50, 100, 200, 300))


if __name__ == "__main__":
    unittest.main()
