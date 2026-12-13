"""Offline unit tests for Everyweeb server, redraw, SFW prompts, and overlay helpers."""

import asyncio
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
from app.lettering import typeset_en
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

    def test_find_missed_white_bubble_strips_recovers_side_column(self):
        image = Image.new("RGB", (220, 160), (90, 95, 100))
        draw = ImageDraw.Draw(image)
        draw.ellipse((20, 15, 200, 145), fill=(255, 255, 255), outline="black", width=3)
        # Main detected column in the middle + missed column on the right
        draw.rectangle((90, 45, 112, 115), fill="black")
        draw.rectangle((140, 48, 162, 112), fill="black")
        rgb = np.array(image)
        raw = np.zeros(rgb.shape[:2], dtype=np.uint8)
        raw[45:116, 90:113] = 255
        region = _rectangular_region((86, 42, 116, 118), bubble_box=(20, 15, 200, 145))
        strips = fast_redraw.find_missed_white_bubble_strips(rgb, region, raw)
        self.assertTrue(any(side == "right" for side, _ in strips), f"Expected right missed strip, got {strips}")

    def test_expand_colored_glow_mask_captures_outer_aura(self):
        rgb = np.full((120, 120, 3), 245, dtype=np.uint8)
        # Bright pink outer glow halo around a white/dark text box
        rgb[32:88, 32:88] = (255, 90, 180)
        rgb[44:76, 44:76] = (20, 20, 20)
        box = (40, 40, 80, 80)
        mask = np.zeros((40, 40), dtype=np.uint8)
        mask[4:36, 4:36] = 255
        new_box, expanded = fast_redraw._expand_colored_glow_mask(rgb, box, mask)
        self.assertLess(new_box[0], box[0])
        self.assertGreater(new_box[2], box[2])
        # A pixel inside the pink glow outside the original mask should now be covered
        gx, gy = 34 - new_box[0], 60 - new_box[1]
        self.assertGreater(expanded[gy, gx], 0)

    def test_typeset_en_translucent_ellipse_fallback_and_skinny_widening_and_edge_clamp(self):
        # Translucent noisy bubble -> falls back to safe ellipse mask inside bubble_box
        rng = np.random.default_rng(7)
        plate = rng.integers(0, 255, size=(400, 300, 3), dtype=np.uint8)
        bubble = {
            "id": "b001",
            "box": [0.01, 0.25, 0.25, 0.75],
            "bubble_box": (2, 100, 90, 300),
            "text": "Hello!",
        }
        kind, bounds, mask = typeset_en._english_surface(plate, bubble, "artwork", [], (300, 400), [])
        self.assertEqual(kind, "colored_bubble")
        self.assertGreaterEqual(bounds[0], 8)  # 8px edge clamp
        self.assertTrue(mask.any())

        # Skinny vertical floating dialogue near artwork -> widened horizontally and clamped >= 8px
        plain_plate = np.full((600, 500, 3), 255, dtype=np.uint8)
        skinny = {
            "id": "b002",
            "box": [0.004, 0.2, 0.044, 0.6],
            "text": "Wait a second!",
        }
        kind2, bounds2, _ = typeset_en._english_surface(plain_plate, skinny, "artwork", [], (500, 600), [])
        self.assertEqual(kind2, "artwork")
        self.assertGreaterEqual(bounds2[0], 8)
        self.assertGreater(bounds2[2] - bounds2[0], 20)


class ServerAndLlamaTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict("os.environ", LIVE_DISK_CACHE_ENABLED="0"))

    def test_llama_command_adapts_to_gtx_pascal_vs_rtx_high(self):
        pascal_mgr = server.ResidentLlamaManager(Path("root"), PROFILES["gtx_pascal"])
        pascal_cmd = pascal_mgr.build_command(Path("llama-server.exe"), "qwen3_4b", Path("model.gguf"), 9001, "k")
        self.assertEqual(pascal_cmd[pascal_cmd.index("--flash-attn") + 1], "off")
        self.assertEqual(pascal_cmd[pascal_cmd.index("--ctx-size") + 1], "3072")
        self.assertNotIn("--cache-type-k", pascal_cmd)
        self.assertEqual(pascal_cmd[-4:], ["--reasoning", "off", "--reasoning-budget", "0"])

        low_mgr = server.ResidentLlamaManager(Path("root"), PROFILES["low_4gb"])
        low_cmd = low_mgr.build_command(Path("llama-server.exe"), "qwen3_1.7b", Path("model.gguf"), 9004, "k")
        self.assertEqual(low_cmd[low_cmd.index("--ctx-size") + 1], "2048")

        rtx_mgr = server.ResidentLlamaManager(Path("root"), PROFILES["rtx_high"])
        rtx_cmd = rtx_mgr.build_command(Path("llama-server.exe"), "qwen3.5_9b", Path("model.gguf"), 9002, "k")
        self.assertEqual(rtx_cmd[rtx_cmd.index("--flash-attn") + 1], "on")
        self.assertEqual(rtx_cmd[rtx_cmd.index("--ctx-size") + 1], "4096")
        self.assertEqual(rtx_cmd[rtx_cmd.index("--cache-type-k") + 1], "q8_0")
        self.assertEqual(rtx_cmd[rtx_cmd.index("--cache-type-v") + 1], "q8_0")
        self.assertEqual(rtx_cmd[-4:], ["--reasoning", "off", "--reasoning-budget", "0"])

        q25_cmd = rtx_mgr.build_command(Path("llama-server.exe"), "qwen2.5_7b", Path("model.gguf"), 9003, "k")
        self.assertNotIn("--reasoning", q25_cmd)

    def test_prompts_are_strictly_sfw_and_neutral(self):
        forbidden = ("uncensored", "adult", "profanity", "abliterat", "18+", "succubus")
        for lang in ("ja", "zh-Hans"):
            for target in server.TARGET_LANGUAGES:
                for tagged in (False, True):
                    prompt = server._translation_system_prompt(lang, target, tagged=tagged).lower()
                    for word in forbidden:
                        self.assertNotIn(word, prompt)
                    if target not in ("en", "vi"):
                        self.assertIn("never output english", prompt)

    def test_multilanguage_names_and_cyrillic_font_selection(self):
        tagged_ru = "<b001>Эй, Рина!</b001>\n<names>リナちゃん=Рина</names>"
        self.assertEqual(server._parse_tagged_translations(tagged_ru, {"b001": "a"}), {"b001": "Эй, Рина!"})
        self.assertEqual(server._extract_tagged_names(tagged_ru), {"リナ": "Рина"})
        self.assertEqual(server.typeset.active_dialogue_font(Path("nonexistent"), target_lang="ru"), "Nunito.ttf")
        self.assertEqual(server.typeset.active_dialogue_font(Path("nonexistent"), target_lang="es"), "PatrickHand-Regular.ttf")

    async def test_loopback_external_llm_validation_and_translation(self):
        self.assertEqual(server.normalize_loopback_llm_url("http://127.0.0.1:11434/v1"), "http://127.0.0.1:11434")
        self.assertEqual(server.normalize_loopback_llm_url("http://localhost:1234/v1/chat/completions"), "http://localhost:1234")
        self.assertEqual(server.normalize_loopback_llm_url("http://[::1]:11434"), "http://[::1]:11434")
        for bad in ("https://127.0.0.1:11434", "http://example.com/v1", "http://192.168.1.5:11434"):
            with self.assertRaises(ValueError):
                server.normalize_loopback_llm_url(bad)

        mgr = server.ResidentLlamaManager(Path("root"), PROFILES["rtx_8gb"])
        self.addAsyncCleanup(mgr.close)
        req = httpx.Request("POST", "http://127.0.0.1:11434/v1/chat/completions")
        ext_client = Mock(
            aclose=AsyncMock(),
            post=AsyncMock(
                return_value=httpx.Response(
                    200,
                    request=req,
                    json={"choices": [{"message": {"content": "<b001>¡Hola!</b001>\n<names>リナ=Rina</names>"}}]},
                )
            ),
        )
        mgr.external_clients["http://127.0.0.1:11434"] = ext_client
        with patch.object(mgr, "ensure", new_callable=AsyncMock) as ensure_mock:
            out = await mgr.translate(
                "qwen3_4b",
                "ja",
                {"b001": "こんにちは！"},
                {},
                [],
                target_lang="es",
                external_url="http://127.0.0.1:11434/v1",
                external_model="qwen3:4b",
            )
        ensure_mock.assert_not_awaited()
        self.assertEqual(out, {"b001": "¡Hola!"})
        sent = ext_client.post.call_args.kwargs["json"]
        self.assertEqual(sent["model"], "qwen3:4b")
        self.assertNotIn("cache_prompt", sent)
        self.assertNotIn("repeat_penalty", sent)

    async def test_bearer_is_bound_to_configured_loopback_endpoint(self):
        mgr = server.ResidentLlamaManager(
            Path("root"), PROFILES["rtx_8gb"],
            external_base_url="http://localhost:1234/v1", external_api_key="test-token",
        )
        self.addAsyncCleanup(mgr.close)
        for port, expected in ((1234, "Bearer test-token"), (1235, None)):
            url = f"http://localhost:{port}"
            client = mgr._external_client(url + "/v1/chat/completions")
            for path in ("/v1/models", "/v1/chat/completions"):
                request = client.build_request("GET" if path.endswith("models") else "POST", path)
                self.assertEqual(request.headers.get("Authorization"), expected)
            self.assertIs(mgr._external_client(url), client)

    async def test_external_models_endpoint_enforces_loopback(self):
        fake_llama = SimpleNamespace(
            external_base_url="",
            external_model="",
            list_external_models=AsyncMock(return_value=["qwen3:4b", "qwen2.5:7b"]),
        )
        fake_engine = SimpleNamespace(
            profile=PROFILES["rtx_8gb"],
            assets_root=Path("nonexistent_root"),
            language="ja",
            model="qwen3_4b",
            llama=fake_llama,
            start=AsyncMock(),
            close=AsyncMock(),
            vram=Mock(return_value=(1024, 8192)),
            translate_page=AsyncMock(),
        )
        app = server.create_app(engine=fake_engine, default_model="auto", preload_models=False)
        async with TestClient(TestServer(app)) as client:
            ok = await client.get("/v1/external-models?url=http://127.0.0.1:11434/v1")
            self.assertEqual(ok.status, 200)
            self.assertEqual((await ok.json())["models"], ["qwen3:4b", "qwen2.5:7b"])

            bad = await client.get("/v1/external-models?url=https://api.openai.com/v1")
            self.assertEqual(bad.status, 400)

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
        self.assertEqual(mgr.client.post.call_args_list[0].kwargs["json"]["repeat_penalty"], 1.08)

    async def test_tagged_names_extraction_and_dense_page_chunking_fallback(self):
        # 1. Tagged names extraction strips honorifics and drops generic words
        tagged = "<b001>Hey, Rina!</b001>\n<b002>Let's go, Ken!</b002>\n<names>リナちゃん=Rina; 健さん=Ken; はい=Yes</names>"
        parsed = server._parse_tagged_translations(tagged, {"b001": "a", "b002": "b"})
        self.assertEqual(parsed, {"b001": "Hey, Rina!", "b002": "Let's go, Ken!"})
        self.assertEqual(server._extract_tagged_names(tagged), {"リナ": "Rina", "健": "Ken"})

        # 2. Dense page (>4 bubbles) falls back to 5-bubble chunks when full-page calls fail
        mgr = server.ResidentLlamaManager(Path("root"), PROFILES["rtx_8gb"])
        self.addAsyncCleanup(mgr.close)
        req = httpx.Request("POST", "http://127.0.0.1/v1/chat/completions")
        bubbles = {f"b{i:03d}": f"テスト{i}" for i in range(1, 8)}
        chunk1 = {f"b{i:03d}": f"Line {i}" for i in range(1, 6)}
        chunk2 = {f"b{i:03d}": f"Line {i}" for i in range(6, 8)}
        responses = [
            httpx.Response(200, request=req, json={"choices": [{"finish_reason": "length", "message": {"content": "<b001>cut"}}]}),
            httpx.Response(200, request=req, json={"choices": [{"finish_reason": "length", "message": {"content": "{"}}]}),
            httpx.Response(200, request=req, json={"choices": [{"message": {"content": server.compact(chunk1)}}]}),
            httpx.Response(200, request=req, json={"choices": [{"message": {"content": server.compact(chunk2)}}]}),
        ]
        mgr.client = Mock(aclose=AsyncMock(), post=AsyncMock(side_effect=responses))
        with patch.object(mgr, "ensure", new_callable=AsyncMock):
            out = await mgr.translate("qwen3_4b", "ja", bubbles, {}, [], target_lang="en")
        self.assertEqual(out, {**chunk1, **chunk2})

    def test_sfx_display_style_and_colorful_cover_title_heuristics(self):
        rgb = np.full((1000, 800, 3), (240, 80, 120), dtype=np.uint8)
        raw = np.zeros((1000, 800), dtype=np.uint8)
        raw[100:180, 100:260] = 255
        region = _rectangular_region((100, 100, 260, 180))

        # SFX guards
        self.assertEqual(server._sfx_display_style(rgb, raw, region, (0, 0, 300, 200), "ドゴォン", "replace", 800, 1000), "note")
        self.assertEqual(server._sfx_display_style(rgb, raw, region, (100, 100, 140, 140), "っ", "replace", 800, 1000), "keep")
        self.assertEqual(server._sfx_display_style(rgb, raw, region, (100, 100, 160, 140), "ドキ", "replace", 800, 1000, known_sfx=True), "replace")

        # Colorful cover title protected vs floating dialogue allowed
        self.assertTrue(
            server._is_colorful_cover_title(rgb, raw, region, (100, 100, 260, 180), 35.0, page_colorfulness=80.0, source_text="冒険の始まり")
        )
        self.assertFalse(
            server._is_colorful_cover_title(rgb, raw, region, (100, 100, 260, 180), 35.0, page_colorfulness=80.0, source_text="「待ってよ！」")
        )
        self.assertFalse(
            server._is_colorful_cover_title(rgb, raw, region, (100, 100, 260, 180), 35.0, page_colorfulness=80.0, source_text="もうやめてよ")
        )

    async def test_session_cache_reuse_across_glossary_growth_and_targeted_clear(self):
        release_first = asyncio.Event()
        started_first = asyncio.Event()

        async def slow_translate(*args, **kwargs):
            started_first.set()
            await release_first.wait()
            return {
                "status": "ok",
                "mode": "web_redraw",
                "width": 120,
                "height": 120,
                "language": "ja",
                "target_lang": "en",
                "model": "qwen3_4b",
                "bubbles": [],
                "context_out": [{"src": "テスト", "text": "Test", "vi": "Test"}],
                "glossary_out": {"リナ": "Rina"},
                "image_base64": base64.b64encode(_png_bytes()).decode("ascii"),
                "image_mime": "image/webp",
                "render_warning": False,
                "render_warning_count": 0,
                "timings": {"total_ms": 50.0},
            }

        fake_engine = SimpleNamespace(
            profile=PROFILES["rtx_8gb"],
            assets_root=Path("nonexistent_root"),
            language="ja",
            model="qwen3_4b",
            start=AsyncMock(),
            close=AsyncMock(),
            vram=Mock(return_value=(2048, 8192)),
            translate_page=AsyncMock(side_effect=slow_translate),
        )
        app = server.create_app(engine=fake_engine, default_model="auto", preload_models=False)
        img_a = base64.b64encode(_png_bytes((255, 255, 255))).decode("ascii")
        img_b = base64.b64encode(_png_bytes((200, 210, 220))).decode("ascii")

        async with TestClient(TestServer(app)) as client:
            # Two concurrent requests for the same image in the same tab with different glossaries share 1 inflight job
            req1 = asyncio.create_task(
                client.post(
                    "/v1/translate-page",
                    json={"image_base64": img_a, "session_id": "tab-1", "priority": "prefetch", "glossary": {}},
                )
            )
            await started_first.wait()
            req2 = asyncio.create_task(
                client.post(
                    "/v1/translate-page",
                    json={"image_base64": img_a, "session_id": "tab-1", "priority": "high", "glossary": {"リナ": "Rina"}},
                )
            )
            await asyncio.sleep(0.05)
            release_first.set()
            r1, r2 = await asyncio.gather(req1, req2)
            self.assertEqual(r1.status, 200)
            self.assertEqual(r2.status, 200)
            self.assertEqual(fake_engine.translate_page.await_count, 1)

            # Subsequent request in tab-1 with even larger glossary/context hits cache immediately!
            hit = await client.post(
                "/v1/translate-page",
                json={
                    "image_base64": img_a,
                    "session_id": "tab-1",
                    "glossary": {"リナ": "Rina", "健": "Ken"},
                    "context": [{"src": "x", "text": "y"}],
                },
            )
            self.assertEqual(hit.status, 200)
            self.assertTrue((await hit.json())["cached"])
            self.assertEqual(fake_engine.translate_page.await_count, 1)

            # Another tab caches img_b
            tab2 = await client.post(
                "/v1/translate-page",
                json={"image_base64": img_b, "session_id": "tab-2"},
            )
            self.assertEqual(tab2.status, 200)
            self.assertEqual(fake_engine.translate_page.await_count, 2)

            # Targeted clear for tab-1 removes only tab-1's entry, keeping tab-2 cached
            clear_res = await client.post("/v1/cache/clear", json={"session_id": "tab-1"})
            self.assertEqual(clear_res.status, 200)
            clear_body = await clear_res.json()
            self.assertEqual(clear_body["cleared"], 1)
            self.assertEqual(clear_body["session_id"], "tab-1")

            tab2_again = await client.post(
                "/v1/translate-page",
                json={"image_base64": img_b, "session_id": "tab-2"},
            )
            self.assertTrue((await tab2_again.json())["cached"])
            self.assertEqual(fake_engine.translate_page.await_count, 2)

    async def test_image_limits_before_rgb_decode(self):
        engine = SimpleNamespace(start=AsyncMock(), close=AsyncMock(), translate_page=AsyncMock())
        app = server.create_app(engine=engine, preload_models=False)
        async with TestClient(TestServer(app)) as client:
            for limit in ("MAX_IMAGE_DIMENSION", "MAX_IMAGE_PIXELS"):
                payload = {"image_base64": base64.b64encode(_png_bytes(size=(10, 4))).decode()}
                with patch.object(server, limit, 9), patch.object(server.ImageOps, "exif_transpose") as rgb:
                    response = await client.post("/v1/translate-page", json=payload)
                    self.assertEqual(response.status, 413)
                    self.assertIn("pixels", (await response.json())["error"])
                    rgb.assert_not_called()
            engine.translate_page.assert_not_awaited()

    async def test_inflight_decode_shared_and_promoted_before_enqueue(self):
        service = server.LiveService(None, "ja", "auto", False)
        payload = {"image_base64": base64.b64encode(_png_bytes()).decode(), "priority": "prefetch"}

        def request(priority):
            return SimpleNamespace(content_type="application/json", json=AsyncMock(return_value={
                **payload, "priority": priority, "image_hash": priority,
            }))

        service.decode_slots = asyncio.Semaphore(0)
        with patch.object(server, "_decode_image", wraps=server._decode_image) as decode:
            async with asyncio.timeout(5):
                first = asyncio.create_task(service.translate(request("prefetch")))
                while not service.inflight:
                    await asyncio.sleep(0.001)
                job = next(iter(service.inflight.values()))
                second = asyncio.create_task(service.translate(request("high")))
                while job.priority != "high":
                    await asyncio.sleep(0.001)
                service.decode_slots.release()
                priority, _, queued = await service.queue.get()
                self.assertIs(queued, job)
                self.assertEqual(priority, 0)
                job.future.set_result({"status": "ok"})
                await asyncio.gather(first, second)
                decode.assert_called_once()
                self.assertTrue(service.queue.empty())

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
            dash = await client.get("/")
            self.assertEqual(dash.status, 200)
            self.assertIn("text/html", dash.headers.get("Content-Type", ""))
            dash_html = await dash.text()
            self.assertIn("Everyweeb", dash_html)
            self.assertIn("/v1/translate-page", dash_html)

            health = await client.get("/health")
            self.assertEqual(health.status, 200)
            body = await health.json()
            self.assertTrue(body["ready"])
            self.assertEqual(body["version"], server.__version__)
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

            with patch.object(server, "_decode_image") as decode:
                second = await client.post("/v1/translate-page", json={**payload, "image_hash": "different"})
                decode.assert_not_called()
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
