"""HTTP-only CPU SLOs. Exercise both actual cache tiers with synthetic pages."""
import asyncio
import io
import json
import os
from pathlib import Path
from tests.workspace_temp import TemporaryDirectory
import base64
from time import perf_counter
import unittest
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from app import server
from tests.test_option_b1 import Renderer, page

CLIENT = """page_turn_detected canvas_first_paint canvas_stable capture_start capture_end extension_queue_ms
upload_ms download_ms overlay_decode_ms overlay_visible end_to_end_ms""".split()
SERVER = """server_queue_ms cache_lookup_ms decode_ms detect_ms bubble_detect_ms ocr_primary_ms ocr_retry_ms
ocr_retry_count style_ms translate_ms llm_retry_count redraw_ms lama_crop_count typeset_ms webp_encode_ms""".split()
PATH = "/v1/profiler/traces"


class ProfileTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, LIVE_DISK_CACHE_DIR=str(root), LIVE_DISK_CACHE_ENABLED="1",
                                     LIVE_CACHE_METADATA="1", LIVE_CACHE_MAX_ENTRIES="512"))
        self.engine = Renderer()
        await self.restart()

    async def restart(self):
        if hasattr(self, "client"):
            await self.client.close()
        app = server.create_app(self.engine)
        self.service = app[server.SERVICE_KEY]
        self.client = TestClient(TestServer(app))
        self.addAsyncCleanup(self.client.close)
        await self.client.start_server()

    async def submit(self, value, page_id="test", **fields):
        response = await self.client.post("/v1/translate-page", json=dict(
            image_base64=page(value), page_id=page_id, **fields))
        data = await response.json()
        self.assertEqual(response.status, 200, data)
        for k in SERVER:
            self.assertIs(type(data["timings"][k]) in (int, float), True)
            self.assertGreaterEqual(data["timings"][k], 0)
        return data

    async def test_reasons(self):
        async def expect(reason, value, **fields):
            result = await self.submit(value, **fields)
            self.assertEqual(result["cache_miss_reason"], reason)
        await expect("never_prefetched", 1)
        await expect("none", 1)
        await expect("different_image_bytes", 2)
        await expect("different_capture_geometry", 2, dpr=2)
        await expect("different_settings", 2, dpr=2, quality="high")
        await expect("different_capture_geometry", 3, dpr=3)
        await expect("different_capture_geometry", 3, dpr=2)
        await expect("different_settings", 3, dpr=2, target_lang="vi")
        await expect("glossary_revision", 3, dpr=2, target_lang="vi", glossary={"猫": "Cat"})
        self.service.pipeline += "-next"
        await expect("pipeline_revision", 3)
        await self.restart()
        await expect("never_prefetched", 4, page_id="missing")
        await self.restart()
        for path in self.service.disk.root.glob("rendered/*.webp"):
            if path.read_bytes() == base64.b64decode(page(4, "WEBP")):
                path.unlink()
        await expect("disk_missing", 4, page_id="missing")
        self.service.max_entries = 1
        await self.submit(5)
        self.service.disk.enabled = False
        await expect("ram_evicted", 4, page_id="missing")
        self.engine.release.clear()
        a = asyncio.create_task(self.submit(6))
        b = asyncio.create_task(self.submit(6))
        try:
            async with asyncio.timeout(5):
                while not any(len(j.waiters) == 2 for j in self.service.inflight.values()):
                    await asyncio.sleep(.005)
        finally:
            self.engine.release.set()
        results = await asyncio.gather(a, b)
        self.assertIn("inflight_wait", [r["cache_miss_reason"] for r in results])

    async def test_geometry_and_residency_after_restart(self):
        first = await self.submit(8, capture_geometry="32x32@1")
        await self.restart()
        response = await self.client.post("/cache/check", json={"pages": [
            dict(body_sha=first["body_sha"], capture_geometry="32x32@1"),
            dict(body_sha=first["body_sha"], capture_geometry="32x32@2"),
        ]})
        self.assertEqual([item["ready"] for item in (await response.json())["pages"]], [True, False])
        changed = await self.submit(8, capture_geometry="32x32@2")
        self.assertEqual(changed["cache_miss_reason"], "different_capture_geometry")
        buf = io.BytesIO()
        Image.new("RGB", (48, 32), "white").save(buf, "PNG")
        response = await self.client.post("/v1/translate-page", json=dict(
            image_base64=base64.b64encode(buf.getvalue()).decode(), page_id="test", capture_geometry="32x32@2"))
        self.assertEqual((await response.json())["cache_miss_reason"], "different_capture_geometry")

    async def test_merge_and_privacy(self):
        source, translation = "秘密の言葉", "Tuyệt mật"
        result = await self.submit(7, page_id=source, context=[dict(src=source, vi=translation)])
        values = {k: i + .25 for i, k in enumerate(CLIENT)}
        for match in [dict(trace_id=result["trace_id"]), dict(page_id=source)]:
            reply = await self.client.post(PATH, json=dict(**match, **values, image_base64=page(7),
                                           dialogue=source, translation=translation, detect_ms=-1))
            self.assertTrue((await reply.json())["merged"])
        payload = await (await self.client.get(PATH)).json()
        row, = payload["traces"]
        for k in CLIENT + SERVER:
            self.assertIn(type(row[k]), (int, float))
            self.assertTrue(0 <= row[k] < 1e12)
            self.assertEqual(row[k], values.get(k, result["timings"].get(k)))
        self.assertEqual(row["cache_status"], "miss")
        self.assertEqual(row["cache_miss_reason"], "never_prefetched")
        self.assertEqual(payload["summary"]["p95"]["end_to_end_ms"], values["end_to_end_ms"])
        self.assertEqual(set(payload["summary"]["p95"]),
                         {k for k in CLIENT + server.SERVER_FIELDS if k.endswith("_ms")})
        for forbidden in (source, translation, page(7), page(7, "WEBP"), "base64"):
            self.assertNotIn(forbidden, json.dumps(payload, ensure_ascii=False))

    async def test_trace_limit(self):
        limit = 64 * 1024
        body = b"{}" + b" " * (limit - 2)
        self.assertEqual((await self.client.post(PATH, data=body)).status, 200)
        self.assertEqual((await self.client.post(PATH, data=b"!" * (limit + 1))).status, 413)

        async def chunks():
            yield body
            yield b"!"

        self.assertEqual((await self.client.post(PATH, data=chunks())).status, 413)

    async def test_replay(self):
        for i in range(200):
            await self.submit(i, str(i))
        self.engine.calls.clear()
        for tier, slo in [("ram_hit", 250), ("disk_hit", 500)]:
            if tier == "disk_hit":
                await self.restart()
            times = []
            for i in range(200):
                start = perf_counter()
                result = await self.submit(i, str(i))
                times.append(1000 * (perf_counter() - start))
                self.assertEqual(result["cache_status"], tier)
                self.assertEqual(result["image_base64"], page(i, "WEBP"))
                self.assertEqual(result["timings"]["detect_ms"], 0)
            self.assertEqual(self.engine.calls, [])
            p95 = sorted(times)[189]
            print(f"{tier} 200/200 p95={p95:.2f}ms")
            self.assertLess(p95, slo)
            summary = (await (await self.client.get(PATH)).json())["summary"]
            self.assertEqual(summary["count"], 256 if tier == "ram_hit" else 200)
            self.assertEqual(summary["by_cache_status"][tier], 200)

    async def test_saturation(self):
        await self.submit(0)
        self.engine.release.clear()
        tasks = [asyncio.create_task(self.submit(1, "1", priority="prefetch"))]
        try:
            async with asyncio.timeout(10):
                # Wait for the worker to take task 1 before filling all 24 queue slots.
                while len(self.engine.calls) < 2:
                    await asyncio.sleep(.005)
                tasks.extend(asyncio.create_task(self.submit(i, str(i), priority="prefetch"))
                             for i in range(2, 26))
                while self.service.queue.qsize() != 24 or not self.engine.calls[-1]:
                    await asyncio.sleep(.005)
            start = perf_counter()
            self.assertEqual((await self.submit(0))["cache_status"], "ram_hit")
            ms = 1000 * (perf_counter() - start)
            print(f"foreground 24 queued {ms:.2f}ms")
            self.assertLess(ms, 500)
        finally:
            self.engine.release.set()
            await asyncio.gather(*tasks)
