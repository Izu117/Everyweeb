"""B1 CPU-only HTTP regressions using a synthetic renderer and isolated disk stores."""
import asyncio
import base64
import io
import os
from pathlib import Path
from types import SimpleNamespace
from tests.workspace_temp import TemporaryDirectory
import unittest
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from app import server


def page(value, fmt="PNG"):
    image = Image.new("RGB", (32, 32), "white")
    image.putpixel((14, 10), (value, 0, 0))
    buf = io.BytesIO()
    image.save(buf, fmt, lossless=True)
    return base64.b64encode(buf.getvalue()).decode()


class Renderer:
    def __init__(self):
        self.calls = []
        self.release = asyncio.Event()
        self.release.set()

    async def start(self, *_):
        pass

    async def close(self):
        self.release.set()

    async def translate_page(self, image, *args, **kwargs):
        value = image.getpixel((14, 10))[0]
        self.calls.append(value)
        await self.release.wait()
        return dict(status="ok", context_out=[], glossary_out={}, image_base64=page(value, "WEBP"))


class CacheTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, LIVE_DISK_CACHE_ENABLED="1", LIVE_DISK_CACHE_DIR=str(self.directory)))
        await self.restart()

    async def restart(self):
        if hasattr(self, "client"):
            await self.client.close()
        self.engine = Renderer()
        app = server.create_app(self.engine)
        self.service = app[server.SERVICE_KEY]
        self.client = TestClient(TestServer(app))
        self.addAsyncCleanup(self.client.close)
        await self.client.start_server()

    async def translate(self, value, fmt="PNG", **fields):
        response = await self.client.post("/v1/translate-page", json=dict(image_base64=page(value, fmt), **fields))
        data = await response.json()
        self.assertEqual(response.status, 200, data)
        return data

    async def check(self, result, **settings):
        item = dict(body_sha=result["body_sha"], page_id="chapter/1")
        response = await self.client.post("/cache/check", json=dict(pages=[item], settings=settings))
        self.assertEqual(response.status, 200)
        return (await response.json())["pages"][0]["ready"]

    async def test_200_pages_in_order_and_cold_restart(self):
        for i in range(200):
            self.assertEqual((await self.translate(i))["cache_status"], "miss")
        self.assertEqual(self.engine.calls, list(range(200)))
        self.engine.calls.clear()
        for tier in ("ram_hit", "disk_hit"):
            if tier == "disk_hit":
                await self.restart()
            for i in range(200):
                result = await self.translate(i)
                self.assertEqual(result["cache_status"], tier)
                self.assertEqual(result["image_base64"], page(i, "WEBP"))
                self.assertEqual(result["cache_miss_reason"], "none")
            self.assertEqual(len(self.service.cache), 200)
            self.assertEqual(self.engine.calls, [])

    async def test_lossless_canonical_and_one_pixel_difference(self):
        await self.translate(8, page_id="same")
        self.assertEqual((await self.translate(8, "WEBP"))["cache_status"], "ram_hit")
        await self.restart()
        self.assertEqual((await self.translate(8, "WEBP"))["cache_status"], "disk_hit")
        self.assertEqual((await self.translate(9, page_id="same"))["cache_miss_reason"], "different_image_bytes")
        self.assertEqual(self.engine.calls, [9])

    async def test_precache_check_session_close_corruption_and_full_clear(self):
        result = await self.translate(1, precache_only=True, session_id="tab", page_id="chapter/1")
        self.assertNotIn("image_base64", result)
        self.assertIn("webp_encode_ms", result["timings"])
        self.assertGreaterEqual(result["cache_lookup_ms"], 0)
        self.assertTrue(await self.check(result))
        self.assertFalse(await self.check(result, target_lang="vi"))
        await self.client.post("/v1/cache/clear", json={"session_id": "tab"})
        self.assertFalse(self.service.cache)
        self.assertTrue(await self.check(result))
        cached = await self.translate(1)
        self.assertEqual(cached["cache_status"], "disk_hit")
        render = next(self.directory.glob("rendered/*.webp"))
        self.assertEqual(render.read_bytes(), base64.b64decode(cached["image_base64"]))
        await self.client.post("/v1/cache/clear")
        render.write_bytes(b"corrupt")
        self.assertEqual((await self.translate(1))["cache_miss_reason"], "disk_missing")
        self.assertNotIn("image_base64", await self.translate(1, return_image=False))
        await self.client.post("/v1/cache/clear", json={"include_disk": True})
        self.assertFalse(await self.check(result))
        self.assertFalse(render.exists())

    async def test_revision_and_budget(self):
        await self.translate(1)
        for settings, expected in [({"model": "qwen2.5_7b"}, "different_settings"),
                                   ({"glossary": {"a": "b"}}, "glossary_revision")]:
            self.assertEqual((await self.translate(1, **settings))["cache_miss_reason"], expected)
        self.service.pipeline = "next"
        self.assertEqual((await self.translate(1))["cache_miss_reason"], "pipeline_revision")
        self.service.disk.limit = 1
        await self.translate(2)
        self.assertFalse(list(self.directory.glob("rendered/*.webp")))

    async def test_lru_touch_and_evicted_session(self):
        self.service.max_entries = 1
        one = await self.translate(1, session_id="a")
        two = await self.translate(2)
        promoted = await self.translate(1, session_id="a", context=[{"src": "X", "vi": "Y"}])
        self.assertEqual(promoted["cache_status"], "disk_hit")
        with self.service.disk.database() as db:
            first_size, metadata_size = db.execute(
                "SELECT render_bytes,length(cast(metadata AS blob)) FROM pages WHERE body_sha=?",
                (one["body_sha"],)).fetchone()
            self.service.disk.limit = first_size + len(base64.b64decode(page(3, "WEBP"))) + 2*metadata_size
        three = await self.translate(3)
        self.assertFalse(await self.check(two))
        self.assertTrue(await self.check(one))
        self.assertTrue(await self.check(three))

    async def test_inflight_sharing_and_drop_disconnected_job(self):
        self.engine.release.clear()
        running = asyncio.create_task(self.translate(1))
        async def wait_for(condition):
            async with asyncio.timeout(5):
                while not condition():
                    await asyncio.sleep(.005)
        try:
            await wait_for(lambda: self.engine.calls)
            shared = asyncio.create_task(self.translate(1))
            await wait_for(lambda: len(next(iter(self.service.inflight.values())).waiters) == 2)
            stale = asyncio.create_task(self.translate(2, priority="prefetch"))
            await wait_for(lambda: self.service.queue.qsize() == 1)
            stale.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await stale
            queued = next(job for job in self.service.inflight.values() if not job.started)
            await wait_for(lambda: not queued.waiters or all(t.is_closing() for t in queued.waiters.values()))
        finally:
            self.engine.release.set()
        await running
        self.assertEqual((await shared)["cache_status"], "inflight_hit")
        await self.service.queue.join()
        self.assertEqual(self.engine.calls, [1])
        self.assertEqual((self.service.queued_pixels, self.service.queued_bytes), (0, 0))

    async def test_reserved_slot_priority_and_nonblocking_hits(self):
        await self.translate(0)
        await self.translate(1)
        self.service._evict(next(iter(self.service.cache)))
        self.engine.release.clear()
        async def wait_for(condition):
            async with asyncio.timeout(5):
                while not condition():
                    await asyncio.sleep(.005)
        jobs = [asyncio.create_task(self.translate(2, priority="prefetch"))]
        try:
            await wait_for(lambda: 2 in self.engine.calls)
            jobs.extend(asyncio.create_task(self.translate(i, priority="prefetch")) for i in range(3, 27))
            await wait_for(lambda: self.service.queue.qsize() == 24)
            for value, tier in enumerate(("disk_hit", "ram_hit")):
                result = await asyncio.wait_for(self.translate(value), 2)
                self.assertEqual(result["cache_status"], tier)
                self.assertTrue(await self.check(result))
            jobs.append(asyncio.create_task(self.translate(30)))
            await wait_for(lambda: self.service.queue.qsize() == 25)
        finally:
            self.engine.release.set()
            await asyncio.gather(*jobs)
        self.assertEqual(self.engine.calls[:4], [0, 1, 2, 30])

    async def test_external_isolation_and_glossary_correction(self):
        opts = dict(llm_url="http://127.0.0.1:8001/v1", llm_model="alpha")
        self.engine.llama = SimpleNamespace(external_api_key="synthetic-a")
        result = await self.translate(12, **opts)
        self.assertTrue(await self.check(result, **opts))
        for changed in [dict(llm_model="beta"), dict(llm_url="http://localhost:9001/v1"),
                        dict(target_lang="ru"), dict(sfx_mode="keep"), dict(language="ja")]:
            self.assertFalse(await self.check(result, **{**opts, **changed}))
            self.assertFalse((await self.translate(12, **{**opts, **changed}))["cached"])
        self.engine.llama.external_api_key = "synthetic-b"
        self.assertFalse(await self.check(result, **opts))
        self.assertFalse((await self.translate(12, **opts))["cached"])
        await self.translate(13, session_id="tab", glossary={"X": "one"})
        self.assertFalse((await self.translate(13, session_id="tab", glossary={"X": "two"}))["cached"])

    async def test_generation_and_aggregate_budgets(self):
        self.engine.release.clear()
        running = asyncio.create_task(self.translate(20))
        async def wait_for(predicate):
            async with asyncio.timeout(5):
                while not predicate():
                    await asyncio.sleep(.005)
        try:
            await wait_for(lambda: self.engine.calls)
            await self.client.post("/v1/cache/clear")
            queued = asyncio.create_task(self.translate(20))
            await wait_for(lambda: self.service.queue.qsize() == 1)
            for pixels, size in [(1500, 99999), (99999, self.service.queued_bytes + 1)]:
                self.service.max_queue_pixels, self.service.max_queue_bytes = pixels, size
                response = await self.client.post("/v1/translate-page", json={"image_base64": page(21)})
                self.assertEqual(response.status, 503)
        finally:
            self.engine.release.set()
        await running
        self.assertFalse((await queued)["cached"])
        self.assertEqual(self.engine.calls, [20, 20])
        self.assertEqual((self.service.queued_pixels, self.service.queued_bytes), (0, 0))

    def test_browser_cache_and_scheduler(self):
        import subprocess
        subprocess.run(["node", "tests/option_b1.js"], cwd=server.ROOT, check=True, timeout=10)

    async def test_pixel_receipt_and_corrupt_neighbor(self):
        first = await self.translate(7, page_id="same")
        digest = first["canonical_pixel_hash"]
        self.assertEqual(len(digest), 64)
        await self.restart()
        response = await self.client.post("/cache/check", json={"pages": [
            {"page_id": "same", "canonical_pixel_hash": digest},
            {"page_id": "same", "canonical_pixel_hash": "0"*64},
        ]})
        self.assertEqual([entry["ready"] for entry in (await response.json())["pages"]], [True, False])
        self.assertEqual(self.engine.calls, [])

    async def test_automatic_model_offline_ram_and_disk_hits(self):
        from unittest.mock import AsyncMock
        discover = AsyncMock(side_effect=[["alpha"], ConnectionError("offline")])
        self.engine.llama = SimpleNamespace(list_external_models=discover)
        opts = dict(llm_url="http://localhost:9080/v1", llm_model="")
        first = await self.translate(21, **opts)
        self.assertTrue(await self.check(first, **opts))
        self.assertEqual((await self.translate(21, **opts))["cache_status"], "ram_hit")
        await self.client.post("/v1/cache/clear")
        self.assertTrue(await self.check(first, **opts))
        self.assertEqual((await self.translate(21, **opts))["cache_status"], "disk_hit")
        self.assertEqual(self.engine.calls, [21])
        discover.assert_awaited_once()

    async def test_automatic_model_refresh_only_on_miss(self):
        from unittest.mock import AsyncMock
        discover = AsyncMock(side_effect=[["alpha"], ["beta"]])
        self.engine.llama = SimpleNamespace(list_external_models=discover)
        opts = dict(llm_url="http://localhost:9080/v1")
        await self.translate(21, **opts)
        self.assertTrue((await self.translate(21, "WEBP", **opts))["cached"])
        second = await self.translate(22, **opts)
        self.assertTrue(await self.check(second, llm_model="beta", **opts))
        self.assertTrue((await self.translate(22, **opts))["cached"])
        self.assertEqual(discover.await_count, 2)

    async def test_cache_scope_tracks_key_without_exposing_it(self):
        self.engine.llama = SimpleNamespace(external_api_key="private-alpha")
        opts = dict(llm_url="http://localhost:9080/v1", llm_model="alpha")
        scopes = set()
        for secret in ("private-alpha", "private-beta"):
            self.engine.llama.external_api_key = secret
            info = await (await self.client.get("/cache/scope")).json()
            result = await self.translate(23, **opts)
            self.assertFalse(result["cached"])
            self.assertNotIn(secret, str((info, result)))
            self.assertRegex(info["cache_scope"], r"^[0-9a-f]{32}$")
            self.assertEqual(result["cache_scope"], info["cache_scope"])
            scopes.add(info["cache_scope"])
        self.assertEqual(len(scopes), 2)

    async def test_pinned_model_does_not_follow_pending_discovery(self):
        started, release = asyncio.Event(), asyncio.Event()

        async def discover(url):
            if not self.engine.calls:
                return ["alpha"]
            started.set()
            await release.wait()
            return ["beta"]

        self.engine.llama = SimpleNamespace(list_external_models=discover)
        opts = dict(llm_url="http://localhost:9080/v1")
        await self.translate(30, **opts)
        automatic = asyncio.create_task(self.translate(31, **opts))
        try:
            await asyncio.wait_for(started.wait(), 3)
            pinned = await asyncio.wait_for(self.translate(31, llm_model="alpha", **opts), 3)
            self.assertTrue(await self.check(pinned, llm_model="alpha", **opts))
        finally:
            release.set()
            result = await automatic
        self.assertTrue(await self.check(result, llm_model="beta", **opts))
        self.assertEqual(self.engine.calls, [30, 31, 31])

    async def test_byte_budget_and_automatic_external_model(self):
        from unittest.mock import AsyncMock
        self.engine.llama = SimpleNamespace(list_external_models=AsyncMock(side_effect=[["model-a"], ["model-b"]]))
        self.service.max_cache_bytes = 1
        for _ in range(2):
            result = await self.translate(42, llm_url="http://localhost:9080/v1")
            self.assertFalse(result["cached"])
            self.assertEqual(self.service.cache_bytes, 0)
        self.assertEqual(self.engine.calls, [42, 42])
