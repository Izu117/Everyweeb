"""Loopback-only CPU renderer. The parent owns the temporary cache and signals EOF."""
import argparse
import asyncio
import base64
import io
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

import numpy as np
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aiohttp import web
from app import server
from tests.test_phase3_golden60 import offline_font


class Vision:
    inpainter_config = SimpleNamespace

    async def detect(self, rgb):
        box = (45, 190, 180, 260)
        mask = np.zeros(rgb.shape[:2], np.uint8)
        mask[190:260, 45:180] = (rgb[190:260, 45:180].mean(axis=2) < 200) * 255
        return [SimpleNamespace(xyxy=box, lines=[server.rect_quad(box)],
                                bubble_box=(22, 155, 185, 320))], mask

    def read_ja(self, *_):
        return "こんにちは"

    def read_zh(self, *_):
        return ""

    async def inpaint(self, rgb, mask, *_):
        return np.where(mask[..., None] > 0, 255, rgb)


class Translator:
    async def translate(self, model, language, sources, *args, **kwargs):
        return dict.fromkeys(sources, "Chào")


class MockEngine(server.LiveEngine):
    language = "ja"
    model = "auto"

    def __init__(self):
        self.assets_root = server.ROOT
        self.profile = server.PROFILES["rtx_8gb"]
        self.custom_glossary = self.vi_glossary = self.en_glossary = {}
        self.calls = 0
        self.vision, self.llama = Vision(), Translator()
        self.glossary = self.sfx_map = self.en_sfx_map = self.sfx_candidates = {}

    async def start(self, *_):
        pass

    async def close(self):
        pass

    def vram(self):
        return 0, 0

    async def translate_page(self, image, *args, **kwargs):
        # Simulate the model boundary, returning an unmistakable translated mark.
        self.calls += 1
        if image.getpixel((10, 10))[1] == 99:
            await asyncio.sleep(.32)
        result = await super().translate_page(image, *args, **kwargs)
        result["context_out"] = []  # Independent pages, even when prefetch order changes.
        return result

    def _encode_image(self, image, repaired, language, dialogue, *args, profile, **kwargs):
        # Use the real layout pass. Preserve identity samples outside the mock OCR box losslessly.
        encoded, warnings = super()._encode_image(image, repaired, language, dialogue, *args,
                                                 profile=profile, **kwargs)
        with server.Image.open(io.BytesIO(base64.b64decode(encoded))) as rendered:
            image.paste(rendered.crop((45, 190, 180, 260)), (45, 190))
        image.paste((17, 201, 73), (4, 40, 32, 60))
        out = io.BytesIO()
        image.save(out, "WEBP", lossless=True, method=0)
        return base64.b64encode(out.getvalue()).decode(), warnings


async def run(port):
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: loop.call_soon_threadsafe(stop.set))
    engine = MockEngine()
    app = server.create_app(engine)

    async def stats(request):
        return web.json_response(dict(calls=engine.calls, evictions=len(app[server.SERVICE_KEY].evicted)))

    app.router.add_get("/test/stats", stats)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", port).start()
        print("READY", runner.addresses[0][1], flush=True)
        if not sys.stdin.isatty():
            import threading

            def watch():
                sys.stdin.readline()
                loop.call_soon_threadsafe(stop.set)

            threading.Thread(target=watch, daemon=True).start()
        await stop.wait()
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--cache-dir", type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(LIVE_DISK_CACHE_DIR=str(args.cache_dir), LIVE_CACHE_MAX_ENTRIES="32",
                      LIVE_DISK_CACHE_ENABLED="1", LIVE_CACHE_METADATA="1")
    family = offline_font()
    with patch.object(server.typeset, "SYMBOL_FALLBACK", family), patch.object(
            server.typeset, "font_for", return_value=family):
        asyncio.run(run(args.port))
