"""Offline unit tests for Everyweeb's compact folder translation CLI."""

import base64
import io
import json
from pathlib import Path
from tests.workspace_temp import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from PIL import Image

from app import cli


def _save_page(path: Path, color):
    Image.new("RGB", (64, 64), color).save(path, format="PNG")


def _png_b64(color):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class FolderCliTests(unittest.IsolatedAsyncioTestCase):
    async def test_output_collisions_fail_before_start_even_on_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ("01.jpg", "01.png", "Page.png", "page.jpg")
            for name in names:
                (root / name).touch()
            engine = SimpleNamespace(start=AsyncMock())
            with self.assertRaisesRegex(ValueError, "Rename") as error:
                await cli.translate_folder(root, root / "out", engine=engine, resume=True)
            for name in names:
                self.assertIn(name, str(error.exception))
            engine.start.assert_not_awaited()
            self.assertFalse((root / "out").exists())

    def test_resume_requires_decodable_matching_format(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "page.png"
            for fmt in ("PNG", "WEBP"):
                Image.new("RGB", (32, 32), "red").save(path, fmt)
                self.assertTrue(cli.valid_output(path, fmt))
                self.assertFalse(cli.valid_output(path, "PNG" if fmt == "WEBP" else "WEBP"))
                path.write_bytes(path.read_bytes()[:32])
                self.assertFalse(cli.valid_output(path, fmt))
            path.write_bytes(b"corrupt")
            self.assertFalse(cli.valid_output(path, "PNG"))

    def test_natural_numeric_ordering(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("page10.png", "page2.png", "page1.png", "notes.txt"):
                (root / name).write_bytes(b"x")
            ordered = [p.name for p in cli.list_chapter_images(root)]
            self.assertEqual(ordered, ["page1.png", "page2.png", "page10.png"])

    async def test_translate_folder_renders_pages_rolls_context_and_resumes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir = root / "chapter_01"
            out_dir = root / "out"
            in_dir.mkdir()
            _save_page(in_dir / "01.png", (255, 255, 255))
            _save_page(in_dir / "02.png", (240, 240, 240))

            seen_contexts = []
            seen_glossaries = []

            async def fake_translate(image, **kwargs):
                seen_contexts.append(list(kwargs["context"]))
                seen_glossaries.append(dict(kwargs.get("glossary") or {}))
                idx = len(seen_contexts)
                return {
                    "status": "ok",
                    "language": "ja",
                    "model": "qwen3_4b",
                    "bubbles": [{"id": "b001", "text": f"Line {idx}"}],
                    "context_out": [{"src": f"src{idx}", "text": f"Line {idx}"}],
                    "glossary_out": {"リナ": "Rina"} if idx == 1 else {"リナ": "Rina", "健": "Ken"},
                    "image_base64": _png_b64((200, 220, 255)),
                    "render_warning_count": 0,
                    "timings": {"total_ms": 50.0},
                }

            engine = SimpleNamespace(start=AsyncMock(), close=AsyncMock(), translate_page=AsyncMock(side_effect=fake_translate))
            summary = await cli.translate_folder(in_dir, out_dir, target_lang="en", engine=engine)
            self.assertEqual(summary["pages_total"], 2)
            self.assertTrue((out_dir / "01.png").is_file())
            self.assertTrue((out_dir / "02.png").is_file())
            self.assertTrue((out_dir / "summary.json").is_file())
            self.assertEqual(seen_contexts[0], [])
            self.assertEqual(seen_contexts[1], [{"src": "src1", "text": "Line 1"}])
            self.assertEqual(seen_glossaries[0], {})
            self.assertEqual(seen_glossaries[1], {"リナ": "Rina"})

            # Resume skips existing rendered pages without re-calling the engine.
            engine.translate_page.reset_mock()
            resumed = await cli.translate_folder(in_dir, out_dir, target_lang="en", resume=True, engine=engine)
            self.assertEqual(engine.translate_page.await_count, 0)
            self.assertTrue(all(page.get("skipped") for page in resumed["pages"]))
            report = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(report["pages_total"], 2)


if __name__ == "__main__":
    unittest.main()
