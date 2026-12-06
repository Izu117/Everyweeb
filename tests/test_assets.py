"""Verify SHA-256 checks, safe ZIP extraction, and CUDA->Vulkan fallback in app.assets."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from app import assets
from app.profiles import LLAMA_BACKENDS


class AssetsTests(unittest.TestCase):
    def test_sha256_file_and_existing_mismatch(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "weights.bin"
            payload = b"everyweeb-test-payload"
            target.write_bytes(payload)
            digest = sha256(payload).hexdigest()
            self.assertEqual(assets.sha256_file(target), digest)
            self.assertEqual(assets.download_file("https://example.invalid/weights.bin", target, digest), target)
            with self.assertRaisesRegex(RuntimeError, "Checksum mismatch"):
                assets.download_file("https://example.invalid/weights.bin", target, "0" * 64)

    def test_safe_extract_zip_blocks_path_traversal(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "bad.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("../escape.txt", "blocked")
            with self.assertRaisesRegex(ValueError, "Unsafe ZIP entry"):
                assets.safe_extract_zip(archive, root / "out")

    def test_install_llama_falls_back_from_cuda_to_vulkan(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe_name = "llama-server.exe" if assets.os.name == "nt" else "llama-server"

            def fake_download(url, target, expected_sha=None):
                target.parent.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(target, "w") as zf:
                    zf.writestr(exe_name, b"binary")
                return target

            probed = []

            def fake_probe(executable, backend):
                probed.append(backend)
                return backend == "vulkan"

            from app.hardware import GpuInfo, resolve_runtime_profile
            from app.runtime import save_local_config

            save_local_config({"profile": "mid_6gb", "llama_backend": "cuda-12.4"}, root=root)
            with patch.object(assets, "download_file", side_effect=fake_download), \
                    patch.object(assets, "_probe_llama_device", side_effect=fake_probe):
                active = assets.install_llama(root, "cuda-12.4", allow_vulkan_fallback=True)
            self.assertEqual(active, "vulkan")
            self.assertEqual(probed, ["cuda-12.4", "vulkan"])
            self.assertEqual((root / "vendor" / "llama" / ".backend").read_text(encoding="utf-8").strip(), "vulkan")
            # Confirm config.local.json was synced so server disables CUDA-only FlashAttn flags.
            fake_gpu = GpuInfo("NVIDIA GeForce GTX 1660", 6144, 500, "560.94", (7, 5))
            with patch("app.hardware.probe_nvidia_smi", return_value=fake_gpu):
                profile = resolve_runtime_profile(root)
            self.assertEqual(profile.llama_backend, "vulkan")
            self.assertFalse(profile.flash_attn)
            self.assertIsNone(profile.kv_cache_type)

    def test_all_llama_backend_archives_have_64hex_sha256(self):
        for backend, archives in LLAMA_BACKENDS.items():
            self.assertTrue(archives)
            for name, digest in archives:
                with self.subTest(backend=backend, name=name):
                    self.assertEqual(len(digest), 64)
                    self.assertTrue(all(ch in "0123456789abcdef" for ch in digest))


if __name__ == "__main__":
    unittest.main()
