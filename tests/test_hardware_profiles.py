"""Verify automatic NVIDIA GTX/RTX profile selection and CUDA/Vulkan fallbacks."""

import unittest

from app.hardware import GpuInfo, infer_cc_from_name, select_profile
from app.profiles import LLM_CATALOG


class HardwareProfileTests(unittest.TestCase):
    def test_gtx_1060_pascal_selects_cu124_fp32_no_flash_attn(self):
        gpu = GpuInfo("NVIDIA GeForce GTX 1060 6GB", 6144, 400, "560.94", (6, 1))
        profile = select_profile(gpu)
        self.assertEqual(profile.name, "gtx_pascal")
        self.assertEqual(profile.torch_index, "cu124")
        self.assertEqual(profile.vision_dtype, "float32")
        self.assertEqual(profile.llama_backend, "cuda-12.4")
        self.assertFalse(profile.flash_attn)
        self.assertIsNone(profile.kv_cache_type)
        self.assertEqual(profile.preload_mode, "lazy_ocr")
        self.assertEqual(profile.default_model, "qwen3_4b")

    def test_gtx_1080_ti_11gb_pascal_upgrades_default_model_while_keeping_fp32(self):
        gpu = GpuInfo("NVIDIA GeForce GTX 1080 Ti", 11264, 500, "560.94", (6, 1))
        profile = select_profile(gpu)
        self.assertEqual(profile.name, "gtx_pascal")
        self.assertEqual(profile.vision_dtype, "float32")
        self.assertFalse(profile.flash_attn)
        self.assertEqual(profile.default_model, "qwen2.5_7b")

    def test_gtx_1650_4gb_selects_low_4gb_and_caps_layers_for_larger_models(self):
        gpu = GpuInfo("NVIDIA GeForce GTX 1650", 4096, 300, "566.03", (7, 5))
        profile = select_profile(gpu)
        self.assertEqual(profile.name, "low_4gb")
        self.assertEqual(profile.torch_index, "cu124")
        self.assertEqual(profile.vision_dtype, "float16")
        self.assertEqual(profile.preload_mode, "minimal")
        self.assertEqual(profile.ctd_detect_size, 1024)
        self.assertEqual(profile.default_model, "qwen3_1.7b")
        self.assertEqual(profile.gpu_layers_for("qwen3_1.7b"), 99)
        self.assertLess(profile.gpu_layers_for("qwen3_8b"), 99)
        self.assertGreaterEqual(profile.gpu_layers_for("qwen3_8b"), 8)

    def test_gtx_1660_6gb_turing_enables_fp16_and_flash_attn(self):
        gpu = GpuInfo("NVIDIA GeForce GTX 1660 SUPER", 6144, 500, "566.03", (7, 5))
        profile = select_profile(gpu)
        self.assertEqual(profile.name, "mid_6gb")
        self.assertEqual(profile.vision_dtype, "float16")
        self.assertTrue(profile.flash_attn)
        self.assertEqual(profile.kv_cache_type, "q8_0")
        self.assertEqual(profile.default_model, "qwen3_4b")

    def test_rtx_3070_8gb_ampere_enables_bf16_full_preload(self):
        gpu = GpuInfo("NVIDIA GeForce RTX 3070", 8192, 600, "566.03", (8, 6))
        profile = select_profile(gpu)
        self.assertEqual(profile.name, "rtx_8gb")
        self.assertEqual(profile.torch_index, "cu124")
        self.assertEqual(profile.vision_dtype, "bfloat16")
        self.assertEqual(profile.preload_mode, "full")
        self.assertEqual(profile.default_model, "qwen3_4b")

    def test_rtx_5070_ti_blackwell_selects_cu128_and_qwen35_9b(self):
        gpu = GpuInfo("NVIDIA GeForce RTX 5070 Ti", 16303, 900, "572.16", (12, 0))
        profile = select_profile(gpu)
        self.assertEqual(profile.name, "rtx_high")
        self.assertEqual(profile.torch_index, "cu128")
        self.assertEqual(profile.llama_backend, "cuda-13.5")
        self.assertEqual(profile.vision_dtype, "bfloat16")
        self.assertEqual(profile.default_model, "qwen3.5_9b")

    def test_old_nvidia_driver_falls_back_to_vulkan(self):
        gpu = GpuInfo("NVIDIA GeForce GTX 1060 6GB", 6144, 200, "512.95", (6, 1))
        profile = select_profile(gpu)
        self.assertEqual(profile.name, "vulkan_fallback")
        self.assertEqual(profile.llama_backend, "vulkan")
        self.assertFalse(profile.flash_attn)

    def test_no_gpu_selects_vulkan_fallback(self):
        profile = select_profile(None)
        self.assertEqual(profile.name, "vulkan_fallback")
        self.assertEqual(profile.vision_device, "cpu")
        self.assertEqual(profile.vision_dtype, "float32")
        self.assertEqual(profile.llama_backend, "vulkan")

    def test_explicit_vulkan_override_disables_flash_attn(self):
        gpu = GpuInfo("NVIDIA GeForce RTX 4070", 12288, 500, "566.03", (8, 9))
        profile = select_profile(gpu, override_backend="vulkan")
        self.assertEqual(profile.llama_backend, "vulkan")
        self.assertFalse(profile.flash_attn)
        self.assertIsNone(profile.kv_cache_type)

    def test_infer_cc_from_name(self):
        self.assertEqual(infer_cc_from_name("NVIDIA GeForce GTX 1060 6GB"), (6, 1))
        self.assertEqual(infer_cc_from_name("NVIDIA GeForce GTX 1650"), (7, 5))
        self.assertEqual(infer_cc_from_name("NVIDIA GeForce RTX 3060"), (8, 6))
        self.assertEqual(infer_cc_from_name("NVIDIA GeForce RTX 4090"), (8, 9))
        self.assertEqual(infer_cc_from_name("NVIDIA GeForce RTX 5070 Ti"), (12, 0))

    def test_all_catalog_models_are_apache_2_with_valid_sha256(self):
        for model_id, spec in LLM_CATALOG.items():
            with self.subTest(model_id=model_id):
                self.assertEqual(spec.license, "Apache-2.0")
                self.assertEqual(len(spec.sha256), 64)
                self.assertTrue(all(ch in "0123456789abcdef" for ch in spec.sha256))
                self.assertNotIn("abliterat", spec.filename.lower())
                self.assertNotIn("abliterat", spec.repo.lower())


if __name__ == "__main__":
    unittest.main()
