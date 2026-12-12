"""Verified public model catalog and NVIDIA GTX/RTX hardware profiles."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

LLAMA_TAG = "b12306"
# Verified SHA-256 of the 56,255,988-byte GitHub codeload ZIP for MIT_REV.
MIT_ARCHIVE_SHA256: str = "ac8840176983f2955257b55745a4075b257136d02d7331d130b5301767850640"
MIT_REV = "0a8c4c5b9c89dcd7ef32984ee1c400157225c58e"

LLAMA_RELEASE_BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}"

LLAMA_BACKENDS: dict[str, tuple[tuple[str, str], ...]] = {
    "cuda-12.4": (
        (
            "cudart-llama-bin-win-cuda-12.4-x64.zip",
            "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
        ),
        (
            f"llama-{LLAMA_TAG}-bin-win-cuda-12.4-x64.zip",
            "d906a7a395a5f3f2c69dbd4b6fd44cc6e46a261335b70675943a8d7b04c3e67a",
        ),
    ),
    "cuda-13.5": (
        (
            "cudart-llama-bin-win-cuda-13.5-x64.zip",
            "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
        ),
        (
            f"llama-{LLAMA_TAG}-bin-win-cuda-13.5-x64.zip",
            "0d72c816339e6f6a9baac1f8c9182587c61014ac7234cac327e376bc8ad77b87",
        ),
    ),
    "vulkan": (
        (
            f"llama-{LLAMA_TAG}-bin-win-vulkan-x64.zip",
            "2a2dfdf697dc3a6385a73b2064beec7d22256fe7830b033636256d7d0a2d3d03",
        ),
    ),
}


@dataclass(frozen=True)
class ModelSpec:
    id: str
    display_name: str
    repo: str
    revision: str
    filename: str
    sha256: str
    size_mb: int
    min_vram_mb: int
    license: str
    disable_thinking: bool = False


LLM_CATALOG: dict[str, ModelSpec] = {
    "qwen3_1.7b": ModelSpec(
        id="qwen3_1.7b",
        display_name="Qwen3 1.7B (Ultra-Light · 4 GB VRAM)",
        repo="unsloth/Qwen3-1.7B-GGUF",
        revision="d7f544eead698dbd1f15126ef60b45a1e1933222",
        filename="Qwen3-1.7B-Q4_K_M.gguf",
        sha256="b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897",
        size_mb=1056,
        min_vram_mb=3500,
        license="Apache-2.0",
        disable_thinking=True,
    ),
    "qwen3_4b": ModelSpec(
        id="qwen3_4b",
        display_name="Qwen3 4B Instruct (Balanced · 6–8 GB VRAM)",
        repo="unsloth/Qwen3-4B-Instruct-2507-GGUF",
        revision="a06e946bb6b655725eafa393f4a9745d460374c9",
        filename="Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        sha256="3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
        size_mb=2382,
        min_vram_mb=5500,
        license="Apache-2.0",
        disable_thinking=True,
    ),
    "qwen3.5_4b": ModelSpec(
        id="qwen3.5_4b",
        display_name="Qwen3.5 4B (Fast Context · 6–8 GB VRAM)",
        repo="unsloth/Qwen3.5-4B-GGUF",
        revision="e87f176479d0855a907a41277aca2f8ee7a09523",
        filename="Qwen3.5-4B-Q4_K_M.gguf",
        sha256="00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
        size_mb=2614,
        min_vram_mb=6000,
        license="Apache-2.0",
        disable_thinking=True,
    ),
    "qwen2.5_7b": ModelSpec(
        id="qwen2.5_7b",
        display_name="Qwen2.5 7B Instruct (Strong VI/EN · 8–12 GB VRAM)",
        repo="bartowski/Qwen2.5-7B-Instruct-GGUF",
        revision="8911e8a47f92bac19d6f5c64a2e2095bd2f7d031",
        filename="Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        sha256="65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423",
        size_mb=4466,
        min_vram_mb=8000,
        license="Apache-2.0",
        disable_thinking=False,
    ),
    "qwen3_8b": ModelSpec(
        id="qwen3_8b",
        display_name="Qwen3 8B (High Quality · 10–12 GB VRAM)",
        repo="Qwen/Qwen3-8B-GGUF",
        revision="7c41481f57cb95916b40956ab2f0b139b296d974",
        filename="Qwen3-8B-Q4_K_M.gguf",
        sha256="d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785",
        size_mb=4795,
        min_vram_mb=9500,
        license="Apache-2.0",
        disable_thinking=True,
    ),
    "qwen3.5_9b": ModelSpec(
        id="qwen3.5_9b",
        display_name="Qwen3.5 9B (Best Quality · 12–16+ GB VRAM)",
        repo="unsloth/Qwen3.5-9B-GGUF",
        revision="3885219b6810b007914f3a7950a8d1b469d598a5",
        filename="Qwen3.5-9B-Q4_K_M.gguf",
        sha256="03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8",
        size_mb=5417,
        min_vram_mb=11000,
        license="Apache-2.0",
        disable_thinking=True,
    ),
}

MODEL_IDS = ("auto", *LLM_CATALOG.keys())

VISION_ASSETS = {
    "ctd": {
        "filename": "comictextdetector.pt",
        "url": "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt",
        "sha256": "1f90fa60aeeb1eb82e2ac1167a66bf139a8a61b8780acd351ead55268540cccb",
        "license": "GPL-3.0",
    },
    "lama": {
        "filename": "lama_large_512px.ckpt",
        "repo": "dreMaz/AnimeMangaInpainting",
        "revision": "2953a4e935bf01ad1471f6cbfd26ab81abeeb92d",
        "sha256": "11d30fbb3000fb2eceae318b75d9ced9229d99ae990a7f8b3ac35c8d31f2c935",
        "license": "MIT",
    },
    "ocr48px": {
        "filename": "ocr_ar_48px.ckpt",
        "url": "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/ocr_ar_48px.ckpt",
        "sha256": "29daa46d080818bb4ab239a518a88338cbccff8f901bef8c9db191a7cb97671d",
        "license": "GPL-3.0",
    },
    "ocr48px_dict": {
        "filename": "alphabet-all-v7.txt",
        "url": "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/alphabet-all-v7.txt",
        "sha256": "f5722368146aa0fbcc9f4726866e4efc3203318ebb66c811d8cbbe915576538a",
        "license": "GPL-3.0",
    },
    "bubble_detector": {
        "dir": "comic-text-and-bubble-detector",
        "repo": "ogkalu/comic-text-and-bubble-detector",
        "revision": "16e8a622f91fabc6b5b65c96d32d1183f8843546",
        "files": {
            "model.safetensors": "037930a861e67870eb345be01b28cc70d7e2b7956528e48ee0ebdb0c093df80d",
            "config.json": None,
            "preprocessor_config.json": None,
        },
        "license": "Apache-2.0",
    },
    "hayai_ocr": {
        "dir": "hayai-ocr-v2.7-supernova",
        "repo": "JustANormalTinkerer/hayai-ocr-v2.7-supernova",
        "revision": "90fc61482c33858ee9ea227cd797f6fdff33345c",
        "files": {
            "model.safetensors": "3d8c1971cfb7d2e6d8070041389673ceefed5dc597c9cefbc13be54f837f53cf",
            "config.json": None,
            "configuration_hayai.py": None,
            "modeling_hayai.py": None,
            "preprocessor_config.json": None,
            "processing_hayai.py": None,
            "processor_config.json": None,
            "tokenizer.json": None,
            "tokenizer_config.json": None,
        },
        "license": "Apache-2.0",
    },
    "manga_ocr": {
        "dir": "manga_ocr",
        "repo": "kha-white/manga-ocr-base",
        "revision": "aa6573bd10b0d446cbf622e29c3e084914df9741",
        "files": {
            "pytorch_model.bin": "c63e0bb5b3ff798c5991de18a8e0956c7ee6d1563aca6729029815eda6f5c2eb",
            "config.json": None,
            "preprocessor_config.json": None,
            "special_tokens_map.json": None,
            "tokenizer_config.json": None,
            "vocab.txt": None,
        },
        "license": "Apache-2.0",
    },
}

OFL_FONTS: tuple[tuple[str, str, str], ...] = (
    ("patrickhand", "PatrickHand-Regular.ttf", "PatrickHand-Regular.ttf"),
    ("bevietnampro", "BeVietnamPro-Medium.ttf", "BeVietnamPro-Medium.ttf"),
    ("bangers", "Bangers-Regular.ttf", "Bangers.ttf"),
    ("mplusrounded1c", "MPLUSRounded1c-Bold.ttf", "MPLUSRounded1c-Bold.ttf"),
    ("nunito", "Nunito%5Bwght%5D.ttf", "Nunito.ttf"),
)

PreloadMode = Literal["minimal", "lazy_ocr", "full"]
VisionDtype = Literal["float32", "float16", "bfloat16"]


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    description: str
    torch_index: str          # "cu124" | "cu128" | "cpu"
    torch_packages: tuple[str, ...]
    llama_backend: str        # "cuda-12.4" | "cuda-13.5" | "vulkan"
    vision_device: str        # "cuda" | "cpu"
    vision_dtype: VisionDtype
    preload_mode: PreloadMode
    ctd_detect_size: int
    max_crop_size: int
    llama_gpu_layers: int
    llama_ctx_size: int
    llama_batch_size: int
    llama_ubatch_size: int
    flash_attn: bool
    kv_cache_type: str | None
    default_model: str
    vram_budget_mb: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    def gpu_layers_for(self, model_id: str) -> int:
        """Keep llama-server inside VRAM headroom if the user picks a larger model."""
        if self.llama_gpu_layers <= 0:
            return 0
        spec = LLM_CATALOG.get(model_id)
        if spec is None or self.vram_budget_mb <= 0:
            return self.llama_gpu_layers
        # Reserve ~1.4 GB for minimal/lazy vision + OS compositor headroom.
        available = self.vram_budget_mb - 1400
        if spec.size_mb <= available:
            return self.llama_gpu_layers
        if available <= 700:
            return 0
        # Estimate proportional offload capped conservatively.
        ratio = max(0.25, min(0.85, available / max(1, spec.size_mb)))
        return max(8, min(self.llama_gpu_layers, int(36 * ratio)))


TORCH_CU124 = ("torch==2.6.0", "torchvision==0.21.0")
TORCH_CU128 = ("torch==2.9.1", "torchvision==0.24.1")
TORCH_CPU = ("torch==2.6.0", "torchvision==0.21.0")


PROFILES: dict[str, HardwareProfile] = {
    "low_4gb": HardwareProfile(
        name="low_4gb",
        description="4 GB VRAM GPUs (GTX 1650 / GTX 1050 Ti / RTX 3050 4GB)",
        torch_index="cu124",
        torch_packages=TORCH_CU124,
        llama_backend="cuda-12.4",
        vision_device="cuda",
        vision_dtype="float16",
        preload_mode="minimal",
        ctd_detect_size=1024,
        max_crop_size=512,
        llama_gpu_layers=99,
        llama_ctx_size=2048,
        llama_batch_size=256,
        llama_ubatch_size=256,
        flash_attn=False,
        kv_cache_type=None,
        default_model="qwen3_1.7b",
        vram_budget_mb=4096,
    ),
    "gtx_pascal": HardwareProfile(
        name="gtx_pascal",
        description="NVIDIA GTX 10-series Pascal (sm_61: GTX 1060 / 1070 / 1080, 6–11 GB)",
        torch_index="cu124",
        torch_packages=TORCH_CU124,
        llama_backend="cuda-12.4",
        vision_device="cuda",
        vision_dtype="float32",
        preload_mode="lazy_ocr",
        ctd_detect_size=1280,
        max_crop_size=640,
        llama_gpu_layers=99,
        llama_ctx_size=3072,
        llama_batch_size=512,
        llama_ubatch_size=256,
        flash_attn=False,
        kv_cache_type=None,
        default_model="qwen3_4b",
        vram_budget_mb=6144,
    ),
    "mid_6gb": HardwareProfile(
        name="mid_6gb",
        description="6 GB Turing/Ampere/Ada GPUs (GTX 1660 / RTX 2060 / RTX 3060 Laptop)",
        torch_index="cu124",
        torch_packages=TORCH_CU124,
        llama_backend="cuda-12.4",
        vision_device="cuda",
        vision_dtype="float16",
        preload_mode="lazy_ocr",
        ctd_detect_size=1280,
        max_crop_size=640,
        llama_gpu_layers=99,
        llama_ctx_size=3072,
        llama_batch_size=512,
        llama_ubatch_size=512,
        flash_attn=True,
        kv_cache_type="q8_0",
        default_model="qwen3_4b",
        vram_budget_mb=6144,
    ),
    "rtx_8gb": HardwareProfile(
        name="rtx_8gb",
        description="8 GB RTX GPUs (RTX 2070 / 3060 Ti / 3070 / 4060)",
        torch_index="cu124",
        torch_packages=TORCH_CU124,
        llama_backend="cuda-12.4",
        vision_device="cuda",
        vision_dtype="bfloat16",
        preload_mode="full",
        ctd_detect_size=1536,
        max_crop_size=640,
        llama_gpu_layers=99,
        llama_ctx_size=4096,
        llama_batch_size=512,
        llama_ubatch_size=512,
        flash_attn=True,
        kv_cache_type="q8_0",
        default_model="qwen3_4b",
        vram_budget_mb=8192,
    ),
    "rtx_high": HardwareProfile(
        name="rtx_high",
        description="12–24+ GB RTX GPUs (RTX 3060 12GB / 4070 / 4080 / 4090 / 50-series)",
        torch_index="cu124",
        torch_packages=TORCH_CU124,
        llama_backend="cuda-12.4",
        vision_device="cuda",
        vision_dtype="bfloat16",
        preload_mode="full",
        ctd_detect_size=1536,
        max_crop_size=640,
        llama_gpu_layers=99,
        llama_ctx_size=4096,
        llama_batch_size=512,
        llama_ubatch_size=512,
        flash_attn=True,
        kv_cache_type="q8_0",
        default_model="qwen3.5_9b",
        vram_budget_mb=16384,
    ),
    "vulkan_fallback": HardwareProfile(
        name="vulkan_fallback",
        description="Vulkan GPU fallback (legacy NVIDIA drivers or non-CUDA Vulkan GPUs)",
        torch_index="cpu",
        torch_packages=TORCH_CPU,
        llama_backend="vulkan",
        vision_device="cpu",
        vision_dtype="float32",
        preload_mode="minimal",
        ctd_detect_size=1024,
        max_crop_size=512,
        llama_gpu_layers=99,
        llama_ctx_size=3072,
        llama_batch_size=256,
        llama_ubatch_size=256,
        flash_attn=False,
        kv_cache_type=None,
        default_model="qwen3_4b",
        vram_budget_mb=0,
    ),
}


def profile_names() -> tuple[str, ...]:
    return ("auto", *PROFILES.keys())
