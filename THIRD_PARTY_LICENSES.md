# Third-Party Licenses & Model Provenance

Everyweeb itself is released under **GPL-3.0-or-later** (`LICENSE`) to stay fully compatible with the upstream vision modules downloaded from `manga-image-translator`. No model weights, third-party binaries, or copyrighted images are committed to this repository; `setup.ps1` fetches verified public assets on demand and validates SHA-256 checksums.

## Runtime & Code Dependencies

| Component | Source | License |
| :--- | :--- | :--- |
| `llama.cpp` (`b12306` Windows CUDA / Vulkan binaries) | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT |
| `manga-image-translator` (pinned commit `0a8c4c5b`, vision detection/inpainting/48px OCR modules) | [zyddnys/manga-image-translator](https://github.com/zyddnys/manga-image-translator) | GPL-3.0 |
| PyTorch / torchvision | [pytorch/pytorch](https://github.com/pytorch/pytorch) | BSD-3-Clause |
| Hugging Face Transformers / Safetensors | [huggingface/transformers](https://github.com/huggingface/transformers) | Apache-2.0 |

## Vision & OCR Models

| Model | Repository | License |
| :--- | :--- | :--- |
| Comic Text & Bubble Detector (RT-DETR-v2) | [ogkalu/comic-text-and-bubble-detector](https://huggingface.co/ogkalu/comic-text-and-bubble-detector) | Apache-2.0 |
| Hayai OCR v2.7 Supernova | [JustANormalTinkerer/hayai-ocr-v2.7-supernova](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova) | Apache-2.0 |
| Manga OCR Base (optional fallback) | [kha-white/manga-ocr-base](https://huggingface.co/kha-white/manga-ocr-base) | Apache-2.0 |
| AnimeMangaInpainting (`lama_large_512px.ckpt`) | [dreMaz/AnimeMangaInpainting](https://huggingface.co/dreMaz/AnimeMangaInpainting) | MIT |
| Comic Text Detector & `ocr_ar_48px` (`beta-0.3` release) | [zyddnys/manga-image-translator](https://github.com/zyddnys/manga-image-translator/releases/tag/beta-0.3) | GPL-3.0 |

## Translation LLMs (GGUF)

All built-in translation models in Everyweeb are public, SFW, and licensed under **Apache-2.0**:

| Model ID | Repository | Quantization | License |
| :--- | :--- | :--- | :--- |
| `qwen3_1.7b` | [unsloth/Qwen3-1.7B-GGUF](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF) | `Q4_K_M` | Apache-2.0 |
| `qwen3_4b` | [unsloth/Qwen3-4B-Instruct-2507-GGUF](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF) | `Q4_K_M` | Apache-2.0 |
| `qwen3.5_4b` | [unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) | `Q4_K_M` | Apache-2.0 |
| `qwen2.5_7b` | [bartowski/Qwen2.5-7B-Instruct-GGUF](https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF) | `Q4_K_M` | Apache-2.0 |
| `qwen3_8b` | [Qwen/Qwen3-8B-GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF) | `Q4_K_M` | Apache-2.0 |
| `qwen3.5_9b` | [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) | `Q4_K_M` | Apache-2.0 |

## Fonts

All default lettering fonts are downloaded automatically from [google/fonts](https://github.com/google/fonts) under the **SIL Open Font License 1.1 (OFL)**:

- `PatrickHand-Regular.ttf` (Dialogue & SFX notes — full English + Vietnamese diacritics)
- `BeVietnamPro-Medium.ttf` (Secondary dialogue font — full English + Vietnamese)
- `Bangers.ttf` (Display comic SFX)
- `MPLUSRounded1c-Bold.ttf` (Symbol & punctuation fallback)
- `Nunito.ttf` (Additional fallback)

If you prefer your own local comic font, place a `.ttf` file named `custom-dialogue.ttf` inside `fonts/` (ignored by Git) or set `EVERYWEEB_DIALOGUE_FONT`.
