<p align="center">
  <img src="docs/logo.png" alt="Everyweeb logo" width="96" height="96">
</p>

<h1 align="center">Everyweeb</h1>

<p align="center">
  <a href="https://github.com/Izu117/Everyweeb/actions/workflows/ci.yml"><img src="https://github.com/Izu117/Everyweeb/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/Izu117/Everyweeb/releases/latest"><img src="https://img.shields.io/github/v/release/Izu117/Everyweeb?color=38bdf8" alt="Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-blue.svg" alt="License: GPL v3"></a>
</p>

**100% Local Live Manga Translator for NVIDIA GTX & RTX GPUs** — read Japanese and Chinese manga directly in Chrome, Edge, or Brave, or batch-translate chapter folders offline with zero cloud APIs.

[English](README.md) · [Tiếng Việt](README.vi.md) · [Download Release](https://github.com/Izu117/Everyweeb/releases/latest) · [Extension Guide](extension/README.md) · [Licenses](THIRD_PARTY_LICENSES.md)

![Everyweeb translating dialogue in Pepper&Carrot](docs/everyweeb-demo.gif)

*Adapted from [Pepper&Carrot](https://www.peppercarrot.com/) by David Revoy ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Dialogue translated by Everyweeb.*

![Everyweeb Real Before and After Demo](docs/demo-before-after.png)

![Everyweeb Multi-Language Showcase](docs/demo-multilang.png)

---

## Why Everyweeb? (Comparison)

| Feature | **Everyweeb** | Offline Desktop Translators (`MIT` / `BallonsTranslator`) | Cloud Browser Extensions (Paid) |
| :--- | :---: | :---: | :---: |
| **100% Local & Free Forever** (0 cloud uploads, 0 API keys) | **Yes** | Yes | No (paid credits / uploads) |
| **Live Browser Extension** (5-page prefetch + background chapter pre-translate) | **Yes** | No (file / desktop workflow) | Yes |
| **`<canvas>` & Lazy-Load Reader Support** | **Yes** | No | Partial |
| **Hover X-Ray / Study Mode** (selectable raw JP/ZH + Yomitan friendly) | **Yes** | Desktop editor only | Rare / Paid |
| **Auto Chapter Glossary** (per-series name consistency) | **Yes** | Manual | Paid tier |
| **BYO Local LLM** (Built-in `llama-server` **or** Ollama / LM Studio) | **Yes** | Partial | No |
| **Zero-LaMa White-Bubble Wipe** (~17 ms/page redraw) | **Yes** | Full LaMa pass | Server-side |
| **GTX 4–6 GB (`sm_61`) to RTX 50xx (`sm_120`) Auto-Profiles** | **Yes** | Manual setup | Cloud GPU |

---

## Measured Local Benchmark (RTX 5070 Ti 16 GB · `qwen3.5_9b`)

Real end-to-end timings measured locally on 1200×1660 full-color Japanese comic pages (*Pepper&Carrot* Ep.06, CC BY 4.0) with all vision models + Qwen3.5-9B resident (`~10.5 GB` steady-state VRAM):

| Stage | Measured Time | Engine |
| :--- | :--- | :--- |
| Bubble & Text Detection | `368–401 ms` | RT-DETR-v2 + Comic Text Detector |
| Japanese / Chinese OCR | **`69–131 ms`** | Hayai OCR v2.7 Supernova / `ocr_ar_48px` |
| Solid-White Bubble Redraw | **`17–18 ms`** | 0-LaMa interior wipe (LaMa only for art/screentone) |
| Local LLM Translation | `0.95–1.28 s` | `llama-server` (`Qwen3.5-9B Q4_K_M`, 0 cloud calls) |
| **Total per Page (PNG)** | **`2.0–3.1 s`** | **0 render warnings** (instant `<50 ms` on prefetched cache hits) |

---

## Highlights

- **Zero-Python Install & Native Windows System Tray (`EveryweebTray.exe`)**:
  - `Install.bat` automatically downloads a SHA-256 verified portable `uv` runtime and isolated Python 3.11 inside the project folder — **you never need to install Python yourself**.
  - Launch **`EveryweebTray.exe`** (~27 KB native Windows Tray app with Job Object process cleanup) — runs silently in the system tray with **no black console window**, live VRAM status, log viewer, and 1-click access to the built-in **Web Dashboard & Drag-and-Drop Before/After Playground** at `http://127.0.0.1:8765/`.
- **100% Local & Private**: Every OCR, inpainting, and LLM step runs strictly on `127.0.0.1` (loopback-only). Zero image uploads, zero telemetry, zero API keys.
- **8 Target Languages Out of the Box**: Translate Japanese (`JA`) and Chinese (`ZH`) manga into **English (`en`)**, **Vietnamese (`vi`)**, **Spanish (`es`)**, **Brazilian Portuguese (`pt-BR`)**, **Indonesian (`id`)**, **French (`fr`)**, **German (`de`)**, or **Russian (`ru`)** with script-matched SIL OFL lettering.
- **Built-in `llama-server` OR Connect Your Ollama / LM Studio**: Already running Ollama (`http://127.0.0.1:11434/v1`) or LM Studio (`http://127.0.0.1:1234/v1`)? Point Everyweeb to it right from the extension popup (or `--llm-url`) — strictly loopback-only, zero duplicate 5 GB model downloads.
- **Hover X-Ray / Study Mode**: Turn on **Study Mode** (or hold **`Shift`** anytime) and hover any translated bubble to inspect the selectable raw Japanese/Chinese text (works directly with Yomitan / 10ten) with 1-click Copy.
- **GTX & RTX Auto-Profiles**: Automatically detects your NVIDIA GPU architecture (`sm_61` Pascal through `sm_120` Blackwell), VRAM (`4–24+ GB`), and driver version — picking the right PyTorch CUDA wheel (`cu124` / `cu128`), vision precision (`FP32` / `FP16` / `BF16`), `llama.cpp` backend (`CUDA` or `Vulkan` fallback), FlashAttention flags, and default model.
- **Dual-OCR & Clean Redraw**:
  - **RT-DETR-v2** + **Comic Text Detector** for accurate bubble containment and reading order, plus missed-column OCR recovery inside wide white bubbles.
  - **Hayai OCR v2.7 Supernova** for fast Japanese dialogue & SFX, paired with **`ocr_ar_48px`** for Traditional/Simplified Chinese bubbles.
  - Instant solid-white bubble interior wipe + native-DPI `lama_large_512px` patch inpainting with colored-glow cleanup for floating dialogue on full-color pages.
- **Localized Browser Extension (MV3)**: English by default, auto-switches to Vietnamese (`_locales/en` and `_locales/vi`). Supports long-strip lazy-load readers, single-page JS gallery readers, `<canvas>` readers, 5-page prefetching, **Background Chapter Pre-translate**, **Auto Chapter Glossary**, per-tab RAM cache auto-purge on close, and `Alt+V` original/translation toggle.
- **Compact Folder CLI**: Translate an entire local chapter folder with rolling 10-line context, automatic chapter name glossary propagation, optional custom glossary, and `--llm-url` support.

---

## GPU Compatibility Matrix (Auto-Selected by `setup.ps1`)

| Profile | Target GPUs | VRAM | PyTorch Wheel | Vision Dtype | `llama.cpp` Backend | FlashAttn / KV | Default LLM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`low_4gb`** | GTX 1650 / 1050 Ti / RTX 3050 4GB | 4 GB | `cu124` | `fp32` (Pascal) / `fp16` | `cuda-12.4` *(or Vulkan)* | Off / F16 | `qwen3_1.7b` |
| **`gtx_pascal`** | GTX 1060 / 1070 / 1080 (`sm_61`) | 6–11 GB | `cu124` *(keeps `sm_61`)* | **`fp32`** *(safe on Pascal)* | `cuda-12.4` *(Vulkan fallback)* | Off / F16 | `qwen3_4b` *(7B on 11 GB)* |
| **`mid_6gb`** | GTX 1660 / 1660S / RTX 2060 / 3060M | 6 GB | `cu124` | `fp16` / `bf16` | `cuda-12.4` | On / `q8_0` | `qwen3_4b` |
| **`rtx_8gb`** | RTX 2070 / 3060 Ti / 3070 / 4060 | 8 GB | `cu124` | `fp16` / `bf16` | `cuda-12.4` | On / `q8_0` | `qwen3_4b` |
| **`rtx_high`** | RTX 3060 12GB / 4070–4090 / **RTX 50xx** | 12–24+ GB | `cu124` / **`cu128`** (`sm_120`) | `bf16` | `cuda-12.4` / **`cuda-13.5`** | On / `q8_0` | `qwen3.5_9b` |
| **`vulkan_fallback`** | Legacy NVIDIA drivers (<528) or Vulkan GPUs | Any | `cpu` | `fp32` | **`vulkan`** | Off / F16 | `qwen3_4b` / `qwen3_1.7b` |

> **Why `cu124` for GTX 10-series?** PyTorch `cu128` wheels dropped `sm_61` (Pascal). Everyweeb's installer detects `sm_61` automatically and installs `torch==2.6.0+cu124` with `FP32` vision tensors so GTX 1060/1070/1080 cards work out of the box.

---

## Quick Start (Windows — 1-Click Install)

### Prerequisites
- Windows 10/11 (64-bit)
- NVIDIA GPU with recent drivers (recommended R528+ for CUDA 12.4; older drivers fall back to Vulkan automatically)
- **No manual Python or `uv` install required** — `Install.bat` automatically downloads a SHA-256 verified portable `uv` and isolated runtime into the app folder.

### 1. Download & Install
1. Download **`Everyweeb-v1.3.0-Windows.zip`** from the [Latest Release](https://github.com/Izu117/Everyweeb/releases/latest) *(or clone this repo)* and extract it to a folder (e.g., `C:\Everyweeb`).
2. Double-click **`Install.bat`**, or run in PowerShell:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

Optional flags:
```powershell
# Force Vulkan fallback backend
.\setup.ps1 -Backend vulkan

# Pick a specific profile and download multiple models
.\setup.ps1 -Profile mid_6gb -Models "qwen3_4b,qwen2.5_7b"

# Include MangaOCR fallback weights
.\setup.ps1 -IncludeMangaOcr
```

All downloaded Hugging Face models and `llama.cpp` archives are **SHA-256 verified** before activation.

### 2. Start the System Tray App & Live Browser Reader
1. Double-click **`EveryweebTray.exe`** *(or `Start-Live-Server.bat`)* — Everyweeb runs quietly in your Windows System Tray (zero console window) and opens the built-in **Web Dashboard & Drag-and-Drop Playground** at `http://127.0.0.1:8765/`.
2. Open `chrome://extensions` (or `edge://extensions` / `brave://extensions`), enable **Developer mode**, click **Load unpacked**, and select the `extension/` folder.
3. Open a manga chapter tab, click the **Everyweeb** icon, verify the green connection dot, and turn on **Auto-translate this site** (or click **Translate visible pages**).
4. Press **`Alt+V`** anytime to toggle between original and translated pages, or hold **`Shift`** to inspect & copy raw Japanese/Chinese text per bubble.

### 3. Translate a Local Chapter Folder (CLI)
```powershell
# Auto-detect Japanese/Chinese -> English PNG output
.\Translate-Folder.ps1 "C:\path\to\chapter" -TargetLang en

# Translate to Spanish, Vietnamese, Russian, etc. (en, vi, es, pt-BR, id, fr, de, ru)
.\Translate-Folder.ps1 "C:\path\to\chapter" -TargetLang es -Glossary .\rules\glossary.example.json -Resume

# Or reuse an existing local Ollama / LM Studio server (loopback-only)
.\.venv\Scripts\python.exe -m app.cli "C:\path\to\chapter" --target-lang en --llm-url http://127.0.0.1:11434/v1 --llm-model qwen3:4b
```

Translated pages and `summary.json` are written to `output/<chapter>_<lang>/`.

### 4. Optional: Desktop Screen Snipping Overlay (Windows)
While `Start-Live-Server.bat` is running, launch **`Start-Overlay.bat`**:
- **`Ctrl+Shift+Q`** — drag a box anywhere on screen to translate
- **`Ctrl+Shift+R`** — re-translate the last region
- **`Ctrl+Shift+X`** — clear overlay

---

## Included Public Models (All Apache-2.0)

| Model ID | Hugging Face Repo | Size | Suggested VRAM |
| :--- | :--- | :--- | :--- |
| `qwen3_1.7b` | `unsloth/Qwen3-1.7B-GGUF` (`Q4_K_M`) | ~1.1 GB | 4 GB+ |
| `qwen3_4b` | `unsloth/Qwen3-4B-Instruct-2507-GGUF` (`Q4_K_M`) | ~2.4 GB | 6–8 GB+ |
| `qwen3.5_4b` | `unsloth/Qwen3.5-4B-GGUF` (`Q4_K_M`) | ~2.6 GB | 6–8 GB+ |
| `qwen2.5_7b` | `bartowski/Qwen2.5-7B-Instruct-GGUF` (`Q4_K_M`) | ~4.5 GB | 8–12 GB+ |
| `qwen3_8b` | `Qwen/Qwen3-8B-GGUF` (`Q4_K_M`) | ~4.8 GB | 10–12 GB+ |
| `qwen3.5_9b` | `unsloth/Qwen3.5-9B-GGUF` (`Q4_K_M`) | ~5.4 GB | 12–16+ GB |

Download additional models anytime:
```powershell
.\.venv\Scripts\python.exe -m app.assets llm --models qwen2.5_7b,qwen3.5_9b
```

---

## Custom Glossary & Fonts

- **Glossary**: Copy `rules/glossary.example.json` to `rules/glossary.json` (git-ignored) to pin character names and terms.
- **Custom Comic Font**: Default fonts are SIL OFL (`PatrickHand-Regular.ttf`, `BeVietnamPro-Medium.ttf`, `Bangers.ttf`). To use your own local comic font, place it at `fonts/custom-dialogue.ttf` or set `EVERYWEEB_DIALOGUE_FONT`.

---

## Development & Tests

Run the offline unit test suite (requires no GPU or downloaded weights):
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## License

Licensed under **GPL-3.0-or-later** — see [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
