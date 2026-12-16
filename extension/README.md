# Everyweeb Browser Extension (Manifest V3)

Local manga translation extension for Chrome, Edge, and Brave. Automatically translates manga pages on web readers via the local Everyweeb server (`http://127.0.0.1:8765`).

## Install (Load Unpacked)

1. Start the local server first (`Start-Live-Server.bat`).
2. Open `chrome://extensions`, `edge://extensions`, or `brave://extensions`.
3. Enable **Developer mode**.
4. Click **Load unpacked** and choose this `extension/` directory.
5. Reload any open manga tab.

## Features

- **Automatic UI language**: English by default; switches automatically to Vietnamese when your browser locale is Vietnamese (`_locales/en` & `_locales/vi`).
- **Per-site toggle**: Auto-translation is strictly opt-in per hostname.
- **Zero cloud uploads**: Communicates strictly with `127.0.0.1` / `localhost`.
- **Smart 5-page prefetch & background chapter pre-translation**: Translates visible pages first, prefetches up to 5 upcoming pages (including lazy-loaded long strips and JS gallery readers), and lets you pre-translate the full chapter in the background (up to 2 concurrent pages, even when the tab is hidden).
- **Auto chapter glossary & instant tab cache**: Remembers character names across pages in a series (`sessionStorage`), reuses per-tab cache entries immediately even as glossary/context grow, and automatically clears a tab's server RAM cache when the tab closes.
- **3-tier cache**: A small in-tab cache, the server RAM cache (purged per tab on close), and a local disk cache (on by default, up to 1 GB under `cache/`) that persists across sessions, so closing a tab does not delete translated pages from disk. Set `LIVE_DISK_CACHE_ENABLED=0` to disable the disk cache, or clear it from the extension or Dashboard.
- **`<canvas>` reader support**: Detects painted/scrambled `<canvas>` manga readers with debounced content signatures, automatically clears stale overlays on page turns, and falls back to visible-tab cropping for CORS-tainted canvases.
- **8 Target Languages**: Translate into English, Vietnamese, Spanish, Brazilian Portuguese, Indonesian, French, German, or Russian.
- **Study Mode (Hover X-Ray)**: Enable Study Mode in the popup (or hold `Shift` anytime) and hover any bubble to inspect/select the raw Japanese or Chinese OCR text (Yomitan-compatible) with 1-click Copy.
- **BYO Local LLM (Ollama / LM Studio)**: Expand **Local LLM** in the popup footer to connect to an existing loopback Ollama (`127.0.0.1:11434`) or LM Studio (`127.0.0.1:1234`) server with 1-click model detection.
- **Instant toggle**: Press `Alt+V` (or use the popup button) to compare original vs. translated pages.
