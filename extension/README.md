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
- **Smart prefetch**: Translates visible pages first and prefetches the next 2 pages (including single-page SPA readers).
- **Instant toggle**: Press `Alt+V` (or use the popup button) to compare original vs. translated pages.
