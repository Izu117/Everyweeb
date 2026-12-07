# Contributing to Everyweeb

Thank you for helping make local manga translation faster, cleaner, and accessible to everyone on GTX and RTX GPUs!

## Ground Rules

1. **100% Local & Private**: Everyweeb must never upload user images or call external cloud APIs. External LLM endpoints (Ollama / LM Studio) must remain strictly loopback-only (`127.0.0.1`, `localhost`, `[::1]`).
2. **100% SFW & Open-License Assets**: Keep prompts, tests, examples, and documentation neutral and SFW. Never commit model weights, proprietary fonts, or copyrighted manga pages.
3. **Extension i18n Parity**: Every new UI string in `extension/` must go through `t(...)` / `data-i18n` with matching keys in both `extension/_locales/en/messages.json` and `extension/_locales/vi/messages.json`.

## Running Checks Locally

```powershell
# Python syntax & offline unit tests (no GPU or downloaded weights required)
python -X utf8 -m compileall -q app tests
python -X utf8 -m unittest discover -s tests -v

# Extension JS syntax checks
node --check extension/background.js
node --check extension/content.js
node --check extension/page_bridge.js
node --check extension/popup.js
```

## Pull Request Checklist

- [ ] Offline unit tests pass (`unittest discover -s tests -v`)
- [ ] All extension scripts pass `node --check`
- [ ] `en` and `vi` locale files have 100% key parity
- [ ] Changes keep GTX (Pascal / 4–6 GB) and RTX profiles working cleanly
