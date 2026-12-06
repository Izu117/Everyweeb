"""Shared local-only runtime paths, JSON helpers, and local profile config."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
MODELS = ROOT / "models"
VISION_DIR = MODELS / "vision"
LLM_DIR = MODELS / "llm"
FONTS_DIR = ROOT / "fonts"
VENDOR_DIR = ROOT / "vendor"
RULES_DIR = ROOT / "rules"
OUTPUT_DIR = ROOT / "output"
LLAMA_DIR = VENDOR_DIR / "llama"
LLAMA_SERVER = LLAMA_DIR / ("llama-server.exe" if os.name == "nt" else "llama-server")
UPSTREAM_MIT = VENDOR_DIR / "manga-image-translator" / "manga_translator"
LOCAL_CONFIG_PATH = ROOT / "config.local.json"


def configure_local_env(root: Path | None = None, *, offline: bool = True) -> None:
    """Route all ML/cache directories inside the project workspace."""
    base = Path(root).resolve() if root else ROOT
    cache = base / "cache"
    paths = {
        "HF_HOME": cache / "hf",
        "TORCH_HOME": cache / "torch",
        "PIP_CACHE_DIR": cache / "pip",
        "XDG_CACHE_HOME": cache / "xdg",
        "TEMP": cache / "tmp",
        "TMP": cache / "tmp",
        "CUDA_CACHE_PATH": cache / "cuda",
        "NUMBA_CACHE_DIR": cache / "numba",
    }
    for key, path in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(
        HF_HUB_DISABLE_TELEMETRY="1",
        PYTHONNOUSERSITE="1",
        DO_NOT_TRACK="1",
    )
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    if offline:
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def compact(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def objects(fields: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields) if required is None else required,
        "additionalProperties": False,
    }


def load_local_config(root: Path | None = None) -> dict[str, Any]:
    path = (Path(root).resolve() if root else ROOT) / "config.local.json"
    if not path.is_file():
        return {}
    try:
        data = read_json(path)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_local_config(data: dict[str, Any], root: Path | None = None) -> Path:
    path = (Path(root).resolve() if root else ROOT) / "config.local.json"
    write_json(path, data)
    return path
