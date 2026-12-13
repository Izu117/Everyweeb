"""Loopback-only resident manga OCR, translation, and redraw server for Everyweeb."""

from __future__ import annotations

import argparse
import asyncio
import atexit
import base64
from collections import Counter, OrderedDict, deque
from contextlib import suppress
import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
from hashlib import sha256
from html import escape
from itertools import chain, count
import io
import ipaddress
import json
import logging
import math
import os
from pathlib import Path
import re
import secrets
import signal
import socket
from struct import error as StructError
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace
import unicodedata
from urllib.parse import urlsplit

from aiohttp import web
from aiohttp.http_exceptions import BadHttpMessage
from aiohttp.multipart import BodyPartReader
import cv2
import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from app import __version__
from app.disk_cache import DiskCache
from app.vision import cg
from app.assets import sha256_file
from app.hardware import resolve_runtime_profile
from app.lettering import typeset_vi as typeset
from app.lettering.typeset_en import (
    FALLBACK_WARNINGS,
    HAN,
    KANA,
    RING_THRESHOLD,
    SFX_MODES,
    build_en_sfx_map,
    build_sfx_map,
    fit_live_fallback,
    is_sfx_candidate,
    letter_english_page,
    lookup_sfx,
    normalize_sfx,
    render_sfx_items,
)
from app.profiles import OFL_FONTS, LLM_CATALOG, MODEL_IDS, PROFILES, HardwareProfile, profile_names
from app.runtime import ROOT, compact, configure_local_env, objects, read_json
from app.vision.bubble_geometry import intersection_area, pixel_box
from app.vision.detector import (
    BUBBLE_WEIGHTS,
    HAYAI_WEIGHTS,
    LAMA_HASH,
    OCR48_DICT_HASH,
    OCR48_HASH,
    BubbleDetector,
    HayaiOcrEngine,
    interjection,
    contrast_crops,
    crop_deskewed_polygon,
    detect_ctd_regions,
    find_cg_text_candidates,
    normalize_read,
    group_regions_by_bubbles,
    load_ctd,
    load_upstream_namespace,
    rect_quad,
    resolve_device,
    verified_torch_checkpoint,
)
from app.vision.fast_redraw import (
    _expanded_box,
    _region_mask,
    _ring_pixels,
    clamped_box,
    find_missed_white_bubble_strips,
    redraw_hybrid,
)

LANGUAGES = ("auto", "ja", "zh-Hans")
TARGET_LANGUAGES = ("en", "vi", "es", "pt-BR", "id", "fr", "de", "ru")
TARGET_LANGUAGE_NAMES = {
    "en": "English",
    "vi": "Vietnamese (Tiếng Việt)",
    "es": "Spanish (Español)",
    "pt-BR": "Brazilian Portuguese (Português)",
    "id": "Indonesian (Bahasa Indonesia)",
    "fr": "French (Français)",
    "de": "German (Deutsch)",
    "ru": "Russian (Русский)",
}
MODES = ("web_redraw", "fast_overlay")

DEFAULT_EN_GLOSSARY = {
    "風紀委員": "Disciplinary Committee",
    "生徒会": "Student Council",
    "先輩": "Senpai",
    "勇者": "Hero",
    "魔王": "Demon Lord",
    "エルフ": "Elf",
    "冒険者": "Adventurer",
    "ダンジョン": "Dungeon",
}

DEFAULT_VI_GLOSSARY = {
    "風紀委員": "Ủy viên kỷ luật",
    "生徒会": "Hội học sinh",
    "先輩": "Tiền bối",
    "勇者": "Dũng sĩ",
    "魔王": "Ma vương",
    "エルフ": "Tiên tộc",
    "冒険者": "Mạo hiểm giả",
    "ダンジョン": "Hầm ngục",
}

# Allow long strips while limiting RGB conversions to 40 megapixels per page.
MAX_IMAGE_PIXELS = 40_000_000
MAX_IMAGE_DIMENSION = 65_535
MAX_BODY = 64 * 1024 * 1024
PIPELINE_REVISION = "everyweeb-v3-p2"
GLOSSARY_LIMIT = 48
SERVICE_KEY = web.AppKey("everyweeb_live_service")
HIRAGANA = re.compile(r"[\u3041-\u309f]")
_BUBBLE_TAG = re.compile(r"<b(\d+)>(.*?)</b\1>", re.DOTALL)
_OUTPUT_TAG = re.compile(r"</?(?:b\d+|names)>", re.IGNORECASE)
_NAMES_TAG = re.compile(r"<names>((?:(?!</?names>).)*)</names>\s*\Z", re.DOTALL | re.IGNORECASE)
_NAME_HONORIFIC = re.compile(r"(?<=.)(?:ちゃん|くん|さん|様|先輩|先生|醬|君|桑)$")
_LATIN_NAME = re.compile(r"[A-Za-zÀ-ỹĀ-žЁёА-я'’ -]+")
_GENERIC_NAMES = frozenset("i you he she hey oh ah hmm ugh yes no wait stop".split())
_TRAILING_CJK_GLOSS = re.compile(
    r"(?:\s*[(\[（【][^()[\]（）【】]*[\u3040-\u30ff\u3400-\u9fff][^()[\]（）【】]*[)\]）】])+\s*$"
)
LOCAL_ORIGIN = re.compile(
    r"(?:chrome-extension|moz-extension|safari-extension)://[A-Za-z0-9.-]+"
    r"|http://(?:127\.0\.0\.1|localhost|\[::1\])(?::[0-9]+)?"
)
CORS = {
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization",
    "Access-Control-Allow-Private-Network": "true",
}
LOG = logging.getLogger(__name__)


def installed_models(assets_root: Path) -> list[str]:
    llm_dir = Path(assets_root) / "models" / "llm"
    return [model_id for model_id, spec in LLM_CATALOG.items() if (llm_dir / spec.filename).is_file()]


def resolve_model(model: str, profile: HardwareProfile, assets_root: Path) -> str:
    if model != "auto":
        return model
    installed = installed_models(assets_root)
    if profile.default_model in installed:
        return profile.default_model
    if installed:
        if profile.vram_budget_mb > 0:
            fitting = [m for m in installed if LLM_CATALOG[m].min_vram_mb <= profile.vram_budget_mb + 512]
            if fitting:
                return fitting[-1]
        return installed[0]
    return profile.default_model


def normalize_loopback_llm_url(raw: str | None) -> str:
    """Validate and normalize an optional local loopback OpenAI-compatible LLM base URL."""
    text = (raw or "").strip()
    if not text:
        return ""
    parsed = urlsplit(text)
    if parsed.scheme != "http" or not parsed.hostname:
        raise ValueError("External LLM URL must be a local loopback http:// address (e.g. http://127.0.0.1:11434/v1)")
    host = parsed.hostname.lower()
    if host != "localhost":
        try:
            if not ipaddress.ip_address(host).is_loopback:
                raise ValueError("External LLM URL must point to loopback (127.0.0.1, localhost, or [::1])")
        except ValueError as error:
            raise ValueError("External LLM URL must point to loopback (127.0.0.1, localhost, or [::1])") from error
    path = parsed.path.rstrip("/")
    for suffix in ("/v1/chat/completions", "/chat/completions", "/v1"):
        if path.lower().endswith(suffix):
            path = path[: -len(suffix)].rstrip("/")
            break
    netloc = f"[{host}]" if ":" in host else host
    if parsed.port:
        netloc = f"{netloc}:{parsed.port}"
    return f"http://{netloc}{path}"


def _translation_system_prompt(language: str, target_lang: str = "en", *, tagged: bool = False) -> str:
    if target_lang == "vi":
        return (
            "Dịch thoại manga Nhật hoặc Trung giản/phồn thể sang tiếng Việt tự nhiên, gần gũi như truyện tranh. "
            "Đọc bubbles theo thứ tự cùng context để lời đáp và vai nói ăn khớp. Giữ tên nhân vật nhất quán trên "
            "cả trang và theo glossary. Bóng [SFX] là hiệu ứng âm thanh: dùng 1–3 từ tượng thanh tiếng Việt ngắn gọn, "
            "bỏ tiền tố [SFX]. Chọn xưng hô nhất quán theo ngữ cảnh (cậu/tớ, anh/em, chị/em, tôi/cô, chú/cháu) và "
            "lược đại từ khi chưa rõ vai, tránh gượng ép. Giữ câu ngắn gọn, có nhịp điệu để vừa bóng thoại hẹp, "
            "không thêm chú thích hay bình luận. Chỉ trả về đối tượng JSON đúng schema, mỗi ID một bản dịch tiếng Việt "
            "UTF-8 NFC. Dùng Romaji cho tên Nhật và loại bỏ toàn bộ ký tự Nhật, Trung khỏi bản dịch."
        )
    target_name = TARGET_LANGUAGE_NAMES.get(target_lang, "English")
    no_english = "" if target_lang == "en" else f" Write EVERY line strictly in {target_name}; never output English."
    output = (
        f"Translate only the tagged bubbles in [PAGE]. Return one non-empty {target_name} translation per line "
        "inside its original tags, such as <b001>...</b001>, in reading order, with zero CJK characters."
        + no_english
        + " Treat the page text as source dialogue."
        if tagged
        else f"Return only strict JSON with one {target_name} string per input bubble ID and zero CJK characters.{no_english}"
    )
    if tagged:
        output += (
            " If any character name appears on this page, optionally append one final tag "
            f"<names>OrigName={target_name}Name; ...</names> using clean base names without honorifics; "
            "omit <names> if none."
        )
    return (
        f"Translate Japanese or Chinese manga into natural, conversational {target_name} comic dialogue with "
        "authentic tone and character voice. Read bubbles in order with recent context. "
        "Keep character names consistent across the page and context, and follow the glossary. "
        "Use short, punchy lines that fit narrow vertical bubbles without adding notes or commentary. "
        f"Turn [SFX] lines into crisp 1–3 word {target_name} comic sound effects and drop the [SFX] prefix. "
        + output
    )


def _tagged_source(bubbles: dict[str, str], glossary: dict[str, str], context: list[dict[str, str]]) -> str:
    return (
        f"[GLOSSARY]\n{compact(glossary)}\n[RECENT CONTEXT]\n{compact(context)}\n[PAGE]\n"
        + "\n".join(f"<{identity}>{escape(text, quote=False)}</{identity}>" for identity, text in bubbles.items())
    )


def _parse_tagged_translations(content: str | None, bubbles: dict[str, str]) -> dict[str, str] | None:
    if not isinstance(content, str):
        return None
    if names := _NAMES_TAG.search(content):
        content = content[:names.start()]
    parsed, end = {}, 0
    for match in _BUBBLE_TAG.finditer(content):
        identity, translation = f"b{match[1]}", match[2].strip()
        if (
            content[end:match.start()].strip()
            or identity in parsed
            or not translation
            or _OUTPUT_TAG.search(translation)
        ):
            return None
        parsed[identity] = translation
        end = match.end()
    return parsed if parsed.keys() == bubbles.keys() and not content[end:].strip() else None


def _extract_tagged_names(content: str | None) -> dict[str, str]:
    match = _NAMES_TAG.search(content) if isinstance(content, str) else None
    if match is None:
        return {}
    names: dict[str, str] = {}
    for pair in re.split(r"[;\n]", match[1]):
        original, _, english = pair.partition("=")
        original = _NAME_HONORIFIC.sub("", original.strip()).strip()
        english = english.strip()
        if (
            1 <= len(original) <= 12
            and (HAN.search(original) or KANA.search(original))
            and 2 <= len(english) <= 32
            and not (HAN.search(english) or KANA.search(english))
            and _LATIN_NAME.fullmatch(english)
            and english.casefold() not in _GENERIC_NAMES
        ):
            names.setdefault(original, english)
    return names


def _translation_few_shot(language: str, target_lang: str = "en", *, tagged: bool = False) -> list[dict[str, str]]:
    if language == "zh-Hans":
        source = {
            "b001": "只是開個玩笑，他不是在笑嗎！",
            "b002": "那又怎樣？這件事跟你有什麼關係？",
            "b003": "當、當然有關係啊！！",
        }
        target_vi = {
            "b001": "Chỉ đùa chút thôi mà, cậu ấy cũng đang cười kìa!",
            "b002": "Thì sao nào? Có liên quan gì tới cậu đâu?",
            "b003": "Đ-Đương nhiên là có chứ!!",
        }
        target_en = {
            "b001": "It was just a joke—he's laughing too!",
            "b002": "So what? What's it to you?",
            "b003": "O-Of course it matters!!",
        }
    else:
        source = {
            "b001": "ちょっと冗談を言っただけだよ。",
            "b002": "なんだよ、君には関係ないだろ？",
            "b003": "か、関係あるに決まってるだろ！！",
        }
        target_vi = {
            "b001": "Chỉ nói đùa chút thôi mà.",
            "b002": "Thì sao nào? Liên quan gì tới cậu?",
            "b003": "L-Liên quan quá đi chứ!!",
        }
        target_en = {
            "b001": "I was only joking around.",
            "b002": "So what? None of your business.",
            "b003": "O-Of course it's my business!!",
        }
    target_map = {
        "en": target_en,
        "vi": target_vi,
        "es": {
            "b001": "Solo estaba bromeando.",
            "b002": "¿Y qué? No es asunto tuyo.",
            "b003": "¡C-Claro que es asunto mío!!",
        },
        "pt-BR": {
            "b001": "Eu só estava brincando.",
            "b002": "E daí? Não é da sua conta.",
            "b003": "É c-claro que é da minha conta!!",
        },
        "id": {
            "b001": "Aku cuma bercanda kok.",
            "b002": "Memangnya kenapa? Bukan urusanmu.",
            "b003": "J-Jelas urusanku dong!!",
        },
        "fr": {
            "b001": "Je plaisantais, c'est tout.",
            "b002": "Et alors ? Ça ne te regarde pas.",
            "b003": "B-Bien sûr que ça me regarde !!",
        },
        "de": {
            "b001": "War doch nur ein Spaß.",
            "b002": "Na und? Geht dich nichts an.",
            "b003": "N-Natürlich geht mich das an!!",
        },
        "ru": {
            "b001": "Я просто пошутил.",
            "b002": "И что? Не твоё дело.",
            "b003": "К-Конечно моё!!",
        },
    }
    target = dict(target_map.get(target_lang, target_en))
    if tagged:
        names = ""
        if target_lang != "vi":
            b004_map = {
                "en": ("Hey, Rina, let's go.", "Rina"),
                "es": ("Oye, Rina, vámonos.", "Rina"),
                "pt-BR": ("Ei, Rina, vamos lá.", "Rina"),
                "id": ("Hei, Rina, ayo pergi.", "Rina"),
                "fr": ("Hé, Rina, on y va.", "Rina"),
                "de": ("Hey, Rina, los geht's.", "Rina"),
                "ru": ("Эй, Рина, пойдём.", "Рина"),
            }
            line4, name4 = b004_map.get(target_lang, b004_map["en"])
            if language == "zh-Hans":
                source["b004"] = "吶，莉奈，走吧。"
                names = f"\n<names>莉奈={name4}</names>"
            else:
                source["b004"] = "なあ、リナ、行こうぜ。"
                names = f"\n<names>リナ={name4}</names>"
            target["b004"] = line4
        return [
            {"role": "user", "content": _tagged_source(source, {}, [])},
            {
                "role": "assistant",
                "content": "\n".join(f"<{identity}>{text}</{identity}>" for identity, text in target.items()) + names,
            },
        ]
    return [
        {"role": "user", "content": compact({"glossary": {}, "context": [], "bubbles": source})},
        {"role": "assistant", "content": compact(target)},
    ]


class _JobBasicLimitInformation(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _JobExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JobBasicLimitInformation),
        ("IoInfo", ctypes.c_ulonglong * 6),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _WindowsLlamaJob:
    def __init__(self, process_handle):
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        create = kernel32.CreateJobObjectW
        create.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        create.restype = wintypes.HANDLE
        set_information = kernel32.SetInformationJobObject
        set_information.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
        set_information.restype = wintypes.BOOL
        assign = kernel32.AssignProcessToJobObject
        assign.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        assign.restype = wintypes.BOOL
        self.close_handle = kernel32.CloseHandle
        self.close_handle.argtypes = (wintypes.HANDLE,)
        self.close_handle.restype = wintypes.BOOL

        self.handle = create(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = _JobExtendedLimitInformation()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        try:
            if not set_information(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
                raise ctypes.WinError(ctypes.get_last_error())
            if not assign(self.handle, process_handle):
                raise ctypes.WinError(ctypes.get_last_error())
        except OSError:
            self.close()
            raise

    def close(self):
        if self.handle:
            if not self.close_handle(self.handle):
                LOG.warning("Could not close llama-server Windows Job Object: %s", ctypes.WinError(ctypes.get_last_error()))
            self.handle = None


class ResidentLlamaManager:
    def __init__(
        self,
        assets_root: Path,
        profile: HardwareProfile,
        *,
        external_base_url: str | None = None,
        external_model: str | None = None,
        external_api_key: str | None = None,
    ):
        self.assets_root = Path(assets_root)
        self.profile = profile
        self.configured_external_url = normalize_loopback_llm_url(external_base_url)
        self.external_base_url = self.configured_external_url
        self.external_model = (external_model or "").strip()
        self.external_api_key = (external_api_key or "").strip()
        self.process = self.client = self.model = None
        self.external_clients: dict[str, httpx.AsyncClient] = {}
        self.job = None
        self.retry_count = 0
        self.last_extracted_names: dict[str, str] = {}
        atexit.register(self.stop)

    def stop(self):
        child = self.process
        try:
            if child is not None and child.poll() is None:
                with suppress(ProcessLookupError):
                    child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        child.kill()
                    child.wait()
        finally:
            if self.job is not None:
                self.job.close()
                self.job = None
            self.process = self.model = None

    async def close(self):
        self.stop()
        if self.client is not None:
            await self.client.aclose()
            self.client = None
        for client in self.external_clients.values():
            await client.aclose()
        self.external_clients.clear()
        atexit.unregister(self.stop)

    def _external_client(self, base_url: str) -> httpx.AsyncClient:
        normalized = normalize_loopback_llm_url(base_url)
        if not normalized:
            raise ValueError("Missing loopback external LLM URL")
        client = self.external_clients.get(normalized)
        if client is None:
            headers = {}
            if self.external_api_key and normalized == self.configured_external_url:
                headers["Authorization"] = f"Bearer {self.external_api_key}"
            client = httpx.AsyncClient(
                base_url=normalized,
                trust_env=False,
                headers=headers,
                timeout=120,
            )
            self.external_clients[normalized] = client
        return client

    async def list_external_models(self, base_url: str) -> list[str]:
        client = self._external_client(base_url)
        reply = await client.get("/v1/models", timeout=5)
        reply.raise_for_status()
        data = reply.json()
        entries = data.get("data", []) if isinstance(data, dict) else []
        return [str(item["id"]) for item in entries if isinstance(item, dict) and item.get("id")]

    def build_command(self, executable: Path, model_id: str, model_path: Path, port: int, api_key: str) -> list[str]:
        spec = LLM_CATALOG[model_id]
        gpu_layers = self.profile.gpu_layers_for(model_id)
        command = [
            str(executable),
            "--model",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--n-gpu-layers",
            str(gpu_layers),
            "--ctx-size",
            str(self.profile.llama_ctx_size),
            "--batch-size",
            str(self.profile.llama_batch_size),
            "--ubatch-size",
            str(self.profile.llama_ubatch_size),
            "--parallel",
            "1",
            "--flash-attn",
            "on" if self.profile.flash_attn else "off",
            "--cache-reuse",
            "256",
            "--no-webui",
            "--api-key",
            api_key,
        ]
        if self.profile.flash_attn and self.profile.kv_cache_type:
            command.extend(
                ("--cache-type-k", self.profile.kv_cache_type, "--cache-type-v", self.profile.kv_cache_type)
            )
        if spec.disable_thinking:
            command.extend(("--reasoning", "off", "--reasoning-budget", "0"))
        return command

    async def ensure(self, model: str):
        if self.model == model and self.process is not None and self.process.poll() is None:
            return
        if model not in LLM_CATALOG:
            raise ValueError(f"Unknown model ID: {model}")
        binary = "llama-server.exe" if sys.platform == "win32" else "llama-server"
        executable = self.assets_root / "vendor" / "llama" / binary
        spec = LLM_CATALOG[model]
        model_path = self.assets_root / "models" / "llm" / spec.filename
        if not executable.is_file():
            raise FileNotFoundError(f"Missing llama-server binary: {executable}. Run setup.ps1.")
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Missing GGUF model {spec.filename}. Download it with: "
                f"python -m app.assets llm --models {model}"
            )
        self.stop()
        if self.client is not None:
            await self.client.aclose()
            self.client = None
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        key = secrets.token_hex(32)
        command = self.build_command(executable, model, model_path, port, key)
        try:
            self.process = subprocess.Popen(
                command,
                cwd=executable.parent,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                env={name: value for name, value in os.environ.items() if not name.upper().startswith("LLAMA_ARG_")},
            )
            if sys.platform == "win32":
                try:
                    self.job = _WindowsLlamaJob(self.process._handle)
                except OSError as error:
                    LOG.warning("Could not assign llama-server to a Windows Job Object: %s", error)
            self.client = httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{port}",
                trust_env=False,
                headers={"Authorization": f"Bearer {key}"},
                timeout=120,
            )
            deadline = asyncio.get_running_loop().time() + 120
            while asyncio.get_running_loop().time() < deadline:
                code = self.process.poll()
                if code is not None:
                    raise RuntimeError(f"llama-server exited while loading {model} (exit {code})")
                try:
                    health = await self.client.get("/health", timeout=2)
                    if health.is_success and health.json().get("status") == "ok":
                        self.model = model
                        return
                except (httpx.RequestError, ValueError):
                    pass
                await asyncio.sleep(0.25)
            raise RuntimeError(f"llama-server startup timed out for {model}")
        finally:
            if self.model is None:
                self.stop()
                if self.client is not None:
                    await self.client.aclose()
                    self.client = None

    async def translate(
        self,
        model: str,
        language: str,
        bubbles: dict[str, str],
        glossary: dict[str, str],
        context: list[dict[str, str]],
        target_lang: str = "en",
        *,
        external_url: str | None = None,
        external_model: str | None = None,
    ) -> dict[str, str]:
        self.retry_count = 0
        self.last_extracted_names = {}
        active_ext_url = normalize_loopback_llm_url(external_url) or self.external_base_url
        active_ext_model = (external_model or "").strip() or self.external_model
        use_external = bool(active_ext_url)
        if use_external:
            if not active_ext_model:
                models = await self.list_external_models(active_ext_url)
                if not models:
                    raise RuntimeError(f"No models reported by local LLM endpoint {active_ext_url}")
                active_ext_model = models[0]
            client = self._external_client(active_ext_url)
            options: dict = {"model": active_ext_model, "temperature": 0.1, "max_tokens": 1536}
        else:
            await self.ensure(model)
            client = self.client
            spec = LLM_CATALOG[model]
            options = {"temperature": 0.1, "repeat_penalty": 1.08, "cache_prompt": True, "max_tokens": 1536}
            if spec.disable_thinking:
                options["chat_template_kwargs"] = {"enable_thinking": False}

        tagged = None
        requested = bubbles
        if target_lang != "vi":
            page = _tagged_source(bubbles, glossary, context)
            payload = {
                **options,
                "messages": [
                    {"role": "system", "content": _translation_system_prompt(language, target_lang, tagged=True)},
                    *_translation_few_shot(language, target_lang, tagged=True),
                    {"role": "user", "content": page},
                ],
            }
            content = await self._request_completion(payload, client=client, external=use_external)
            if (translations := _parse_tagged_translations(content, bubbles)) is not None:
                self.last_extracted_names = _extract_tagged_names(content)
                leaked = [key for key, text in translations.items() if HAN.search(text) or KANA.search(text)]
                if not leaked:
                    return translations
                if len(leaked) * 2 < len(bubbles):
                    tagged = translations
                    requested = {key: bubbles[key] for key in leaked}

        if target_lang != "vi":
            self.retry_count += 1
        target_name = TARGET_LANGUAGE_NAMES.get(target_lang, "English")
        if tagged is not None:
            system = (
                f"Translate ONLY these manga lines into pure natural {target_name} (zero Chinese/Japanese/Kanji "
                "characters). Return valid JSON matching the exact IDs."
            )
            examples = []
        else:
            system = _translation_system_prompt(language, target_lang)
            examples = _translation_few_shot(language, target_lang)
        payload = {
            "messages": [
                {"role": "system", "content": system},
                *examples,
                {"role": "user", "content": compact({"glossary": glossary, "context": context, "bubbles": requested})},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "translations",
                    "strict": True,
                    "schema": objects({identity: {"type": "string"} for identity in requested}),
                },
            },
            **options,
        }
        if tagged is None:
            try:
                translations = await self._request_translations(payload, requested, client=client, external=use_external)
            except (RuntimeError, ValueError):
                if len(requested) <= 4:
                    raise
                self.retry_count += 1
                translations = await self._translate_chunks(
                    system,
                    examples,
                    glossary,
                    requested,
                    options,
                    target_lang=target_lang,
                    client=client,
                    external=use_external,
                )
        else:
            translations = tagged
            with suppress(RuntimeError, ValueError, httpx.HTTPError):
                translations.update(
                    await self._request_translations(payload, requested, client=client, external=use_external)
                )
        if target_lang != "vi":
            for key, text in translations.items():
                translations[key] = _TRAILING_CJK_GLOSS.sub("", text).strip() or text
            leaked = [key for key, text in translations.items() if HAN.search(text) or KANA.search(text)]
            if leaked and len(leaked) * 2 >= len(translations):
                raise RuntimeError(f"LLM returned CJK characters in {target_name} translations")
            for key in leaked:
                translations[key] = ""
        return translations

    async def _request_completion(
        self,
        payload: dict,
        *,
        client: httpx.AsyncClient | None = None,
        external: bool = False,
    ) -> str | None:
        active_client = client or self.client
        try:
            reply = await active_client.post("/v1/chat/completions", json=payload)
            if external and reply.status_code == 400 and "response_format" in payload:
                # Some older local OpenAI-compatible servers reject strict json_schema; retry with json_object.
                self.retry_count += 1
                fallback_payload = {**payload, "response_format": {"type": "json_object"}}
                reply = await active_client.post("/v1/chat/completions", json=fallback_payload)
            reply.raise_for_status()
        except httpx.RequestError:
            if not external:
                self.stop()
            raise
        except httpx.HTTPStatusError as error:
            if not external and error.response.status_code >= 500:
                self.stop()
            raise
        try:
            choice = reply.json()["choices"][0]
            if choice.get("finish_reason") == "length" or choice["message"].get("refusal"):
                return None
            return choice["message"].get("content")
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return None

    async def _translate_chunks(
        self,
        system: str,
        examples: list[dict[str, str]],
        glossary: dict[str, str],
        requested: dict[str, str],
        options: dict,
        *,
        target_lang: str = "en",
        chunk_size: int = 5,
        client: httpx.AsyncClient | None = None,
        external: bool = False,
    ) -> dict[str, str]:
        items = list(requested.items())
        merged: dict[str, str] = {}
        chunk_options = {**options, "max_tokens": min(1024, int(options.get("max_tokens", 1536)))}
        for start in range(0, len(items), chunk_size):
            batch = dict(items[start : start + chunk_size])
            payload = {
                "messages": [
                    {"role": "system", "content": system},
                    *examples,
                    {"role": "user", "content": compact({"glossary": glossary, "context": [], "bubbles": batch})},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "translations",
                        "strict": True,
                        "schema": objects({identity: {"type": "string"} for identity in batch}),
                    },
                },
                **chunk_options,
            }
            try:
                merged.update(await self._request_translations(payload, batch, client=client, external=external))
            except (RuntimeError, ValueError, httpx.HTTPError):
                for identity in batch:
                    merged.setdefault(identity, "")
        if not any(value.strip() for value in merged.values()):
            raise RuntimeError("llama-server did not complete the page translation")
        return merged

    async def _request_translations(
        self,
        payload: dict,
        bubbles: dict[str, str],
        *,
        client: httpx.AsyncClient | None = None,
        external: bool = False,
    ) -> dict[str, str]:
        content = await self._request_completion(payload, client=client, external=external)
        if not isinstance(content, str):
            raise RuntimeError("llama-server did not complete the page translation")
        text = content.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
        translations = json.loads(text)
        if (
            not isinstance(translations, dict)
            or translations.keys() != bubbles.keys()
            or not all(isinstance(value, str) and value.strip() for value in translations.values())
        ):
            raise RuntimeError("llama-server returned invalid bubble translations")
        return translations


class LiveVision:
    def __init__(self, assets_root: Path, profile: HardwareProfile):
        self.assets_root = Path(assets_root)
        self.profile = profile
        self.weights = self.assets_root / "models" / "vision"
        self.upstream = self.assets_root / "vendor" / "manga-image-translator" / "manga_translator"
        self.ctd = self.lama = self.mocr = self.ocr48px = self.bubble_detector = self.hayai = None

    def _clear_cuda_cache(self):
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def has_bubble_detector(self) -> bool:
        return (self.weights / BUBBLE_WEIGHTS / "model.safetensors").is_file()

    def load_bubble_detector(self):
        if self.bubble_detector is None:
            self.bubble_detector = BubbleDetector(
                self.weights / BUBBLE_WEIGHTS,
                device=self.profile.vision_device,
                dtype=self.profile.vision_dtype,
            )

    def detect_bubbles(self, image):
        self.load_bubble_detector()
        return self.bubble_detector.detect(image)

    def has_hayai(self) -> bool:
        return (self.weights / HAYAI_WEIGHTS / "model.safetensors").is_file()

    def load_hayai(self):
        if self.hayai is None:
            if self.profile.preload_mode == "minimal" and self.ocr48px is not None:
                self.ocr48px = None
                self._clear_cuda_cache()
            self.hayai = HayaiOcrEngine(
                self.weights / HAYAI_WEIGHTS,
                device=self.profile.vision_device,
                dtype=self.profile.vision_dtype,
            )

    def read_hayai_batch(self, image, located):
        if not located:
            return {}
        self.load_hayai()
        batch_size = 8 if self.profile.preload_mode == "minimal" else (16 if self.profile.preload_mode == "lazy_ocr" else 32)
        # Each crop may be an axis-aligned box or a four-point polygon.
        crops = [geometry for _, geometry in located]
        reads = self.hayai.read_batch(image, crops, batch_size=batch_size)
        return {index: text for (index, _), text in zip(located, reads)}

    async def load_detector(self):
        if self.ctd is None:
            self.ctd = await load_ctd(self.upstream, self.weights, device=self.profile.vision_device)

    async def detect(self, rgb):
        await self.load_detector()
        return await detect_ctd_regions(self.ctd, rgb, detect_size=self.profile.ctd_detect_size)

    async def load_lama(self):
        if self.lama is None:
            import torch

            await self.load_detector()
            from manga_translator.inpainting.inpainting_lama_mpe import LamaLargeInpainter

            class LocalLama(LamaLargeInpainter):
                _MODEL_DIR, _MODEL_SUB_DIR = str(self.weights), ""

            lama = LocalLama()
            if not lama.is_downloaded():
                raise FileNotFoundError(f"Missing LaMa weights in {self.weights}. Run setup.ps1.")
            actual_device = resolve_device(torch, self.profile.vision_device)
            with verified_torch_checkpoint(self.weights / "lama_large_512px.ckpt", LAMA_HASH):
                await lama.load(actual_device)
            self.lama = lama

    @staticmethod
    def inpainter_config(**settings):
        from manga_translator.config import InpainterConfig

        return InpainterConfig(**settings)

    async def inpaint(self, *args):
        await self.load_lama()
        inference = asyncio.create_task(asyncio.to_thread(lambda: asyncio.run(self.lama.inpaint(*args))))
        try:
            return await asyncio.shield(inference)
        except asyncio.CancelledError:
            await asyncio.gather(inference, return_exceptions=True)
            raise

    def has_mocr(self) -> bool:
        return (self.weights / "manga_ocr" / "pytorch_model.bin").is_file()

    def load_mocr(self):
        if self.mocr is None:
            from manga_ocr import MangaOcr

            model = self.weights / "manga_ocr"
            if not model.is_dir():
                raise FileNotFoundError(f"Missing MangaOCR weights in {model}")
            force_cpu = self.profile.vision_device == "cpu"
            self.mocr = MangaOcr(pretrained_model_name_or_path=str(model), force_cpu=force_cpu)

    def read_ja(self, image, box):
        self.load_mocr()
        return self.mocr(image.crop(_expanded_box(box, *image.size, 3))).strip()

    def has_ocr48px(self) -> bool:
        return (self.weights / "ocr_ar_48px.ckpt").is_file() and (self.weights / "alphabet-all-v7.txt").is_file()

    async def load_ocr48px(self, device: str | None = None):
        if self.ocr48px is not None:
            return
        if not self.has_ocr48px():
            raise FileNotFoundError(f"Missing ocr_ar_48px weights in {self.weights}. Run setup.ps1.")
        import torch

        if self.profile.preload_mode == "minimal" and self.hayai is not None:
            self.hayai = None
            self._clear_cuda_cache()

        load_upstream_namespace(
            self.upstream,
            ("manga_translator", "manga_translator.detection", "manga_translator.inpainting", "manga_translator.ocr"),
        )
        for filename, expected in (("ocr_ar_48px.ckpt", OCR48_HASH), ("alphabet-all-v7.txt", OCR48_DICT_HASH)):
            if sha256_file(self.weights / filename) != expected:
                raise RuntimeError(f"OCR48 checksum mismatch: {filename}")

        from manga_translator.ocr.model_48px import Model48pxOCR

        class LocalOcr48px(Model48pxOCR):
            _MODEL_DIR, _MODEL_SUB_DIR = str(self.weights), ""

            def __init__(self):
                super(Model48pxOCR, self).__init__()

        ocr = LocalOcr48px()
        actual_device = resolve_device(torch, device or self.profile.vision_device)
        with verified_torch_checkpoint(self.weights / "ocr_ar_48px.ckpt", OCR48_HASH):
            await ocr.load(actual_device)
        self.ocr48px = ocr

    async def read_48px_batch(self, rgb, regions, located) -> dict[int, str]:
        await self.load_ocr48px()
        from manga_translator.config import OcrConfig
        from manga_translator.utils import Quadrilateral

        image_height, image_width = rgb.shape[:2]
        bubble_quads, all_quads = {}, []
        for index, _ in located:
            lines = getattr(regions[index], "lines", ())
            quads = []
            for line in lines:
                points = np.asarray(line)
                if points.size != 8:
                    continue
                quad = Quadrilateral(np.round(points).astype(np.int32).reshape(4, 2), "", 1.0)
                x0, y0, x1, y1 = quad.xyxy
                if max(x0, 0) >= min(x1, image_width) or max(y0, 0) >= min(y1, image_height):
                    continue
                if not cv2.isContourConvex(quad.pts) or quad.font_size <= 0:
                    continue
                quads.append(quad)
            bubble_quads[index] = quads
            all_quads.extend(quads)
        if all_quads:
            await self.ocr48px.recognize(rgb, all_quads, OcrConfig(prob=0.25))
        return {index: "".join(quad.text for quad in bubble_quads.get(index, ())).strip() for index, _ in located}

    def close(self):
        self.ctd = self.lama = self.mocr = self.ocr48px = self.bubble_detector = self.hayai = None
        self._clear_cuda_cache()


def _detect_auto_language(reads, probes):
    ja_score = zh_score = 0
    for index, _ in probes:
        text = reads.get(index, "")
        hiragana = HIRAGANA.search(text)
        length = len(normalize_sfx(text))
        if hiragana and length >= 5:
            return "ja"
        if hiragana or (KANA.search(text) and not is_sfx_candidate(text, {})):
            ja_score += 2 if length >= 5 else 1
        elif HAN.search(text) and not KANA.search(text):
            zh_score += 2 if len(HAN.findall(text)) >= 3 else 1
    if zh_score > ja_score:
        return "zh-Hans"
    if ja_score:
        return "ja"
    return None


async def _read_missed_white_bubble_strips(vision, image, rgb, regions, raw_mask, reads, language):
    use_48px = language == "zh-Hans" and getattr(vision, "has_ocr48px", lambda: False)()
    if not use_48px and not getattr(vision, "has_hayai", lambda: False)():
        return 0
    retries = 0

    def without_punctuation(text: str) -> str:
        return "".join(char for char in text if not char.isspace() and not unicodedata.category(char).startswith("P"))

    for index, source in reads.items():
        region = regions[index]
        if not source.strip() or getattr(region, "bubble_box", None) is None:
            continue
        strips = await asyncio.to_thread(find_missed_white_bubble_strips, rgb, region, raw_mask)
        right, left = [], []
        seen = without_punctuation(source)
        for side, box in strips:
            retries += 1
            if use_48px:
                strip_region = SimpleNamespace(xyxy=box, lines=[rect_quad(box)])
                strip_reads = await vision.read_48px_batch(rgb, [strip_region], [(0, box)])
            else:
                crop = image.crop(box)
                strip_reads = await asyncio.to_thread(vision.read_hayai_batch, crop, [(0, (0, 0, *crop.size))])
            text = " ".join(strip_reads.get(0, "").split())
            core = without_punctuation(text)
            if (HAN.search(text) or KANA.search(text)) and core not in seen:
                (right if side == "right" else left).append(text)
                seen += f" {core}"
        if right or left:
            reads[index] = " ".join([*right, source, *left])
    return retries


def _sfx_display_style(
    rgb,
    raw_mask,
    region,
    box,
    normalized_sfx: str,
    requested_mode: str,
    width: int,
    height: int,
    known_sfx: bool = False,
) -> str:
    if requested_mode != "replace":
        return requested_mode
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    area_ratio = w * h / max(1, width * height)
    span_ratio = max(w, h) / max(1, width, height)
    if area_ratio > 0.04 or span_ratio > 0.22:
        return "note"
    if getattr(region, "bubble_box", None) is None:
        core = re.findall(r"[\u3041-\u309f\u30a1-\u30ff\u3400-\u9fff]", normalized_sfx)
        if len(core) <= 1:
            return "keep"
        if len(core) == 2 and not known_sfx:
            if w > 1.2 * h:
                strips = [(max(0, x0 - 24), y0, x0, y1), (x1, y0, min(width, x1 + 24), y1)]
            else:
                strips = [(x0, max(0, y0 - 24), x1, y0), (x0, y1, x1, min(height, y1 + 24))]
            pixels = []
            for left, top, right, bottom in strips:
                flank = rgb[top:bottom, left:right]
                if raw_mask is not None:
                    flank = flank[raw_mask[top:bottom, left:right] == 0]
                pixels.append(flank.reshape(-1, 3))
            flanks = np.concatenate(pixels)
            if flanks.size and (flanks.max(axis=1) < 95).mean() >= 0.18 and flanks.std() > 28:
                return "keep"
    return "replace"


def _page_colorfulness(rgb) -> float:
    return float(np.mean(rgb.max(axis=2) - rgb.min(axis=2)))


def _is_colorful_cover_title(
    rgb,
    raw_mask,
    region,
    box,
    ring_std,
    *,
    page_colorfulness=None,
    source_text: str = "",
) -> bool:
    if getattr(region, "bubble_box", None) is not None or ring_std < RING_THRESHOLD:
        return False
    if page_colorfulness is None:
        page_colorfulness = _page_colorfulness(rgb)
    if page_colorfulness < 22.0:
        return False
    if any(cue in source_text for cue in "「」『』“”？?…（）()"):
        return False

    height, width = rgb.shape[:2]
    lines = getattr(region, "lines", None)
    hiragana_count = len(re.findall(r"[\u3041-\u309f]", source_text))
    cjk_count = len(re.findall(r"[\u3041-\u309f\u30a1-\u30ff\u3400-\u9fff]", source_text))
    if hiragana_count >= 4 and hiragana_count / max(1, cjk_count) >= 0.72:
        return False
    if lines is not None and len(lines) and cjk_count >= 12:
        thicknesses = [np.ptp(np.asarray(line).reshape(-1, 2), axis=0).min() for line in lines]
        if np.median(thicknesses) < 0.045 * min(width, height):
            return False

    x0, y0, x1, y1 = box
    if raw_mask is not None:
        pixels = rgb[y0:y1, x0:x1][raw_mask[y0:y1, x0:x1] > 0]
        if pixels.size >= 16 and np.median(pixels.max(axis=1) - pixels.min(axis=1)) >= 40.0:
            return True
    return (x1 - x0) * (y1 - y0) >= 0.035 * width * height and ring_std >= 28.0


def _lettering_bubble(bubble, region, size, language):
    points = [np.asarray(line, dtype=np.float32).reshape(-1, 2) for line in region.lines]
    polygon = None
    if points:
        hull = cv2.convexHull(np.concatenate(points)).reshape(-1, 2)
        polygon = (hull.clip((0, 0), size) / size).tolist()
    return {
        "id": bubble["id"],
        "text": bubble["text"],
        "kind": "dialogue",
        **{key: bubble[key] for key in (
            "region_class", "font_family", "fg_color", "bg_color", "outline_color", "stroke_color",
            "stroke_layers", "fill_type", "fill_colors", "shadow_offset", "shadow_color",
            "glow_radius", "glow_color", "rotation_deg", "slant_deg")
           if key in bubble},
        "box": [value / size[index % 2] for index, value in enumerate(bubble["box"])],
        "ctd_polygon": polygon,
        "ocr": "ocr48px_zh" if language == "zh-Hans" else "hayai_ja",
        "bubble_box": getattr(region, "bubble_box", None),
    }


def _elapsed_ms(started: float) -> float:
    return (perf_counter() - started) * 1000


async def _timed(operation, *args, **kwargs):
    started = perf_counter()
    return await operation(*args, **kwargs), _elapsed_ms(started)


def load_user_glossary(path: Path | None) -> dict[str, str]:
    if path is None or not path.is_file():
        return {}
    raw = read_json(path)
    if not isinstance(raw, dict):
        return {}
    if any(isinstance(val, dict) for val in raw.values()):
        merged = {}
        for section in ("characters", "terms", "sfx"):
            part = raw.get(section, {})
            if isinstance(part, dict):
                for key, val in part.items():
                    if isinstance(val, str):
                        merged[key] = val
                    elif isinstance(val, dict) and isinstance(val.get("name"), str):
                        merged[key] = val["name"]
        return merged
    return {str(k): str(v) for k, v in raw.items() if isinstance(v, str)}


class LiveEngine:
    def __init__(
        self,
        assets_root: Path,
        profile: HardwareProfile | None = None,
        *,
        glossary_path: Path | None = None,
        external_llm_url: str | None = None,
        external_llm_model: str | None = None,
        external_llm_api_key: str | None = None,
    ):
        self.assets_root = Path(assets_root).resolve()
        self.profile = profile or resolve_runtime_profile(self.assets_root)
        self.vision = LiveVision(self.assets_root, self.profile)
        self.llama = ResidentLlamaManager(
            self.assets_root,
            self.profile,
            external_base_url=external_llm_url or os.environ.get("EVERYWEEB_LLM_URL"),
            external_model=external_llm_model or os.environ.get("EVERYWEEB_LLM_MODEL"),
            external_api_key=external_llm_api_key or os.environ.get("EVERYWEEB_LLM_API_KEY"),
        )
        self.glossary_path = glossary_path
        self.language = None
        self.sfx_map: dict[str, str] = {}
        self.en_sfx_map: dict[str, str] = {}
        self.sfx_candidates: dict[str, str] = {}
        self.custom_glossary: dict[str, str] = {}
        self.vi_glossary: dict[str, str] = dict(DEFAULT_VI_GLOSSARY)
        self.en_glossary: dict[str, str] = dict(DEFAULT_EN_GLOSSARY)

    @property
    def model(self) -> str | None:
        return self.llama.model

    async def start(self, preload: bool, language: str, model: str):
        configure_local_env(self.assets_root, offline=True)
        sfx_path = Path(__file__).resolve().parent / "lettering" / "sfx_dict.json"
        self.sfx_map = build_sfx_map(read_json(sfx_path) if sfx_path.is_file() else {})
        self.en_sfx_map = build_en_sfx_map()
        self.sfx_candidates = {**self.sfx_map, **self.en_sfx_map}
        custom_glossary = load_user_glossary(
            self.glossary_path or (self.assets_root / "rules" / "glossary.json")
        )
        self.custom_glossary = custom_glossary
        self.vi_glossary = {**DEFAULT_VI_GLOSSARY, **custom_glossary}
        self.en_glossary = {**DEFAULT_EN_GLOSSARY, **custom_glossary}

        if preload:
            await self.vision.load_detector()
            if self.vision.has_bubble_detector():
                await asyncio.to_thread(self.vision.load_bubble_detector)
            if self.profile.preload_mode in ("lazy_ocr", "full"):
                await self.vision.load_lama()
            if self.profile.preload_mode == "full":
                has_hayai = self.vision.has_hayai()
                if has_hayai:
                    await asyncio.to_thread(self.vision.load_hayai)
                if self.vision.has_ocr48px():
                    await self.vision.load_ocr48px()
                if language == "ja" and not has_hayai and self.vision.has_mocr():
                    self.vision.load_mocr()
            self.vision._clear_cuda_cache()
            if not self.llama.external_base_url:
                resolved = resolve_model(model, self.profile, self.assets_root)
                await self.llama.ensure(resolved)

    async def close(self):
        try:
            await self.llama.close()
        finally:
            self.vision.close()

    @staticmethod
    def vram() -> tuple[int, int]:
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                timeout=2,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            readings = [tuple(map(int, line.split(","))) for line in output.splitlines() if line.strip()]
            if readings and all(0 <= used <= total and total > 0 for used, total in readings):
                used, total = map(sum, zip(*readings))
                return used, total
        except (OSError, subprocess.SubprocessError, ValueError):
            pass

        torch = sys.modules.get("torch")
        if torch is None or not torch.cuda.is_initialized():
            return 0, 0
        try:
            free, total = torch.cuda.mem_get_info()
        except RuntimeError:
            return 0, 0
        return (total - free) // 2**20, total // 2**20

    async def translate_page(
        self,
        image: Image.Image,
        language: str,
        mode: str,
        model: str,
        context: list[dict[str, str]],
        sfx_mode: str = "replace",
        target_lang: str = "en",
        image_format: str = "WEBP",
        image_quality: int = 88,
        glossary: dict[str, str] | None = None,
        external_llm_url: str | None = None,
        external_llm_model: str | None = None,
        region_trace: bool = False,
    ) -> dict:
        started = perf_counter()
        chapter_glossary = _glossary({"glossary": glossary})
        sfx_map = self.en_sfx_map if target_lang == "en" else (self.sfx_map if target_lang == "vi" else {})
        rgb = np.asarray(image)
        stage_started = perf_counter()
        regions, raw_mask = await self.vision.detect(rgb)
        width, height = image.size
        bubble_ms = 0.0
        if getattr(self.vision, "has_bubble_detector", lambda: False)():
            bubble_start = perf_counter()
            detections = await asyncio.to_thread(self.vision.detect_bubbles, image)
            regions = group_regions_by_bubbles(regions, detections, width, height)
            bubble_ms = _elapsed_ms(bubble_start)
        regions = list(regions)
        proposals = await asyncio.to_thread(find_cg_text_candidates, rgb, regions, raw_mask)
        detect_ms = max(0., _elapsed_ms(stage_started) - bubble_ms)
        if raw_mask is not None:
            raw_mask = raw_mask.astype(np.uint8, copy=False)
        located = []
        for index, region in enumerate(regions):
            box = clamped_box(region, width, height)
            if box[0] < box[2] and box[1] < box[3]:
                located.append((index, box))

        traces = [{"id": f"b{i+1:03d}", "region_class": "uncertain", "reason": "unfit"}
                  for i in range(len(regions))]
        repair_masks = {}
        rings = {}

        def ring(index, box):
            if index not in rings:
                rings[index] = _ring_pixels(rgb, box, _region_mask(regions[index], box, raw_mask))
            return rings[index]

        def is_sfx_region(index, box, source):
            region = regions[index]
            if getattr(region, "bubble_box", None) is not None or not is_sfx_candidate(source, self.sfx_candidates):
                return False
            if getattr(region, "is_free_text", False) and lookup_sfx(source, self.sfx_candidates):
                return True
            pixels = ring(index, box)
            return bool(pixels.size and pixels.std(axis=0).max() >= RING_THRESHOLD)

        stage_started = perf_counter()
        has_ocr48px = getattr(self.vision, "has_ocr48px", lambda: False)
        has_hayai = getattr(self.vision, "has_hayai", lambda: False)()
        if has_hayai:
            def hayai_batch(targets):
                crops = []
                for i, box in targets:
                    lines = getattr(regions[i], "lines", ())
                    tilted = len(lines) == 1 and 5 <= cg.line_angle(lines[0]) % 90 <= 85
                    crops.append((i, lines[0] if tilted else box))
                return self.vision.read_hayai_batch(image, crops)

            def dialogue_targets(candidates):
                return [
                    (index, box)
                    for index, box in candidates
                    if not getattr(regions[index], "is_free_text", False)
                    and len(getattr(regions[index], "lines", ())) > 0
                ]

            if language == "zh-Hans" and has_ocr48px():
                zh_targets = dialogue_targets(located)
                reads = await self.vision.read_48px_batch(rgb, regions, zh_targets) if zh_targets else {}
                hayai_targets = [(index, box) for index, box in located if not reads.get(index)]
                if hayai_targets:
                    reads.update(await asyncio.to_thread(hayai_batch, hayai_targets))
            else:
                reads = await asyncio.to_thread(hayai_batch, located)
                if language == "auto":
                    probes = [(index, box) for index, box in located if not is_sfx_region(index, box, reads.get(index, ""))]
                    language = _detect_auto_language(reads, probes) or "ja"
                    if language == "zh-Hans" and has_ocr48px():
                        zh_targets = dialogue_targets(probes)
                        if zh_targets:
                            refined = await self.vision.read_48px_batch(rgb, regions, zh_targets)
                            reads.update({index: text for index, text in refined.items() if HAN.search(text)})
        elif has_ocr48px():
            reads = await self.vision.read_48px_batch(rgb, regions, located)
            if language == "auto":
                probes = ((index, box) for index, box in located if not is_sfx_region(index, box, reads.get(index, "")))
                language = _detect_auto_language(reads, probes) or ("zh-Hans" if any(HAN.search(t) for t in reads.values()) else "ja")
        else:
            language = "ja" if language == "auto" else language
            reads = {index: await asyncio.to_thread(self.vision.read_ja, image, box) for index, box in located}
        primary_ms = _elapsed_ms(stage_started)
        retry_count = await _read_missed_white_bubble_strips(self.vision, image, rgb, regions, raw_mask, reads, language)
        # Keep second-pass reads out of language selection and Pass-1 retries.
        for region in proposals:
            i = len(regions)
            regions.append(region)
            located.append((i, region.xyxy))
            crop = crop_deskewed_polygon(image, region.lines[0])
            text, reason = "", "ocr_empty"
            try:
                # Hayai already retries the contrast variants inside read_batch.
                variants = (crop,) if has_hayai else chain((crop,), contrast_crops(crop))
                for variant in variants:
                    retry_count += 1
                    bounds = (0, 0, *variant.size)
                    if has_hayai:
                        result = await asyncio.to_thread(self.vision.read_hayai_batch, variant, [(i, bounds)])
                        value = result.get(i)
                    elif language == "zh-Hans" and has_ocr48px():
                        local = SimpleNamespace(lines=[rect_quad(bounds)], xyxy=bounds)
                        result = await self.vision.read_48px_batch(np.asarray(variant), [local], [(0, bounds)])
                        value = result.get(0)
                    elif hasattr(self.vision, "read_ja"):
                        value = await asyncio.to_thread(self.vision.read_ja, variant, bounds)
                    else:
                        reason = "pass2_unavailable"
                        break
                    text = normalize_read(value)
                    if text:
                        if len(HAN.findall(text))+len(KANA.findall(text)) < max(2, getattr(region, "glyph_count", 2)):
                            text, reason = "", "partial_pass2"
                            continue
                        break
            except (FileNotFoundError, RuntimeError, ImportError):
                reason = "pass2_unavailable"
            reads[i] = text
            traces.append(dict(id=f"b{i+1:03d}", region_class="uncertain",
                               reason="pass2_recovered" if text else reason))
        ocr_ms = _elapsed_ms(stage_started)
        style_start = perf_counter()

        resolved_model = resolve_model(model, self.profile, self.assets_root)
        bubbles, sources, dialogue, sfx_items, skip_indices = [], {}, [], [], set()
        protected, unreadable = [], []
        page_colorfulness = _page_colorfulness(rgb) if located else 0.0
        for index, box in located:
            trace = traces[index]
            trace["box"] = [v / dim for v, dim in zip(box, (width, height)*2)]
            source = reads.get(index, "")
            normalized = normalize_sfx(source)
            if not (HAN.search(normalized) or KANA.search(normalized) or interjection(source)):
                if trace["reason"] == "unfit":
                    trace["reason"] = "unreadable"
                skip_indices.add(index)
                unreadable.append(box)
                continue
            pixels = ring(index, box)
            is_sfx = is_sfx_region(index, box, normalized)
            if not is_sfx and _is_colorful_cover_title(
                rgb,
                raw_mask,
                regions[index],
                box,
                float(pixels.std(axis=0).max()) if pixels.size else 0.0,
                page_colorfulness=page_colorfulness,
                source_text=normalized,
            ):
                trace.update(region_class="title", reason="protected")
                skip_indices.add(index)
                protected.append(_expanded_box(box, width, height, 5))
                continue
            identity = f"b{index + 1:03d}"
            region = regions[index]
            style_info = cg.estimate(rgb, box, getattr(region, "cg_seed", raw_mask),
                                     lines=getattr(region, "lines", ()), ring_pixels=pixels)
            role = cg.classify(region, box, source, image.size, sfx=is_sfx, style=style_info)
            # Thick black strokes alone can look bold in a narrow white balloon.
            narrow_white = (box[3]-box[1] >= 2.2*(box[2]-box[0])
                            and max(style_info["fg_color"]) < 60
                            and not style_info["stroke_layers"] and not style_info["glow_radius"]
                            and pixels.size and pixels.min() >= 235
                            and all(edge.min() >= 235 for edge in cg.border(rgb, box, 0)))
            if (not is_sfx and not getattr(region, "is_free_text", False)
                    and (role == "free_text" or narrow_white) and min(style_info["bg_color"]) >= 235):
                role = "dialogue"
            if pixels.size and getattr(regions[index], "bubble_box", None) is not None:
                style_info["bg_color"] = np.median(pixels, axis=0).astype(int).tolist()
            style_info["font_family"] = cg.font_profile(role, source, style_info)
            trace.update(region_class=role, **style_info)
            uncertain = getattr(region, "uncertain_artwork", False) or (
                getattr(region, "is_free_text", False) and trace["reason"] != "pass2_recovered"
                and role == "free_text" and pixels.size and pixels.std(axis=0).max() >= RING_THRESHOLD)
            if cg.unsafe_repair(dict(trace, uncertain_artwork=uncertain)):
                skip_indices.add(index)
                protected.append(box)
                trace.update(reason="low_repair_confidence")
                if is_sfx:
                    bubbles.append(dict(id=identity, box=list(box), src=source, text="", vi="", is_sfx=True,
                                        region_class=role, sfx_mode="keep", **style_info))
                continue
            if trace["reason"] not in ("recovered", "pass2_recovered"):
                trace["reason"] = "accepted"
            bubble = {
                "id": identity,
                "box": list(box),
                "src": source,
                "text": "",
                "vi": "",
                "is_sfx": is_sfx,
                "region_class": role, **style_info,
            }
            bubbles.append(bubble)
            if not is_sfx:
                sources[identity] = source
                dialogue.append((bubble, regions[index]))
                continue
            style = _sfx_display_style(
                rgb,
                raw_mask,
                regions[index],
                box,
                normalized,
                sfx_mode,
                width,
                height,
                known_sfx=bool(lookup_sfx(normalized, self.sfx_candidates)),
            )
            bubble["sfx_mode"] = style
            trace["reason"] = "sfx_" + style
            if style != "replace":
                skip_indices.add(index)
                protected.append(_expanded_box(box, width, height, 5))
            if style != "keep":
                sfx_items.append((bubble, regions[index]))
                mapped = lookup_sfx(source, sfx_map) or ""
                bubble["text"] = mapped
                bubble["vi"] = mapped
                if not mapped:
                    sources[identity] = f"[SFX] {source}"

        translations = {}
        profile = {
            "webp_encode_ms": 0.0, "bubble_detect_ms": bubble_ms, "ocr_primary_ms": primary_ms,
            "ocr_retry_ms": max(0., ocr_ms - primary_ms) if retry_count else 0., "ocr_retry_count": retry_count,
            "style_ms": _elapsed_ms(style_start), "lama_crop_count": 0, "llm_retry_count": 0,
            "server_queue_ms": 0., "cache_lookup_ms": 0., "decode_ms": 0.,
        }
        translate_ms = redraw_ms = typeset_ms = 0.0
        base_glossary = (
            self.en_glossary
            if target_lang == "en"
            else (self.vi_glossary if target_lang == "vi" else self.custom_glossary)
        )
        glossary_entries = {**base_glossary, **chapter_glossary}
        active_glossary = {
            term: value
            for term, value in glossary_entries.items()
            if any(term in src for src in sources.values())
            or (
                term in chapter_glossary
                and any(
                    term in pair.get("src", "") or term in (pair.get("text") or pair.get("vi") or "")
                    for pair in context
                )
            )
        }
        ext_kwargs = {"external_url": external_llm_url, "external_model": external_llm_model}
        if mode == "web_redraw":
            redraw = _timed(
                redraw_hybrid,
                rgb,
                regions,
                raw_mask,
                self.vision,
                self.vision.inpainter_config,
                max_crop_size=self.profile.max_crop_size,
                skip_boxes=skip_indices,
                protected_boxes=protected,
                roles=[t["region_class"] for t in traces], repair_masks=repair_masks,
            )
            if sources:
                results = await asyncio.gather(
                    _timed(
                        self.llama.translate,
                        resolved_model,
                        language,
                        sources,
                        active_glossary,
                        context,
                        target_lang=target_lang,
                        **ext_kwargs,
                    ),
                    redraw,
                    return_exceptions=True,
                )
                for result in results:
                    if isinstance(result, BaseException):
                        raise result
                (translations, translate_ms), ((repaired, redraw_stats), redraw_ms) = results
            else:
                (repaired, redraw_stats), redraw_ms = await redraw
            profile["lama_crop_count"] = metric(redraw_stats.get("crop_lama_count"))
        elif sources:
            translations, translate_ms = await _timed(
                self.llama.translate,
                resolved_model,
                language,
                sources,
                active_glossary,
                context,
                target_lang=target_lang,
                **ext_kwargs,
            )

        updated_glossary = dict(chapter_glossary)
        if sources:
            profile["llm_retry_count"] = metric(getattr(self.llama, "retry_count", 0))
            for original, english in getattr(self.llama, "last_extracted_names", {}).items():
                if len(updated_glossary) >= GLOSSARY_LIMIT:
                    break
                updated_glossary.setdefault(original, english)

        for bubble in bubbles:
            if bubble["id"] in translations:
                translation = translations[bubble["id"]].strip()
                if bubble["is_sfx"]:
                    translation = re.sub(r"^(?:\[SFX\]\s*)+", "", translation, flags=re.IGNORECASE)
                bubble["text"] = translation
                bubble["vi"] = translation

        image_base64 = None
        warnings = {}
        if mode == "web_redraw":
            (image_base64, warnings), typeset_ms = await _timed(
                asyncio.to_thread,
                self._encode_image,
                image,
                repaired,
                language,
                dialogue,
                protected,
                unreadable,
                sfx_items,
                raw_mask,
                target_lang=target_lang,
                image_format=image_format,
                image_quality=image_quality, repair_masks=repair_masks, profile=profile,
            )
            typeset_ms = max(0.0, typeset_ms - profile["webp_encode_ms"])
        for trace in traces:
            if trace["id"] in warnings:
                trace["reason"] = warnings[trace["id"]]
        for bubble in bubbles:
            if bubble["id"] in warnings:
                bubble["render_warning"] = warnings[bubble["id"]]
            x0, y0, x1, y1 = bubble["box"]
            bubble["box"] = [round(x0 / width, 6), round(y0 / height, 6), round(x1 / width, 6), round(y1 / height, 6)]
        self.language = language
        context_out = [
            {"src": sources[bubble["id"]], "text": bubble["text"], "vi": bubble["text"]}
            for bubble, _ in dialogue[-10:]
        ]
        mime = "image/png" if image_format.upper() == "PNG" else "image/webp"
        return {
            "status": "ok",
            "mode": mode,
            "width": width,
            "height": height,
            "language": language,
            "target_lang": target_lang,
            "model": resolved_model,
            "bubbles": bubbles,
            **({"regions": traces} if region_trace or os.getenv("LIVE_REGION_TRACE") == "1" else {}),
            "context_out": context_out,
            "glossary_out": updated_glossary,
            "image_base64": image_base64,
            "image_mime": mime if mode == "web_redraw" else None,
            "render_warning": bool(warnings),
            "render_warning_count": len(warnings),
            "timings": {
                "detect_ms": detect_ms,
                "ocr_ms": ocr_ms,
                "redraw_ms": redraw_ms,
                "translate_ms": translate_ms,
                "typeset_ms": typeset_ms,
                **profile,
                "total_ms": _elapsed_ms(started),
            },
        }

    def _encode_image(
        self,
        original: Image.Image,
        repaired: np.ndarray,
        language: str,
        dialogue,
        protected,
        unreadable,
        sfx_items=(),
        raw_mask=None,
        target_lang: str = "en",
        image_format: str = "WEBP",
        image_quality: int = 88,
        repair_masks=None, profile=None,
    ) -> tuple[str, dict[str, str]]:
        rendered = Image.fromarray(repaired)
        warnings: dict[str, str] = {}
        occupied = []
        size = original.size
        replacements = [tuple(bubble["box"]) for bubble, _ in sfx_items if bubble["sfx_mode"] == "replace"]
        blocked = [*protected, *unreadable, *replacements]

        def restore(box, avoid=()):
            overlaps = [other for other in avoid if intersection_area(box, other)]
            mask = None
            if overlaps:
                x, y, right, bottom = box
                mask = Image.new("L", (right - x, bottom - y), 255)
                draw = ImageDraw.Draw(mask)
                for x0, y0, x1, y1 in overlaps:
                    draw.rectangle((x0 - x, y0 - y, x1 - x - 1, y1 - y - 1), fill=0)
            rendered.paste(original.crop(box), box, mask)

        if typeset.ROOT != self.assets_root:
            typeset.ROOT = self.assets_root
            typeset.coverage.cache_clear()
            typeset.face.cache_clear()
        if dialogue:
            bubbles = [_lettering_bubble(bubble, region, size, language) for bubble, region in dialogue]
            if target_lang == "vi":
                typeset.letter_page(rendered, bubbles, clean_plate=True, protected=blocked, unreadable=unreadable)
            else:
                letter_english_page(rendered, repaired, bubbles, blocked, target_lang=target_lang)
            warnings = {bubble["id"]: str(bubble["render_warning"]) for bubble in bubbles if bubble.get("render_warning")}
            for bubble in bubbles:
                if bubble["id"] not in warnings:
                    occupied.extend(bubble.get("layout", {}).get("ink_boxes", [pixel_box(bubble, size)]))
            for bubble in bubbles:
                identity = bubble["id"]
                if target_lang == "vi" and warnings.get(identity) in FALLBACK_WARNINGS and fit_live_fallback(
                    rendered, repaired, bubble, occupied, blocked, target_lang=target_lang
                ):
                    del warnings[identity]
        for box in protected:
            restore(box, occupied)
        if sfx_items:
            failed = render_sfx_items(
                rendered,
                np.asarray(original),
                raw_mask,
                sfx_items,
                occupied,
                [*protected, *unreadable],
                target_lang=target_lang,
            )
            for bubble, _ in sfx_items:
                if bubble["id"] in failed:
                    warnings[bubble["id"]] = "SFX did not fit"
        if warnings:
            footprints = []
            for bubble, region in [*dialogue, *sfx_items]:
                if bubble.get("sfx_mode", "replace") != "replace":
                    continue
                failed = bubble["id"] in warnings
                footprint = (repair_masks or {}).get(id(region))
                if failed:
                    box = _expanded_box(tuple(bubble["box"]), *size, 0 if bubble.get("is_sfx") else 2)
                    # The lettering pass itself may have painted a partial run
                    # beyond the redraw mask. Preserve successful ink above it.
                    if footprint:
                        x, y, r, b = box
                        changed = np.any(np.asarray(rendered.crop(box)) != repaired[y:b, x:r], axis=2)
                        footprints.append(((box, changed), True))
                    else:
                        restore(box, occupied)
                elif footprint:
                    # Failed partial strokes are not successful repair pixels.
                    (x, y, r, b), mask = footprint
                    intact = np.all(np.asarray(rendered.crop((x, y, r, b))) == repaired[y:b, x:r], axis=2)
                    footprint = ((x, y, r, b), mask & intact)
                footprints.append((footprint, failed))
            cg.restore_masks(rendered, original, footprints, occupied, plate=repaired)
        started = perf_counter()
        output = io.BytesIO()
        fmt = image_format.upper()
        if fmt == "PNG":
            rendered.save(output, format="PNG", compress_level=1)
        else:
            rendered.save(output, format="WEBP", quality=image_quality, method=1, lossless=bool(warnings))
            if profile is not None:
                profile["webp_encode_ms"] = _elapsed_ms(started)
        return base64.b64encode(output.getvalue()).decode("ascii"), warnings


def _canonical(data):
    image = _decode_image(data)
    digest = sha256(f"RGB:{image.width}x{image.height}:".encode())
    digest.update(image.tobytes())
    return image, digest.hexdigest()


def _entry_size(result):
    # Base64 is ASCII. Serialize only the small metadata, once, off-loop.
    metadata = dict(result)
    return len(metadata.pop("image_base64", None) or "") + len(compact(metadata).encode()) + 20


class InvalidPageImage(ValueError):
    pass


class ImageTooLarge(InvalidPageImage):
    pass


def _decode_image(data: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(data)) as image:
            if max(image.size) > MAX_IMAGE_DIMENSION or image.width * image.height > MAX_IMAGE_PIXELS:
                raise ImageTooLarge(
                    f"Image exceeds {MAX_IMAGE_DIMENSION} pixels per side or {MAX_IMAGE_PIXELS} pixels total"
                )
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except ImageTooLarge:
        raise
    except Image.DecompressionBombError as error:
        raise ImageTooLarge("Image exceeds the pixel limit") from error
    except (OSError, ValueError, SyntaxError, EOFError, StructError) as error:
        raise InvalidPageImage("Image is empty or corrupt") from error


async def _page_input(request):
    if request.content_type == "application/json":
        fields = await request.json()
        if not isinstance(fields, dict) or not isinstance(fields.get("image_base64"), str):
            raise ValueError("Expected image_base64 in a JSON object")
        encoded = fields["image_base64"]
        if encoded.startswith("data:"):
            prefix, _, encoded = encoded.partition(",")
            if not prefix.startswith("data:image/") or not prefix.endswith(";base64"):
                raise ValueError("Invalid image data URL")
        try:
            return base64.b64decode(encoded, validate=True), fields
        except ValueError as error:
            raise ValueError("Invalid image_base64") from error
    if request.content_type != "multipart/form-data":
        raise ValueError("Expected application/json or multipart/form-data")
    if request.content_length is not None and request.content_length > MAX_BODY:
        raise web.HTTPRequestEntityTooLarge(max_size=MAX_BODY, actual_size=request.content_length)

    fields, data, total = {}, b"", 0
    async for part in await request.multipart():
        if not isinstance(part, BodyPartReader) or not part.name:
            raise ValueError("Expected named multipart fields")
        body = bytearray()
        while chunk := await part.read_chunk():
            total += len(chunk)
            if total > MAX_BODY:
                raise web.HTTPRequestEntityTooLarge(max_size=MAX_BODY, actual_size=total)
            body.extend(chunk)
        if part.name == "image":
            data = bytes(body)
        else:
            fields[part.name] = body.decode("utf-8")
    if "context_json" in fields:
        fields["context"] = json.loads(fields["context_json"])
    if "glossary" in fields:
        fields["glossary"] = json.loads(fields["glossary"])
        if fields["glossary"] is None:
            raise ValueError("glossary must be an object")
    return data, fields


def _field(fields: dict, name: str, choices: tuple[str, ...], default: str) -> str:
    value = fields.get(name, default)
    if value not in choices:
        raise ValueError(f"Invalid {name}; expected {' | '.join(choices)}")
    return value


def _session_id(fields: dict) -> str:
    value = fields.get("session_id", "")
    if not isinstance(value, str):
        raise ValueError("session_id must be a string")
    return value.strip()[:64]


def _context(fields: dict) -> list[dict[str, str]]:
    pairs = fields.get("context", [])
    if not isinstance(pairs, list):
        raise ValueError("context must be a list of dialogue pairs")
    normalized = []
    for pair in pairs[-10:]:
        if not isinstance(pair, dict) or not isinstance(pair.get("src"), str):
            raise ValueError("context entries must contain a string 'src'")
        translated = pair.get("text") if isinstance(pair.get("text"), str) else pair.get("vi")
        if not isinstance(translated, str):
            raise ValueError("context entries must contain a string 'text' or 'vi'")
        normalized.append({"src": pair["src"], "text": translated})
    return normalized


def _glossary(fields: dict) -> dict[str, str]:
    entries = fields.get("glossary")
    if entries is None:
        return {}
    if not isinstance(entries, dict):
        raise ValueError("glossary must be an object")
    glossary: dict[str, str] = {}
    for term, value in entries.items():
        if not isinstance(term, str) or not isinstance(value, str):
            continue
        term, value = term.strip(), value.strip()
        if 1 <= len(term) <= 32 and 1 <= len(value) <= 48:
            glossary[term] = value
            if len(glossary) == GLOSSARY_LIMIT:
                break
    return glossary


@web.middleware
async def cors(request, handler):
    authority = re.fullmatch(r"(?:\[([^\[\]]+)\]|([^:\[\]]+))(?::[0-9]+)?", request.host)
    hostname = (authority[1] or authority[2]).lower() if authority else ""
    try:
        loopback = hostname == "localhost" or ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        loopback = False
    origin = request.headers.get("Origin")
    origin_allowed = origin is None or LOCAL_ORIGIN.fullmatch(origin) is not None
    if not loopback:
        response = web.json_response({"error": "Non-loopback host denied"}, status=403)
    elif request.method == "POST" and not origin_allowed:
        response = web.json_response({"error": "Cross-site origin denied"}, status=403)
    elif request.method == "OPTIONS":
        response = web.Response(status=204)
    else:
        try:
            response = await handler(request)
        except web.HTTPException as error:
            response = web.json_response(
                {"error": error.reason},
                status=error.status,
                headers={name: value for name, value in error.headers.items() if name.lower() != "content-type"},
            )
        except Exception:
            LOG.exception("Live request failed")
            response = web.json_response({"error": "Live translation failed"}, status=500)
    response.headers.add("Vary", "Origin")
    if loopback and origin_allowed:
        response.headers.update(CORS)
        response.headers["Access-Control-Allow-Origin"] = origin or "*"
    return response


class ModelChanged(Exception):
    """Retry a cache miss under the newly advertised model."""


class NoExternalModels(ValueError):
    """The external endpoint returned an empty model list."""


@dataclass
class PageJob:
    key: tuple[str, ...]
    data: bytes
    pixels: int
    context: list
    future: asyncio.Future
    priority: str
    cache_generation: int
    image: object = None
    canonical: str = ""
    page_id: str = ""
    waiters: dict = field(default_factory=dict)
    hit: str = ""
    lookup_ms: float = 0
    decode_ms: float = 0
    queued_at: float = 0
    queue_ms: float = 0
    geometry: str = ""
    started: bool = False
    glossary: dict[str, str] = field(default_factory=dict)
    session_id: str = ""
    refresh_model: bool = False
    sessions: dict[str, dict[str, str]] = field(init=False)

    def __post_init__(self):
        # An empty ID represents legacy callers that still expect writeback.
        self.sessions = {self.session_id: self.glossary}


SERVER_FIELDS = """server_queue_ms cache_lookup_ms decode_ms detect_ms bubble_detect_ms ocr_primary_ms
ocr_retry_ms ocr_retry_count style_ms translate_ms llm_retry_count redraw_ms lama_crop_count typeset_ms
webp_encode_ms ocr_ms total_ms""".split()
CLIENT_FIELDS = """page_turn_detected canvas_first_paint canvas_stable capture_start capture_end
extension_queue_ms upload_ms download_ms overlay_decode_ms overlay_visible end_to_end_ms""".split()


def metric(value):
    return value if type(value) in (float, int) and 0 <= value <= 1e12 else 0


def _page_identity(data):
    try:
        with Image.open(io.BytesIO(data)) as header:
            if max(header.size) > MAX_IMAGE_DIMENSION or header.width * header.height > MAX_IMAGE_PIXELS:
                raise Image.DecompressionBombError()
            return sha256(data).hexdigest(), header.size
    except (OSError, ValueError, SyntaxError, EOFError, StructError) as error:
        raise ValueError("Image is empty or corrupt") from error


def page_token(value):
    return sha256(value.encode()).hexdigest()[:16]


class LiveService:
    def __init__(self, engine, language, model, preload):
        self.engine = engine
        self.traces = deque(maxlen=256)
        self.history = OrderedDict()
        self.language, self.model, self.preload = language, model, preload
        self.ready = False
        self.reserve = max(1, int(os.getenv("LIVE_QUEUE_RESERVE", "1")))
        self.queue = asyncio.PriorityQueue(maxsize=24 + self.reserve)
        self.max_entries = max(0, int(os.getenv("LIVE_CACHE_MAX_ENTRIES", "512")))
        self.metadata = os.getenv("LIVE_CACHE_METADATA", "1") != "0"
        self.pipeline = os.getenv("LIVE_PIPELINE_REVISION", PIPELINE_REVISION)
        self.disk = DiskCache(getattr(engine, "assets_root", ROOT))
        self.aliases = OrderedDict()
        self.resolved_models = OrderedDict()
        self.scope_salt = os.urandom(32)
        self.canonical = {}
        self.pixel_keys = {}
        self.evicted = OrderedDict()
        self.decode_slots = asyncio.Semaphore(2)
        self.max_queue_pixels = int(os.getenv("LIVE_QUEUE_PIXELS", 96_000_000))
        self.max_queue_bytes = int(os.getenv("LIVE_QUEUE_BYTES", 128 << 20))
        self.max_cache_bytes = int(os.getenv("LIVE_CACHE_BYTES", 256 << 20))
        self.queued_pixels = self.queued_bytes = self.cache_bytes = 0
        self.cache_sizes = {}
        self.sequence = count()
        self.cache = OrderedDict()
        self.cache_sessions: dict[tuple, dict[str, dict[str, str]]] = {}
        self.cache_generation = 0
        self.inflight = {}
        self.preparing = set()
        self.font_revision = ""
        self.disk_writes = asyncio.Lock()

    async def lifecycle(self, app):
        worker = None
        try:
            await self.engine.start(self.preload, self.language, self.model)
            self.font_revision = await asyncio.to_thread(self._font_revision)
            worker = asyncio.create_task(self.work(), name="everyweeb-gpu-worker")
            self.ready = True
            yield
        finally:
            self.ready = False
            if worker is not None:
                worker.cancel()
                with suppress(asyncio.CancelledError):
                    await worker
            for task in self.preparing:
                task.cancel()
            await asyncio.gather(*self.preparing, return_exceptions=True)
            for job in self.inflight.values():
                job.future.cancel()
            self.inflight.clear()
            await self.engine.close()

    def _evict(self, key):
        del self.cache[key]
        canonical = self.canonical.pop(key)
        pixel_key = (canonical, *key[1:])
        if self.pixel_keys.get(pixel_key) == key:
            self.pixel_keys.pop(pixel_key)
        self.evicted[key] = self.cache_sessions.get(key, {}) if self.disk.enabled else {}
        if len(self.evicted) > 1024:
            self.evicted.popitem(last=False)
        self.cache_bytes -= self.cache_sizes.pop(key)
        self.cache_sessions.pop(key, None)

    def remember_alias(self, body, canonical):
        self.aliases[body] = canonical
        if len(self.aliases) > 2048:
            self.aliases.popitem(last=False)

    def remember(self, key, canonical, result, size, sessions):
        if size > self.max_cache_bytes:
            return
        if key in self.cache:
            self._evict(key)
        self.evicted.pop(key, None)
        self.cache[key] = result
        self.cache_sizes[key] = size
        self.cache_bytes += size
        self.remember_alias(key[0], canonical)
        self.canonical[key] = canonical
        self.pixel_keys[(canonical, *key[1:])] = key
        self.cache_sessions[key] = {sid: terms for sid, terms in sessions.items() if sid}
        while self.cache and ((self.max_entries and len(self.cache) > self.max_entries)
                              or self.cache_bytes > self.max_cache_bytes):
            self._evict(next(iter(self.cache)))

    async def prepare(self, job):
        started = perf_counter()
        queued = False
        try:
            async with self.decode_slots:
                decode_start = perf_counter()
                image, digest = await asyncio.to_thread(_canonical, job.data)
                job.decode_ms = _elapsed_ms(decode_start)
            job.canonical = digest
            key = self.ram_key(job.key, digest, job.session_id, job.glossary)
            if key is not None and job.cache_generation == self.cache_generation:
                self.remember_alias(job.key[0], digest)
                self.cache.move_to_end(key)
                self.cache_sessions[key].update({sid: terms for sid, terms in job.sessions.items() if sid})
                job.hit = "ram_hit"
                job.future.set_result(self.cache[key])
                return
            if self.disk.enabled:
                rows = await asyncio.to_thread(self.disk.safe, self.disk.lookup, [(job.key, digest, job.page_id)])
                if rows and rows[0][0] and job.cache_generation == self.cache_generation:
                    result, _ = rows[0][0]
                    size = await asyncio.to_thread(_entry_size, result)
                    if job.cache_generation == self.cache_generation and job.sessions:
                        self.remember(job.key, digest, result, size, job.sessions)
                    job.hit = "disk_hit"
                    job.future.set_result(result)
                    return
            if job.refresh_model:
                # Even a different byte encoding can hit the canonical pixel cache above.
                url, previous = job.key[8:10]
                current = await self.discover_model(url)
                if current != previous:
                    raise ModelChanged(current)
            job.image = image
            job.queued_at = perf_counter()
            self.queue.put_nowait((0 if job.priority == "high" else 1, next(self.sequence), job))
            queued = True
        except Exception as error:
            job.future.set_exception(error)
            job.future.exception()
        finally:
            job.lookup_ms = _elapsed_ms(started)
            if not queued:
                self.queued_pixels -= job.pixels
                self.queued_bytes -= len(job.data)
                identity = (job.cache_generation, job.key, job.refresh_model)
                if self.inflight.get(identity) is job:
                    self.inflight.pop(identity)

    async def work(self):
        while True:
            _, _, job = await self.queue.get()
            try:
                if job.started:
                    continue
                job.started = True
                job.queue_ms = _elapsed_ms(job.queued_at)
                self.queued_pixels -= job.pixels
                self.queued_bytes -= len(job.data)
                # Promotion may leave a second queue entry pointing at this job.
                job.data = b""
                image, job.image = job.image, None
                if job.future.done() or not any(t is not None and not t.is_closing() for t in job.waiters.values()):
                    job.future.cancel()
                    continue
                _, _, _, language, mode, model, sfx_mode, target_lang, url, external, _, _ = job.key
                result = await self.engine.translate_page(
                    image, language, mode, model, job.context, sfx_mode=sfx_mode, target_lang=target_lang,
                    glossary=job.glossary,
                    **({"external_llm_url": url, "external_llm_model": external} if url else {}),
                )
                result = {**result, "target_lang": target_lang}
                size = await asyncio.to_thread(_entry_size, result)
                if job.cache_generation == self.cache_generation and job.sessions:
                    self.remember(job.key, job.canonical, result, size, job.sessions)
                    if self.disk.enabled:
                        async with self.disk_writes:
                            if job.cache_generation == self.cache_generation and job.sessions:
                                await asyncio.to_thread(self.disk.safe, self.disk.put, job.key, job.canonical,
                                                        job.page_id, result, job.geometry)
                job.future.set_result(result)
            except asyncio.CancelledError:
                job.future.cancel()
                raise
            except Exception as error:
                job.future.set_exception(error)
                # All HTTP waiters may have disconnected while the job ran.
                job.future.exception()
            finally:
                image = None
                identity = (job.cache_generation, job.key, job.refresh_model)
                if job.future.done() and self.inflight.get(identity) is job:
                    self.inflight.pop(identity)
                self.queue.task_done()

    async def health(self, request):
        language = self.engine.language or ("ja" if self.language == "auto" else self.language)
        used, total = await asyncio.to_thread(self.engine.vram)
        profile = getattr(self.engine, "profile", PROFILES["rtx_8gb"])
        assets_root = getattr(self.engine, "assets_root", ROOT)
        installed = installed_models(assets_root)
        active_model = self.engine.model or resolve_model(self.model, profile, assets_root)
        llama = getattr(self.engine, "llama", None)
        return web.json_response(
            {
                "status": "ok",
                "version": __version__,
                "ready": self.ready,
                "language": language,
                "model": active_model,
                "default_model": profile.default_model,
                "profile": profile.name,
                "backend": profile.llama_backend,
                "models_available": list(LLM_CATALOG.keys()),
                "models_installed": installed,
                "target_languages": list(TARGET_LANGUAGES),
                "external_llm_url": getattr(llama, "external_base_url", "") or "",
                "external_llm_model": getattr(llama, "external_model", "") or "",
                "cache_scope": self.cache_scope(),
                "vram_used_mb": used,
                "vram_total_mb": total,
                "cache_entries": len(self.cache),
            }
        )

    async def dashboard(self, request):
        html_path = Path(__file__).resolve().parent / "dashboard.html"
        if not html_path.is_file():
            return web.json_response({"error": "Dashboard asset missing"}, status=404)
        return web.Response(
            text=html_path.read_text(encoding="utf-8"),
            content_type="text/html",
            charset="utf-8",
            headers={"Cache-Control": "no-store"},
        )

    async def external_models(self, request):
        raw_url = request.query.get("url", "")
        try:
            normalized = normalize_loopback_llm_url(raw_url)
            if not normalized:
                raise ValueError("Query parameter 'url' is required")
            llama = getattr(self.engine, "llama", None)
            if llama is None:
                raise RuntimeError("LLM manager unavailable")
            models = await llama.list_external_models(normalized)
        except ValueError as error:
            return web.json_response({"error": str(error)}, status=400)
        except (httpx.HTTPError, RuntimeError) as error:
            return web.json_response({"error": f"Could not reach local LLM endpoint: {error}"}, status=502)
        return web.json_response({"status": "ok", "url": normalized, "models": models})

    async def clear_cache(self, request):
        session_id = ""
        include_disk = False
        if request.can_read_body and request.content_type == "application/json":
            try:
                body = await request.text()
                if body.strip():
                    fields = json.loads(body)
                    if not isinstance(fields, dict):
                        raise ValueError("Expected a JSON object")
                    session_id = _session_id(fields)
                    include_disk = fields.get("include_disk") is True
            except ValueError as error:
                return web.json_response({"error": str(error)}, status=400)

        if session_id and include_disk:
            return web.json_response({"error": "Disk clear requires a global request"}, status=400)
        if session_id:
            cleared = 0
            for key, sessions in list(self.cache_sessions.items()):
                if session_id in sessions:
                    del sessions[session_id]
                    if not sessions:
                        self._evict(key)
                        cleared += 1
            for sessions in self.evicted.values():
                sessions.pop(session_id, None)
            for job in self.inflight.values():
                job.sessions.pop(session_id, None)
            return web.json_response({"status": "ok", "cleared": cleared, "session_id": session_id})

        cleared = len(self.cache)
        self.cache_generation += 1
        self.cache.clear()
        self.aliases.clear()
        self.canonical.clear()
        self.pixel_keys.clear()
        self.history.clear()
        self.evicted.clear()
        self.cache_sizes.clear()
        self.cache_bytes = 0
        self.cache_sessions.clear()
        if include_disk and self.disk.enabled:
            async with self.disk_writes:
                await asyncio.to_thread(self.disk.clear)
        return web.json_response({"status": "ok", "cleared": cleared})

    def _font_revision(self):
        root = getattr(self.engine, "assets_root", ROOT)
        paths = {typeset.active_dialogue_font(root, target_lang=lang) for lang in TARGET_LANGUAGES}
        paths.update(name for _, _, name in OFL_FONTS)
        return sha256(compact([(name, sha256_file(root / "fonts" / name)) for name in sorted(paths)
                               if (root / "fonts" / name).is_file()]).encode()).hexdigest()

    def cache_scope(self):
        llama = getattr(self.engine, "llama", None)
        values = [getattr(llama, name, "") for name in
                  ("external_api_key", "external_base_url", "external_model")]
        values.extend([getattr(self.engine, "custom_glossary", {}), self.pipeline, self.font_revision])
        return sha256(self.scope_salt + compact(values).encode()).hexdigest()[:32]

    async def scope(self, request):
        return web.json_response({"cache_scope": self.cache_scope()}, headers={"Cache-Control": "no-store"})

    async def discover_model(self, url):
        try:
            available = await self.engine.llama.list_external_models(url)
        except (httpx.HTTPError, RuntimeError, ConnectionError) as exc:
            raise web.HTTPBadGateway(reason="Cannot resolve local LLM model") from exc
        if not available:
            raise NoExternalModels("No external models available")
        return available[0]

    async def settings(self, fields, discovered=None):
        llama = getattr(self.engine, "llama", None)
        url = normalize_loopback_llm_url(fields.get("llm_url")) or getattr(llama, "external_base_url", "")
        external = fields.get("llm_model", "")
        if not isinstance(external, str):
            raise ValueError("llm_model must be a string")
        external = external.strip()[:128] or getattr(llama, "external_model", "")
        hint = None
        refresh = False
        if url and not external and hasattr(llama, "list_external_models"):
            hint = (url, self.cache_scope())
            external = discovered or self.resolved_models.get(hint)
            refresh = bool(external and not discovered)
            if not external:
                external = await self.discover_model(url)
        model = resolve_model(_field(fields, "model", MODEL_IDS, self.model),
                              getattr(self.engine, "profile", PROFILES["rtx_8gb"]),
                              getattr(self.engine, "assets_root", ROOT))
        fingerprint = sha256(compact([getattr(llama, "external_api_key", "") if url else "",
                                      getattr(self.engine, "custom_glossary", {}),
                                      self.font_revision, os.getenv("LIVE_REGION_TRACE", "0")]).encode()).hexdigest()
        settings = (_field(fields, "language", LANGUAGES, self.language),
                _field(fields, "mode", MODES, "web_redraw"),
                model,
                _field(fields, "sfx_mode", SFX_MODES, "replace"),
                _field(fields, "target_lang", TARGET_LANGUAGES, "en"), url, external, fingerprint, self.pipeline)
        return settings, hint, refresh

    @staticmethod
    def capture_settings(settings, fields):
        shape = fields.get("capture_geometry", fields.get("dpr", ""))
        quality = fields.get("quality", "")
        if not shape and not quality:
            return settings
        # Preserve the key shape and legacy fingerprints for ordinary image requests.
        fingerprint = sha256(compact([settings[-2], shape, quality]).encode()).hexdigest()
        return (*settings[:-2], fingerprint, settings[-1])

    @staticmethod
    def revisions(context, glossary):
        return (sha256(compact(context).encode()).hexdigest(),
                sha256(compact(dict(sorted(glossary.items()))).encode()).hexdigest())

    async def check(self, request):
        try:
            payload = await request.json()
            if isinstance(payload, list):
                payload = {"pages": payload}
            if not isinstance(payload, dict):
                raise ValueError("Expected pages")
            pages = payload.get("pages", payload.get("entries"))
            if not isinstance(pages, list) or len(pages) > 1024:
                raise ValueError("Expected up to 1024 pages")
            fields = {**payload, **payload.get("settings", {})}
            settings, _, _ = await self.settings(fields)
            context, glossary = self.revisions(_context(fields), _glossary(fields))
            entries, missing, queries = [], [], []
            for page in pages:
                if not isinstance(page, dict):
                    raise ValueError("Expected page object")
                body = page.get("body_sha", "")
                pixels = page.get("canonical_pixel_hash", "")
                page_id = page.get("page_id", "")
                if not isinstance(page_id, str) or len(page_id) > 4096:
                    raise ValueError("Invalid page_id")
                if not body and not (page_id and pixels):
                    raise ValueError("Expected body_sha or page_id and canonical_pixel_hash")
                revision = page.get("context_hash", context), page.get("glossary_revision", glossary)
                if not all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in (body or pixels, *revision)):
                    raise ValueError("Invalid SHA-256")
                if body:
                    pixels = ""
                key = (body, *revision, *self.capture_settings(settings, {**fields, **page}))
                entry = {"page_id": page.get("page_id", ""), "body_sha": body,
                         "ready": self.ram_key(key, pixels, "", {}) is not None}
                entries.append(entry)
                if not entry["ready"]:
                    missing.append(entry)
                    queries.append((key, pixels, page_id))
            if queries and self.disk.enabled:
                hits = await asyncio.to_thread(self.disk.safe, self.disk.lookup, queries, True)
                for item, (hit, _) in zip(missing, hits or []):
                    item["ready"] = bool(hit)
            return web.json_response({"pages": entries, "ready": sum(e["ready"] for e in entries),
                                      "cache_scope": self.cache_scope()})
        except (ValueError, TypeError) as error:
            return web.json_response({"error": str(error)}, status=400)

    def ram_key(self, key, canonical, session, glossary):
        if key in self.cache:
            return key
        canonical = canonical or self.aliases.get(key[0])
        exact = self.pixel_keys.get((canonical, *key[1:]))
        if exact in self.cache:
            return exact
        if session:
            for candidate in reversed(self.cache):
                same = self.canonical[candidate] == canonical if canonical else candidate[0] == key[0]
                terms = self.cache_sessions[candidate].get(session)
                if same and candidate[3:] == key[3:] and terms is not None and terms.items() <= glossary.items():
                    return candidate
        return None

    async def profiler(self, request):
        if request.method == "POST":
            try:
                limit = 64 * 1024
                if (request.content_length or 0) > limit:
                    raise web.HTTPRequestEntityTooLarge(max_size=limit, actual_size=request.content_length)
                body = bytearray()
                async for chunk in request.content.iter_chunked(8192):
                    size = len(body) + len(chunk)
                    if size > limit:
                        raise web.HTTPRequestEntityTooLarge(max_size=limit, actual_size=size)
                    body.extend(chunk)
                data = json.loads(body)
                if not isinstance(data, dict):
                    raise ValueError
                token = page_token(str(data.get("page_id", "")))
            except ValueError:
                raise web.HTTPBadRequest()
            for row in reversed(self.traces):
                if (row["trace_id"] == data["trace_id"] if data.get("trace_id") else row["page_id"] == token):
                    row.update({k: metric(data[k]) for k in CLIENT_FIELDS if k in data})
                    return web.json_response({"merged": True})
            return web.json_response({"merged": False})
        rows = list(self.traces)
        index = math.ceil(.95 * len(rows)) - 1
        summary = dict(count=len(rows), by_cache_status=Counter(r["cache_status"] for r in rows),
                       p95={k: sorted(r[k] for r in rows)[index] if rows else 0
                            for k in SERVER_FIELDS + CLIENT_FIELDS if k.endswith("_ms")})
        return web.json_response(dict(traces=rows, summary=summary))

    async def translate(self, request, *, retry=None):
        try:
            if retry is None:
                data, fields = await _page_input(request)
                discovered = None
            else:
                data, fields, discovered = retry
                retry = None
            scope = self.cache_scope()
            settings, hint, refresh = await self.settings(fields, discovered)
            settings = self.capture_settings(settings, fields)
            priority = _field(fields, "priority", ("high", "prefetch"), "high")
            context, glossary = _context(fields), _glossary(fields)
            session = _session_id(fields)
            page_id = fields.get("page_id", "")
            if not isinstance(page_id, str) or len(page_id) > 4096:
                raise ValueError("Invalid page_id")
            if not isinstance(fields.get("image_hash", ""), str):
                raise ValueError("image_hash must be a string")
            omit = (str(fields.get("precache_only")).lower() in ("1", "true")
                    or str(fields.get("return_image")).lower() in ("0", "false"))
            started = perf_counter()
            body, dimensions = await asyncio.to_thread(_page_identity, data)
            pixels = dimensions[0] * dimensions[1]
        except Image.DecompressionBombError:
            return web.json_response({"error": "Image exceeds allowed pixels"}, status=413)
        except (ValueError, BadHttpMessage, AssertionError) as error:
            return web.json_response({"error": str(error) or "Invalid page request"}, status=400)

        key = (body, *self.revisions(context, glossary), *settings)
        reason = "ram_evicted" if key in self.evicted else "never_prefetched"
        if not self.disk.enabled and key not in self.cache and key not in self.evicted:
            for prior in reversed(self.cache):
                if prior[0] == body:
                    reason = "glossary_revision" if prior[2] != key[2] else "different_settings"
                    break
        canonical = ""
        decode_ms = queue_ms = 0.
        token = page_token(page_id or body)
        geometry = page_token(compact([dimensions, fields.get("capture_geometry", fields.get("dpr", ""))]))
        generation = self.cache_generation

        def respond(result, status, resident_key, elapsed):
            # Keep the selection after RAM eviction so disk hits need no discovery.
            if hint and resident_key in self.cache and generation == self.cache_generation:
                self.resolved_models[hint] = settings[6]
                self.resolved_models.move_to_end(hint)
                if len(self.resolved_models) > 128:
                    self.resolved_models.popitem(last=False)
            output = dict(result, cached=status in ("ram_hit", "disk_hit"), cache_scope=scope)
            if omit:
                output.pop("image_base64", None)
            timings = dict(result.get("timings", {}))
            if self.metadata:
                digest = canonical or self.canonical.get(resident_key) or body
                previous = self.history.get(token)
                why = reason
                if previous and page_id:
                    old, shape, pixels_hash = previous
                    if old[-1] != key[-1]:
                        why = "pipeline_revision"
                    elif old[2] != key[2]:
                        why = "glossary_revision"
                    elif geometry != shape:
                        why = "different_capture_geometry"
                    elif old[1:] != key[1:]:
                        why = "different_settings"
                    elif pixels_hash != digest:
                        why = "different_image_bytes"
                    elif self.disk.enabled:
                        why = "disk_missing"
                if key in self.evicted or reason == "ram_evicted":
                    why = "ram_evicted"
                self.history[token] = key, geometry, digest
                self.history.move_to_end(token)
                if len(self.history) > 2048:
                    self.history.popitem(last=False)
                timings.update({k: metric(timings.get(k)) if status == "miss" else 0 for k in SERVER_FIELDS})
                timings["decode_ms"] = decode_ms
                timings["server_queue_ms"] = queue_ms if status == "miss" else 0
                timings["total_ms"] = _elapsed_ms(started)
                elapsed = max(0., elapsed - decode_ms)
                timings["cache_lookup_ms"] = elapsed
                output.update(cache_status=status, cache_lookup_ms=elapsed, page_id=page_id,
                              cache_miss_reason="none" if output["cached"] else
                              ("inflight_wait" if status == "inflight_hit" else why),
                              canonical_pixel_hash=self.aliases.get(body) or canonical,
                              body_sha=body, cache_body_sha=resident_key[0], context_hash=resident_key[1],
                              glossary_revision=resident_key[2], pipeline_revision=self.pipeline)
                output["trace_id"] = secrets.token_hex(12)
                self.traces.append(dict(trace_id=output["trace_id"], page_id=token, cache_status=status,
                                        cache_miss_reason=output["cache_miss_reason"],
                                        **{k: timings[k] for k in SERVER_FIELDS}, **dict.fromkeys(CLIENT_FIELDS, 0)))
            else:
                for name in SERVER_FIELDS:
                    if name not in ("detect_ms", "ocr_ms", "redraw_ms", "translate_ms", "typeset_ms", "total_ms"):
                        timings.pop(name, None)
            if timings:
                output["timings"] = timings
            return web.json_response(output)

        def ram_hit():
            resident = self.ram_key(key, canonical, session, glossary)
            if resident is not None:
                if canonical and resident[0] != body:
                    self.remember_alias(body, canonical)
                self.cache.move_to_end(resident)
                if session:
                    self.cache_sessions[resident][session] = glossary
                return respond(self.cache[resident], "ram_hit", resident, _elapsed_ms(started))

        def pending():
            # A pinned model must never follow an automatic job to another model.
            job = self.inflight.get((self.cache_generation, key, refresh))
            if job and job.sessions:
                return job
            for (epoch, other, automatic), candidate in self.inflight.items():
                if automatic != refresh:
                    continue
                if not candidate.sessions or epoch != self.cache_generation or other[3:] != key[3:]:
                    continue
                if other[0] != body and (not canonical or candidate.canonical != canonical):
                    continue
                terms = candidate.sessions.get(session)
                if other[1:3] == key[1:3] or (session and terms is not None and terms.items() <= glossary.items()):
                    return candidate

        hit = ram_hit()
        if hit is not None:
            return hit
        job = pending()
        if not job and self.disk.enabled:
            disk_key = key
            if session:
                # Preserve the same per-tab context-growth rule across RAM eviction.
                for prior in reversed(self.evicted):
                    terms = self.evicted[prior].get(session)
                    if (prior[0] == body and prior[3:] == settings and terms is not None
                            and terms.items() <= glossary.items()):
                        disk_key = prior
                        break
            rows = await asyncio.to_thread(self.disk.safe, self.disk.lookup, [(disk_key, canonical, page_id, geometry)])
            disk_hit, why = rows[0] if rows else (None, "disk_missing")
            if disk_hit and generation == self.cache_generation:
                result, digest = disk_hit
                size = await asyncio.to_thread(_entry_size, result)
                if generation == self.cache_generation:
                    sessions = {**self.evicted.get(disk_key, {}), session: glossary}
                    canonical = digest
                    self.remember(disk_key, digest, result, size, sessions)
                    return respond(result, "disk_hit", disk_key, _elapsed_ms(started))
            if why != "never_prefetched" and reason != "ram_evicted":
                reason = why

        hit = ram_hit()
        if hit is not None:
            return hit
        job = pending()
        is_new = job is None
        if is_new:
            waiting = self.queue.qsize() + sum(not task.done() for task in self.preparing)
            if (waiting >= self.queue.maxsize or (priority == "prefetch" and waiting >= 24)
                    or self.queued_bytes + len(data) > self.max_queue_bytes
                    or self.queued_pixels + pixels > self.max_queue_pixels):
                # A different lossless encoding may still be resident. Probe under
                # a decode slot without retaining another queued image.
                if pixels <= self.max_queue_pixels and (self.cache or self.disk.enabled):
                    try:
                        async with self.decode_slots:
                            decode_start = perf_counter()
                            decoded, canonical = await asyncio.to_thread(_canonical, data)
                            decode_ms = _elapsed_ms(decode_start)
                            del decoded
                    except InvalidPageImage as error:
                        return web.json_response({"error": str(error)}, status=400)
                    hit = ram_hit()
                    if hit is not None:
                        return hit
                    if self.disk.enabled:
                        rows = await asyncio.to_thread(self.disk.safe, self.disk.lookup, [(key, canonical, page_id)])
                        if rows and rows[0][0] and generation == self.cache_generation:
                            return respond(rows[0][0][0], "disk_hit", key, _elapsed_ms(started))
                return web.json_response({"error": "Server queue full"}, status=503)
            job = PageJob(key, data, pixels, context, asyncio.get_running_loop().create_future(),
                          priority, self.cache_generation, canonical=canonical,
                          page_id=page_id, geometry=geometry, glossary=glossary, session_id=session, refresh_model=refresh)
            self.queued_pixels += pixels
            self.queued_bytes += len(data)
            self.inflight[(job.cache_generation, key, refresh)] = job
        else:
            job.sessions[session] = glossary
        if is_new:
            task = asyncio.create_task(self.prepare(job))
            self.preparing.add(task)
            task.add_done_callback(self.preparing.discard)
        elif priority == "high" and job.priority == "prefetch" and not job.started:
            job.priority = priority
            if job.image is not None:
                with suppress(asyncio.QueueFull):
                    self.queue.put_nowait((0, next(self.sequence), job))
        lookup = _elapsed_ms(started)
        job.waiters[id(request)] = getattr(request, "transport", None)
        if not job.refresh_model:
            data = fields = None
        try:
            result = await asyncio.shield(job.future)
        except ModelChanged as changed:
            # Retry both cache tiers with the new identity before rendering.
            return await self.translate(request, retry=(data, fields, changed.args[0]))
        except ImageTooLarge as error:
            return web.json_response({"error": str(error)}, status=413)
        except asyncio.QueueFull:
            return web.json_response({"error": "Server queue full"}, status=503)
        except (InvalidPageImage, NoExternalModels) as error:
            return web.json_response({"error": str(error)}, status=400)
        finally:
            job.waiters.pop(id(request), None)
        canonical = job.canonical
        if is_new:
            decode_ms, queue_ms = job.decode_ms, job.queue_ms
        return respond(result, job.hit or ("miss" if is_new else "inflight_hit"), job.key, lookup + job.lookup_ms)


def create_app(
    engine=None,
    *,
    default_lang: str = "auto",
    default_model: str = "auto",
    preload_models: bool = False,
    assets_root: Path | None = None,
    profile_name: str = "auto",
    backend: str = "auto",
    glossary_path: Path | None = None,
    external_llm_url: str | None = None,
    external_llm_model: str | None = None,
    external_llm_api_key: str | None = None,
):
    if engine is None:
        root = Path(assets_root or os.environ.get("EVERYWEEB_ROOT") or ROOT).resolve()
        profile = resolve_runtime_profile(root, override_profile=profile_name, override_backend=backend)
        engine = LiveEngine(
            root,
            profile=profile,
            glossary_path=glossary_path,
            external_llm_url=external_llm_url,
            external_llm_model=external_llm_model,
            external_llm_api_key=external_llm_api_key,
        )
    service = LiveService(engine, default_lang, default_model, preload_models)
    app = web.Application(client_max_size=MAX_BODY, middlewares=[cors])
    app[SERVICE_KEY] = service
    app.cleanup_ctx.append(service.lifecycle)
    app.router.add_get("/", service.dashboard)
    app.router.add_get("/health", service.health)
    app.router.add_get("/cache/scope", service.scope)
    app.router.add_get("/v1/external-models", service.external_models)
    app.router.add_post("/cache/check", service.check)
    app.router.add_post("/v1/cache/clear", service.clear_cache)
    app.router.add_get("/v1/profiler/traces", service.profiler)
    app.router.add_post("/v1/profiler/traces", service.profiler)
    app.router.add_post("/v1/translate-page", service.translate)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--default-lang", choices=LANGUAGES, default="auto")
    parser.add_argument("--default-model", choices=MODEL_IDS, default="auto")
    parser.add_argument("--profile", choices=profile_names(), default="auto")
    parser.add_argument("--backend", choices=("auto", "cuda-12.4", "cuda-13.5", "vulkan"), default="auto")
    parser.add_argument("--glossary", type=Path)
    parser.add_argument("--llm-url", help="Optional local loopback OpenAI-compatible URL (Ollama/LM Studio)")
    parser.add_argument("--llm-model", help="Model name on the local external LLM endpoint")
    parser.add_argument("--llm-api-key", help="Optional Bearer token for the local external LLM endpoint")
    parser.add_argument("--preload-models", action="store_true")
    parser.add_argument("--assets-root", type=Path)
    args = parser.parse_args()
    try:
        loopback = ipaddress.ip_address(args.host).is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        parser.error("--host must be a loopback IP address")
    if args.llm_url:
        try:
            normalize_loopback_llm_url(args.llm_url)
        except ValueError as error:
            parser.error(str(error))
    app = create_app(
        default_lang=args.default_lang,
        default_model=args.default_model,
        preload_models=args.preload_models,
        assets_root=args.assets_root,
        profile_name=args.profile,
        backend=args.backend,
        glossary_path=args.glossary,
        external_llm_url=args.llm_url,
        external_llm_model=args.llm_model,
        external_llm_api_key=args.llm_api_key,
    )
    loop = asyncio.new_event_loop()
    stopping = False

    def exit_server():
        nonlocal stopping
        if stopping:
            return
        stopping = True
        raise web.GracefulExit()

    def handle_signal(signum, frame):
        if not loop.is_closed():
            loop.call_soon_threadsafe(exit_server)

    previous = {sig: signal.signal(sig, handle_signal) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        web.run_app(
            app,
            host=args.host,
            port=args.port,
            loop=loop,
            handle_signals=False,
            handler_cancellation=True,
            shutdown_timeout=5,
        )
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    main()
