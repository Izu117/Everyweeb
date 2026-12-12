"""Download and SHA-256 verify public models, llama.cpp binaries, fonts, and upstream vision modules."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import zipfile

from app.hardware import resolve_runtime_profile
from app.profiles import (
    LLAMA_BACKENDS,
    LLAMA_RELEASE_BASE,
    LLM_CATALOG,
    MIT_ARCHIVE_SHA256,
    MIT_REV,
    OFL_FONTS,
    VISION_ASSETS,
)
from app.runtime import ROOT, load_local_config, read_json, save_local_config, write_json


def hf_url(repo: str, revision: str, filename: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_file(
    url: str, target: Path, expected_sha256: str | None = None, *, require_sha256: bool = False
) -> Path:
    """Download a file with resume support and mandatory SHA-256 verification when provided."""
    if require_sha256 and not expected_sha256:
        raise RuntimeError(f"SHA-256 required for {target.name}")
    if target.is_file():
        if not expected_sha256 or sha256_file(target) == expected_sha256:
            return target
        raise RuntimeError(f"Checksum mismatch for existing file: {target}. Delete it and re-run setup.")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    print(f"[download] {target.name}", flush=True)

    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl:
        subprocess.run(
            [
                curl,
                "-fLsS",
                "--retry",
                "3",
                "--connect-timeout",
                "30",
                "--speed-time",
                "90",
                "--speed-limit",
                "1024",
                "--continue-at",
                "-",
                "--output",
                str(partial),
                url,
            ],
            check=True,
        )
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "Everyweeb/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, partial.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)

    if expected_sha256:
        actual = sha256_file(partial)
        if actual != expected_sha256:
            partial.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 verification failed for {target.name}: expected {expected_sha256}, got {actual}"
            )
    partial.replace(target)
    return target


def safe_extract_zip(archive: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_target = target_dir.resolve()
    with zipfile.ZipFile(archive) as zipped:
        for entry in zipped.infolist():
            dest = (target_dir / entry.filename).resolve()
            if not dest.is_relative_to(resolved_target):
                raise ValueError(f"Unsafe ZIP entry path: {entry.filename}")
        zipped.extractall(target_dir)


def _llama_executable(llama_dir: Path) -> Path:
    return llama_dir / ("llama-server.exe" if os.name == "nt" else "llama-server")


def _probe_llama_device(executable: Path, backend: str) -> bool:
    try:
        proc = subprocess.run(
            [str(executable), "--list-devices"],
            capture_output=True,
            text=True,
            cwd=executable.parent,
            timeout=20,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        return False
    if backend.startswith("cuda"):
        return "CUDA" in combined
    if backend == "vulkan":
        return "Vulkan" in combined or "Available devices" in combined
    return True


def install_llama(root: Path, backend: str, *, allow_vulkan_fallback: bool = True) -> str:
    """Download and verify prebuilt llama.cpp binaries, falling back to Vulkan if CUDA fails."""
    if backend not in LLAMA_BACKENDS:
        raise ValueError(f"Unsupported llama.cpp backend: {backend}")
    downloads = root / "cache" / "downloads"
    llama_dir = root / "vendor" / "llama"
    marker = llama_dir / ".backend"
    exe = _llama_executable(llama_dir)
    if exe.is_file() and marker.is_file() and marker.read_text(encoding="utf-8").strip() == backend:
        if _probe_llama_device(exe, backend):
            return backend

    chain = [backend]
    if allow_vulkan_fallback and backend == "cuda-13.5":
        chain.extend(("cuda-12.4", "vulkan"))
    elif allow_vulkan_fallback and backend == "cuda-12.4":
        chain.append("vulkan")

    last_error = ""
    for candidate in chain:
        if llama_dir.exists():
            shutil.rmtree(llama_dir)
        llama_dir.mkdir(parents=True, exist_ok=True)
        for filename, expected_sha in LLAMA_BACKENDS[candidate]:
            archive = download_file(f"{LLAMA_RELEASE_BASE}/{filename}", downloads / filename, expected_sha)
            safe_extract_zip(archive, llama_dir)
        exe = _llama_executable(llama_dir)
        if exe.is_file() and _probe_llama_device(exe, candidate):
            marker.write_text(candidate + "\n", encoding="utf-8")
            saved = load_local_config(root)
            if saved.get("llama_backend") != candidate:
                saved["llama_backend"] = candidate
                save_local_config(saved, root=root)
            if candidate != backend:
                print(f"[llama.cpp] Fell back from {backend} to {candidate} (updated config.local.json).", flush=True)
            return candidate
        last_error = f"llama-server failed device probe for {candidate}"
        print(f"[llama.cpp] Warning: {last_error}", flush=True)
    raise RuntimeError(last_error or "Failed to install llama.cpp binaries")


def install_vision(root: Path, *, include_manga_ocr: bool = False) -> None:
    """Download and verify all public Vision & Dual-OCR weights."""
    vision_dir = root / "models" / "vision"
    vision_dir.mkdir(parents=True, exist_ok=True)

    ctd = VISION_ASSETS["ctd"]
    download_file(ctd["url"], vision_dir / ctd["filename"], ctd["sha256"])

    lama = VISION_ASSETS["lama"]
    download_file(
        hf_url(lama["repo"], lama["revision"], lama["filename"]),
        vision_dir / lama["filename"],
        lama["sha256"],
    )

    for key in ("ocr48px", "ocr48px_dict"):
        entry = VISION_ASSETS[key]
        download_file(entry["url"], vision_dir / entry["filename"], entry["sha256"])

    hf_groups = ["bubble_detector", "hayai_ocr"]
    if include_manga_ocr:
        hf_groups.append("manga_ocr")
    for group in hf_groups:
        entry = VISION_ASSETS[group]
        dest_dir = vision_dir / entry["dir"]
        for filename, expected_sha in entry["files"].items():
            download_file(hf_url(entry["repo"], entry["revision"], filename), dest_dir / filename, expected_sha)


def install_llm(root: Path, model_ids: list[str]) -> None:
    """Download and verify selected public Apache-2.0 GGUF models."""
    llm_dir = root / "models" / "llm"
    llm_dir.mkdir(parents=True, exist_ok=True)
    for model_id in model_ids:
        if model_id not in LLM_CATALOG:
            raise ValueError(f"Unknown model ID: {model_id}. Choose from: {', '.join(LLM_CATALOG)}")
        spec = LLM_CATALOG[model_id]
        download_file(hf_url(spec.repo, spec.revision, spec.filename), llm_dir / spec.filename, spec.sha256)


def ensure_upstream_source(
    root: Path, expected_sha256: str | None = MIT_ARCHIVE_SHA256, *, require_sha256: bool = True
) -> Path:
    mit_dir = root / "vendor" / "manga-image-translator"
    receipt = mit_dir / ".everyweeb-source.json"
    archive = root / "cache" / "downloads" / f"manga-image-translator-{MIT_REV}.zip"
    url = f"https://codeload.github.com/zyddnys/manga-image-translator/zip/{MIT_REV}"
    if require_sha256 and not expected_sha256:
        raise RuntimeError("SHA-256 required for upstream source")
    if (mit_dir / "manga_translator").is_dir():
        if not expected_sha256:
            return mit_dir
        if receipt.is_file() and read_json(receipt) == {
            "revision": MIT_REV, "url": url, "sha256": expected_sha256, "verified": True
        }:
            return mit_dir
        raise RuntimeError("Upstream source receipt missing or mismatched. Move the vendor source aside and retry.")

    download_file(url, archive, expected_sha256, require_sha256=require_sha256)
    digest = expected_sha256 or sha256_file(archive)
    safe_extract_zip(archive, mit_dir.parent)
    extracted = mit_dir.parent / f"manga-image-translator-{MIT_REV}"
    if not (extracted / "manga_translator").is_dir():
        raise RuntimeError("Upstream ZIP is missing the manga_translator package")
    write_json(extracted / receipt.name, {
        "revision": MIT_REV, "url": url, "sha256": digest, "verified": bool(expected_sha256)
    })
    if mit_dir.exists():
        shutil.rmtree(mit_dir)
    extracted.rename(mit_dir)
    return mit_dir


def install_upstream_and_fonts(root: Path) -> None:
    """Fetch pinned manga-image-translator source (GPL-3.0) and Google Fonts (SIL OFL 1.1)."""
    ensure_upstream_source(root)
    fonts_dir = root / "fonts"
    fonts_dir.mkdir(parents=True, exist_ok=True)
    for family, remote, local in OFL_FONTS:
        base = f"https://raw.githubusercontent.com/google/fonts/main/ofl/{family}"
        download_file(f"{base}/{remote}", fonts_dir / local)
        license_url = (
            "https://raw.githubusercontent.com/fontsource/font-files/main/fonts/google/m-plus-rounded-1c/LICENSE"
            if family == "mplusrounded1c"
            else f"{base}/OFL.txt"
        )
        download_file(license_url, fonts_dir / f"{family}-OFL.txt")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify Everyweeb models and runtime assets.")
    parser.add_argument(
        "part",
        choices=("all", "llama", "vision", "llm", "source"),
        help="Asset group to install",
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--backend", default="auto", choices=("auto", "cuda-12.4", "cuda-13.5", "vulkan"))
    parser.add_argument(
        "--models",
        default="auto",
        help="Comma-separated LLM IDs to download, or 'auto' for the hardware profile's default model",
    )
    parser.add_argument("--include-manga-ocr", action="store_true", help="Also download MangaOCR fallback weights")
    parser.add_argument("--no-vulkan-fallback", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    profile = resolve_runtime_profile(root, override_backend=args.backend)
    backend = profile.llama_backend if args.backend == "auto" else args.backend

    if args.part in ("all", "source"):
        install_upstream_and_fonts(root)
    if args.part in ("all", "llama"):
        actual = install_llama(root, backend, allow_vulkan_fallback=not args.no_vulkan_fallback)
        print(f"[llama.cpp] Active backend: {actual}", flush=True)
    if args.part in ("all", "vision"):
        install_vision(root, include_manga_ocr=args.include_manga_ocr)
    if args.part in ("all", "llm"):
        selected = [profile.default_model] if args.models == "auto" else [
            item.strip() for item in args.models.split(",") if item.strip()
        ]
        install_llm(root, selected)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Asset installation failed: {exc}", file=sys.stderr)
        sys.exit(1)
