"""Compact folder translation CLI powered by Everyweeb's local LiveEngine."""

from __future__ import annotations

import argparse
import asyncio
import base64
from pathlib import Path
import re
import sys

from PIL import Image, ImageOps

from app.hardware import resolve_runtime_profile
from app.lettering.typeset_en import SFX_MODES
from app.profiles import MODEL_IDS, profile_names
from app.runtime import OUTPUT_DIR, ROOT, write_json
from app.server import LANGUAGES, TARGET_LANGUAGES, LiveEngine

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def list_chapter_images(directory: Path) -> list[Path]:
    """Return supported image files sorted in natural numeric reading order."""
    files = [file for file in directory.iterdir() if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(
        files,
        key=lambda file: (
            tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", file.name.casefold())),
            file.name,
        ),
    )


def valid_output(path: Path, image_format: str) -> bool:
    try:
        with Image.open(path) as image:
            if image.format != image_format.upper():
                return False
            image.verify()
        with Image.open(path) as image:
            image.load()
        return True
    except (OSError, SyntaxError, ValueError, EOFError, Image.DecompressionBombError):
        return False


async def translate_folder(
    input_dir: Path,
    output_dir: Path,
    *,
    language: str = "auto",
    target_lang: str = "en",
    model: str = "auto",
    sfx_mode: str = "replace",
    image_format: str = "png",
    quality: int = 90,
    resume: bool = False,
    region_trace: bool = False,
    engine: LiveEngine | None = None,
    assets_root: Path | None = None,
    profile_name: str = "auto",
    backend: str = "auto",
    glossary_path: Path | None = None,
    external_llm_url: str | None = None,
    external_llm_model: str | None = None,
) -> dict:
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if output_dir == input_dir:
        raise ValueError("Output directory must be different from input directory.")
    images = list_chapter_images(input_dir)
    if not images:
        raise ValueError(f"No supported manga images found in {input_dir}")

    ext = ".png" if image_format.lower() == "png" else ".webp"
    pages = [(source, output_dir / f"{source.stem}{ext}") for source in images]
    by_output: dict[str, list[str]] = {}
    for source, dest in pages:
        by_output.setdefault(dest.name.casefold(), []).append(source.name)
    collisions = [f"{name} <- {', '.join(inputs)}" for name, inputs in by_output.items() if len(inputs) > 1]
    if collisions:
        raise ValueError("Output filename collision. Rename the input files: " + "; ".join(collisions))

    output_dir.mkdir(parents=True, exist_ok=True)
    owns_engine = engine is None
    if engine is None:
        root = Path(assets_root or ROOT).resolve()
        profile = resolve_runtime_profile(root, override_profile=profile_name, override_backend=backend)
        engine = LiveEngine(
            root,
            profile=profile,
            glossary_path=glossary_path,
            external_llm_url=external_llm_url,
            external_llm_model=external_llm_model,
        )

    context: list[dict[str, str]] = []
    glossary: dict[str, str] = {}
    pages_summary = []
    await engine.start(preload=True, language=language, model=model)
    try:
        for index, (source_path, out_path) in enumerate(pages, 1):
            if resume and valid_output(out_path, image_format):
                print(f"[{index}/{len(images)}] Skipping existing {out_path.name}", flush=True)
                pages_summary.append({"source": source_path.name, "output": out_path.name, "skipped": True})
                continue

            with Image.open(source_path) as raw:
                page_image = ImageOps.exif_transpose(raw).convert("RGB")

            result = await engine.translate_page(
                page_image,
                language=language,
                mode="web_redraw",
                model=model,
                context=context,
                sfx_mode=sfx_mode,
                target_lang=target_lang,
                image_format=image_format.upper(),
                image_quality=quality,
                **({"region_trace": True} if region_trace else {}),
                glossary=glossary,
            )
            encoded = result.get("image_base64")
            if not encoded:
                raise RuntimeError(f"No translated image returned for {source_path.name}")
            temp = out_path.with_suffix(out_path.suffix + ".tmp")
            temp.write_bytes(base64.b64decode(encoded))
            temp.replace(out_path)

            context = (context + result.get("context_out", []))[-10:]
            if isinstance(result.get("glossary_out"), dict):
                glossary = dict(result["glossary_out"])
            timings = result.get("timings", {})
            total_s = timings.get("total_ms", 0.0) / 1000.0
            print(
                f"[{index}/{len(images)}] {source_path.name} -> {out_path.name} "
                f"({len(result.get('bubbles', []))} bubbles, {total_s:.2f}s)",
                flush=True,
            )
            pages_summary.append(
                {
                    "source": source_path.name,
                    "output": out_path.name,
                    "language": result.get("language"),
                    "model": result.get("model"),
                    "bubbles": len(result.get("bubbles", [])),
                    "render_warning_count": result.get("render_warning_count", 0),
                    "timings": timings,
                    **({"regions": result["regions"]} if "regions" in result else {}),
                }
            )
    finally:
        if owns_engine:
            await engine.close()

    summary = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "target_lang": target_lang,
        "pages_total": len(images),
        "pages": pages_summary,
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Translate a folder of manga pages locally using Everyweeb.")
    parser.add_argument("input_dir", type=Path, help="Folder containing manga page images")
    parser.add_argument("-o", "--output", type=Path, help="Destination folder (default: output/<chapter>_<lang>)")
    parser.add_argument("--lang", choices=LANGUAGES, default="auto", help="Source language (auto, ja, zh-Hans)")
    parser.add_argument(
        "--target-lang",
        choices=TARGET_LANGUAGES,
        default="en",
        help=f"Target language ({', '.join(TARGET_LANGUAGES)})",
    )
    parser.add_argument("--model", choices=MODEL_IDS, default="auto", help="GGUF model ID or auto")
    parser.add_argument("--llm-url", help="Optional local loopback OpenAI-compatible URL (Ollama/LM Studio)")
    parser.add_argument("--llm-model", help="Model name on the local external LLM endpoint")
    parser.add_argument("--sfx-mode", choices=SFX_MODES, default="replace", help="SFX handling mode")
    parser.add_argument("--format", choices=("png", "webp"), default="png", help="Output image format")
    parser.add_argument("--quality", type=int, default=90, help="WebP quality (1–100)")
    parser.add_argument("--glossary", type=Path, help="Optional custom glossary JSON file")
    parser.add_argument("--profile", choices=profile_names(), default="auto")
    parser.add_argument("--backend", choices=("auto", "cuda-12.4", "cuda-13.5", "vulkan"), default="auto")
    parser.add_argument("--region-trace", action="store_true", help="Include per-region diagnostics in the summary")
    parser.add_argument("--resume", action="store_true", help="Skip pages already rendered in output folder")
    parser.add_argument("--assets-root", type=Path)
    args = parser.parse_args(argv)

    input_dir = args.input_dir.resolve()
    output_dir = args.output.resolve() if args.output else (OUTPUT_DIR / f"{input_dir.name}_{args.target_lang}").resolve()
    try:
        summary = asyncio.run(
            translate_folder(
                input_dir,
                output_dir,
                language=args.lang,
                target_lang=args.target_lang,
                model=args.model,
                sfx_mode=args.sfx_mode,
                image_format=args.format,
                quality=args.quality,
                resume=args.resume,
                region_trace=args.region_trace,
                assets_root=args.assets_root,
                profile_name=args.profile,
                backend=args.backend,
                glossary_path=args.glossary,
                external_llm_url=args.llm_url,
                external_llm_model=args.llm_model,
            )
        )
        print(f"Done: {summary['pages_total']} page(s) saved to {summary['output_dir']}", flush=True)
    except Exception as exc:
        print(f"Folder translation failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
