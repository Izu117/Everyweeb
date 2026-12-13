"""Local manga vision detectors (RT-DETR-v2 + CTD), Hayai OCR v2.7, and reading order."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from importlib.machinery import ModuleSpec
import json
import math
import os
from pathlib import Path
import re
import sys
from types import ModuleType
import unicodedata

import cv2
import numpy as np

from app.assets import sha256_file
from app.profiles import VISION_ASSETS
from app.vision.bubble_geometry import intersection_area

BUBBLE_WEIGHTS = VISION_ASSETS["bubble_detector"]["dir"]
HAYAI_WEIGHTS = VISION_ASSETS["hayai_ocr"]["dir"]
CTD_HASH = VISION_ASSETS["ctd"]["sha256"]
LAMA_HASH = VISION_ASSETS["lama"]["sha256"]
OCR48_HASH = VISION_ASSETS["ocr48px"]["sha256"]
OCR48_DICT_HASH = VISION_ASSETS["ocr48px_dict"]["sha256"]

_DETECTION_KEYS = {"bubble": "bubbles", "text_bubble": "text_bubbles", "text_free": "text_free"}
_CJK = r"[\u3040-\u30ff\u31f0-\u31ff\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af]"
_CJK_SPACE = re.compile(rf"(?<={_CJK})\s+(?={_CJK})")


def _clamp(box, width, height):
    return tuple(max(0, min(limit, round(value))) for value, limit in zip(box, (width, height) * 2))


def _area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def containment_ratio(inner, outer):
    return intersection_area(inner, outer) / max(1, _area(inner))


def rect_quad(box):
    x0, y0, x1, y1 = box
    return np.array(((x0, y0), (x1, y0), (x1, y1), (x0, y1)), dtype=np.int32)


def resolve_device(torch, device: str | None = None) -> str:
    if device is not None:
        if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.device_count() > 0):
            return "cpu"
        return device
    return "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"


def resolve_dtype(torch, device: str, preferred: str | None = None):
    """Pick a safe tensor dtype across Pascal (fp32), Turing (fp16), and Ampere+ (bf16)."""
    if device != "cuda":
        return torch.float32
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    try:
        major, _ = torch.cuda.get_device_capability(0)
    except Exception:
        major = 7
    # Pascal (sm_61) has no FP16/BF16 tensor cores; force fp32 for speed & numerical stability.
    if major < 7:
        return torch.float32
    if preferred in mapping:
        if preferred == "bfloat16" and major < 8:
            return torch.float16
        return mapping[preferred]
    if major >= 8:
        return torch.bfloat16
    return torch.float16


def load_upstream_namespace(upstream_root: Path, packages: tuple[str, ...]) -> None:
    """Register minimal namespace packages for manga-image-translator without its web/SD initializers."""
    for name in packages:
        if name in sys.modules:
            continue
        path = upstream_root.joinpath(*name.split(".")[1:])
        if not path.is_dir():
            raise FileNotFoundError(
                f"Missing manga-image-translator module directory: {path}. Run setup.ps1 to install assets."
            )
        module = ModuleType(name)
        module.__path__ = [str(path)]
        module.__spec__ = ModuleSpec(name, loader=None, is_package=True)
        sys.modules[name] = module


@contextmanager
def verified_torch_checkpoint(path: Path, expected_sha256: str):
    """Verify SHA-256 before opting out of PyTorch >=2.6 weights_only for legacy checkpoints."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing verified checkpoint: {path}")
    if sha256_file(path) != expected_sha256:
        raise RuntimeError(f"Checkpoint SHA-256 mismatch: {path.name}")
    key = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    prior = os.environ.get(key)
    os.environ[key] = "1"
    try:
        yield
    finally:
        if prior is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prior


def coalesce_lines(lines, quadrilateral):
    """Merge overlapping CTD line fragments on the same baseline."""
    merged = []
    for line in lines:
        for index, other in enumerate(merged):
            first, second = line.pts, other.pts
            first_size, second_size = np.ptp(first, axis=0), np.ptp(second, axis=0)
            axis = int(first_size[1] > first_size[0])
            if axis != int(second_size[1] > second_size[0]):
                continue
            overlap = np.minimum(first.max(axis=0), second.max(axis=0)) - np.maximum(
                first.min(axis=0), second.min(axis=0)
            )
            minimum = np.minimum(first_size, second_size)
            if (
                overlap[axis] >= 0.12 * minimum[axis]
                and overlap[1 - axis] >= 0.75 * minimum[1 - axis]
                and min(minimum) > 0
            ):
                points = cv2.boxPoints(cv2.minAreaRect(np.vstack((first, second)).astype(np.float32)))
                merged[index] = quadrilateral(points, "", max(line.prob, other.prob))
                break
        else:
            merged.append(line)
    return merged


async def load_ctd(upstream_root: Path, weights_dir: Path, device: str = "cuda"):
    import torch

    load_upstream_namespace(
        upstream_root,
        ("manga_translator", "manga_translator.detection", "manga_translator.inpainting"),
    )
    from manga_translator.detection.ctd import ComicTextDetector

    actual_device = resolve_device(torch, device)

    class LocalCTD(ComicTextDetector):
        _MODEL_DIR, _MODEL_SUB_DIR = str(weights_dir), ""
        _MODEL_MAPPING = {"model-cuda": dict(ComicTextDetector._MODEL_MAPPING["model-cuda"])}

    ctd = LocalCTD()
    if not ctd.is_downloaded():
        raise FileNotFoundError(f"Missing comictextdetector.pt in {weights_dir}. Run setup.ps1.")
    with verified_torch_checkpoint(weights_dir / "comictextdetector.pt", CTD_HASH):
        await ctd.load(actual_device)
    return ctd


async def detect_ctd_regions(ctd, rgb, detect_size: int = 1536):
    from manga_translator.textline_merge import dispatch as merge_regions
    from manga_translator.utils import Quadrilateral
    from manga_translator.utils.sort import sort_regions

    height, width = rgb.shape[:2]
    detected, raw_mask, _ = await ctd.detect(
        rgb, detect_size, 0.45, 0.6, 1.5, False, False, False, False, False
    )
    regions = await merge_regions(coalesce_lines(detected, Quadrilateral), width, height)
    return sort_regions(regions, right_to_left=True, img=rgb), raw_mask


class BubbleDetector:
    @staticmethod
    def has_weights(assets_root: Path) -> bool:
        return (Path(assets_root) / "models" / "vision" / BUBBLE_WEIGHTS / "model.safetensors").is_file()

    def __init__(self, weights_dir: Path, device: str | None = None, dtype: str | None = None):
        import torch
        from transformers import AutoImageProcessor, RTDetrV2ForObjectDetection

        self.torch = torch
        self.device = resolve_device(torch, device)
        self.dtype = resolve_dtype(torch, self.device, dtype)
        self.processor = AutoImageProcessor.from_pretrained(str(weights_dir), local_files_only=True)
        self.model = (
            RTDetrV2ForObjectDetection.from_pretrained(
                str(weights_dir),
                local_files_only=True,
                torch_dtype=self.dtype,
            )
            .to(self.device)
            .eval()
        )

    def detect(self, image, score_threshold: float = 0.35):
        width, height = image.size
        with self.torch.inference_mode():
            inputs = self.processor(images=image, return_tensors="pt").to(self.device, self.dtype)
            outputs = self.model(**inputs)
            results = self.processor.post_process_object_detection(
                outputs, target_sizes=[(height, width)], threshold=score_threshold
            )[0]
        detections = {key: [] for key in _DETECTION_KEYS.values()}
        for label, coords in zip(results["labels"].tolist(), results["boxes"].tolist()):
            key = _DETECTION_KEYS.get(self.model.config.id2label.get(label))
            box = _clamp(coords, width, height)
            if key and _area(box):
                detections[key].append(box)
        return detections


@dataclass
class _Region:
    xyxy: tuple
    lines: list
    bubble_box: tuple | None = None
    is_free_text: bool = False


def _line_order(line):
    points = np.asarray(line).reshape(-1, 2)
    x, y = points.min(axis=0) + points.max(axis=0)
    return -x, y


def _merged_region(box, lines, bubble, width, height):
    lines = sorted(lines, key=_line_order)
    if lines:
        points = np.concatenate([np.asarray(line).reshape(-1, 2) for line in lines])
        left, top = points.min(axis=0)
        right, bottom = points.max(axis=0)
        tight = _clamp((math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom)), width, height)
        if _area(tight):
            box = tight
    return _Region(box, lines, bubble)


def _matches_text(box, existing):
    overlap = intersection_area(box, existing)
    return (
        overlap / max(1, _area(box) + _area(existing) - overlap) >= 0.15
        or containment_ratio(box, existing) >= 0.30
        or containment_ratio(existing, box) >= 0.30
    )


def sort_manga_regions(regions, height):
    """Read rows top-to-bottom, then right-to-left within each row."""
    bands = []
    for region in sorted(regions, key=lambda item: (item.xyxy[1], item.xyxy[3])):
        _, top, _, bottom = region.xyxy
        center = (top + bottom) / 2
        candidates = []
        for i, (anchor_top, anchor_bottom, _) in enumerate(bands):
            overlap = min(bottom, anchor_bottom) - max(top, anchor_top)
            distance = abs(center - (anchor_top + anchor_bottom) / 2)
            shorter = min(bottom - top, anchor_bottom - anchor_top)
            longer = max(bottom - top, anchor_bottom - anchor_top)
            if distance <= 0.08 * height or overlap >= max(0.5 * shorter, 0.3 * longer):
                candidates.append((distance, i))
        if candidates:
            bands[min(candidates)[1]][2].append(region)
        else:
            bands.append((top, bottom, [region]))
    return [
        region
        for _, _, band in bands
        for region in sorted(band, key=lambda item: (-item.xyxy[2], item.xyxy[1]))
    ]


def group_regions_by_bubbles(ctd_regions, detections, width, height):
    bubbles = [_clamp(box, width, height) for box in detections.get("bubbles", ())]

    def parent(box):
        index = max(
            range(len(bubbles)),
            key=lambda i: (containment_ratio(box, bubbles[i]), -_area(bubbles[i])),
            default=None,
        )
        return index if index is not None and containment_ratio(box, bubbles[index]) >= 0.50 else None

    regions, by_parent = [], {}
    for region in ctd_regions:
        box = _clamp(region.xyxy, width, height)
        if not _area(box):
            continue
        index = parent(box)
        if index is None:
            regions.append(
                _Region(
                    box,
                    region.lines,
                    getattr(region, "bubble_box", None),
                    getattr(region, "is_free_text", False),
                )
            )
        else:
            by_parent.setdefault(index, []).append((box, region.lines))

    for index, parts in by_parent.items():
        boxes, lines = zip(*parts)
        bounds = tuple(bound(values) for bound, values in zip((min, min, max, max), zip(*boxes)))
        by_parent[index] = _merged_region(
            bounds,
            [line for group in lines for line in group],
            bubbles[index],
            width,
            height,
        )
        regions.append(by_parent[index])

    for kind in ("text_bubbles", "text_free"):
        for coords in detections.get(kind, ()):
            box = _clamp(coords, width, height)
            if not _area(box):
                continue
            index = parent(box) if kind == "text_bubbles" else None
            bubble = bubbles[index] if index is not None else None
            matches = [region for region in regions if _matches_text(box, region.xyxy)]
            if matches:
                existing = max(matches, key=lambda region: intersection_area(box, region.xyxy))
                if bubble is not None and existing.bubble_box is None:
                    existing.bubble_box = bubble
                    by_parent.setdefault(index, existing)
                elif kind == "text_free" and existing.bubble_box is None:
                    existing.is_free_text = True
                continue
            existing = by_parent.get(index)
            if existing is not None:
                merged = _merged_region(existing.xyxy, [*existing.lines, rect_quad(box)], bubble, width, height)
                existing.xyxy, existing.lines = merged.xyxy, merged.lines
            else:
                recovered = _Region(box, [rect_quad(box)], bubble, kind == "text_free")
                regions.append(recovered)
                if index is not None:
                    by_parent[index] = recovered
    return sort_manga_regions(regions, height)


def interjection(text):
    return bool(re.fullmatch(r"(?i:ah|oh|eh|ha|uh)[!?！？」…]+", text))


def normalize_read(value):
    score = None
    if isinstance(value, dict):
        score = value.get("confidence", value.get("rec_score", value.get("score")))
        value = value.get("text", value.get("rec_text"))
    elif isinstance(value, tuple):
        if len(value) != 2:
            return ""
        value, score = value
    if not isinstance(value, str):
        return ""
    try:
        if score is not None and not .82 <= float(score) <= 1:
            return ""
    except (TypeError, ValueError, OverflowError):
        return ""
    text = _CJK_SPACE.sub("", unicodedata.normalize("NFKC", value)).strip()
    return text if interjection(text) or re.search(r"[々ぁ-ヿ㐀-鿿]", text) else ""


def contrast_crops(crop):
    from PIL import Image
    gray = np.asarray(crop.convert("L"))
    color = np.asarray(crop.convert("RGB"))
    if np.ptp(color, axis=2).mean() < 10 and np.median(gray) >= 205:
        return
    enhanced = cv2.createCLAHE(clipLimit=2, tileGridSize=(4, 4)).apply(gray)
    for pixels in (enhanced, 255-enhanced):
        yield Image.fromarray(pixels).convert("RGB")


class HayaiOcrEngine:
    @staticmethod
    def has_weights(assets_root: Path) -> bool:
        return (Path(assets_root) / "models" / "vision" / HAYAI_WEIGHTS / "model.safetensors").is_file()

    def __init__(self, weights_dir: Path, device: str | None = None, dtype: str | None = None):
        os.environ.setdefault("HAYAI_DISABLE_COMPILE", "1")
        import torch
        from transformers import AutoConfig, AutoModel, AutoProcessor

        actual_device = resolve_device(torch, device)
        actual_dtype = resolve_dtype(torch, actual_device, dtype)
        options = {"local_files_only": True, "trust_remote_code": True}
        cfg = AutoConfig.from_pretrained(str(weights_dir), **options)
        if getattr(cfg, "vision_config", None) is None:
            cfg.vision_config = {"model_type": "siglip2_vision_model"}
        self.model = (
            AutoModel.from_pretrained(
                str(weights_dir),
                config=cfg,
                torch_dtype=actual_dtype,
                **options,
            )
            .to(actual_device)
            .eval()
        )
        try:
            self.processor = AutoProcessor.from_pretrained(str(weights_dir), **options)
        except ValueError:
            from transformers import AutoImageProcessor, PreTrainedTokenizerFast
            from transformers.dynamic_module_utils import get_class_from_dynamic_module

            tokenizer_config = json.loads((Path(weights_dir) / "tokenizer_config.json").read_text(encoding="utf-8"))
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_file=str(Path(weights_dir) / "tokenizer.json"),
                bos_token=tokenizer_config.get("bos_token"),
                eos_token=tokenizer_config.get("eos_token"),
                pad_token=tokenizer_config.get("pad_token"),
                unk_token=tokenizer_config.get("unk_token"),
            )
            image_processor = AutoImageProcessor.from_pretrained(str(weights_dir), **options)
            processor_cls = get_class_from_dynamic_module(
                "processing_hayai.HayaiProcessor",
                str(weights_dir),
                local_files_only=True,
            )
            self.processor = processor_cls(image_processor=image_processor, tokenizer=tokenizer)

    def read_batch(self, image, boxes, *, batch_size: int = 32):
        width, height = image.size
        crops = [image.crop(_clamp((x0 - 4, y0 - 4, x1 + 4, y1 + 4), width, height)) for x0, y0, x1, y1 in boxes]
        if not crops:
            return []

        def recognize(batch):
            reads = self.model.ocr(batch, self.processor, max_patches="auto",
                                   batch_size=max(1, batch_size), escalate=False, max_new_tokens=128)
            if isinstance(reads, (str, dict)) or (isinstance(reads, tuple) and len(batch) == 1):
                reads = [reads]
            if len(reads) != len(batch):
                raise RuntimeError("Hayai returned a different number of reads than requested crops")
            return [normalize_read(value) for value in reads]

        results = recognize(crops)
        retries = {i: iter(contrast_crops(crop)) for i, crop in enumerate(crops) if not results[i]}
        for _ in range(2):
            batch = {i: variant for i, variants in retries.items()
                     if not results[i] and (variant := next(variants, None)) is not None}
            if not batch:
                break
            for i, value in zip(batch, recognize(list(batch.values()))):
                results[i] = value
        return results
