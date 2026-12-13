"""Contour-aware lettering using SIL OFL fonts (with optional local custom font override)."""

from __future__ import annotations

from functools import lru_cache
from itertools import groupby
import math
import os
from pathlib import Path
import re
import unicodedata

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont, ImageOps

from app.runtime import ROOT
from app.vision.cg import chromatic, contrast, palette
from app.vision.bubble_geometry import REFERENCE_SIZE, intersection_area, pixel_box, regions

JAPANESE = re.compile(r"[\u3005\u303b\u3040-\u30ff\u31f0-\u31ff\u3400-\u9fff\uf900-\ufaff\uff66-\uff9f\U00020000-\U000323af]")

DEFAULT_DIALOGUE_FONT = "PatrickHand-Regular.ttf"
SECONDARY_DIALOGUE_FONT = "BeVietnamPro-Medium.ttf"
SYMBOL_FALLBACK = "MPLUSRounded1c-Bold.ttf"
SFX_DISPLAY_FONT = "Bangers.ttf"
SFX_NOTE_FONT = "PatrickHand-Regular.ttf"

PROFILES = {
    "heading": SECONDARY_DIALOGUE_FONT,
    "ui_label": "Nunito.ttf",
    "whisper": DEFAULT_DIALOGUE_FONT,
    "shout": SFX_DISPLAY_FONT,
    "handwriting": DEFAULT_DIALOGUE_FONT,
    "narration": "Nunito.ttf",
    "dialogue": DEFAULT_DIALOGUE_FONT,
    "sfx": SFX_DISPLAY_FONT,
}
OPTIONAL_FONTS = (SECONDARY_DIALOGUE_FONT, "Nunito.ttf", DEFAULT_DIALOGUE_FONT, SYMBOL_FALLBACK)

MIN_SIZE, MAX_SIZE = 12, 34
BODY_MIN, BODY_TARGET = 18, 42
BODY_COMFORT_SIZE = 28
LINE_HEIGHT = 1.15
PADDING = 0.06
INK = "#111111"
HALO_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))


def active_dialogue_font(root: Path | None = None, *, target_lang: str = "en") -> str:
    """Resolve dialogue font: env override -> custom-dialogue.ttf -> script-matched OFL default."""
    fonts_dir = (Path(root) if root else ROOT) / "fonts"
    env_font = os.environ.get("EVERYWEEB_DIALOGUE_FONT", "").strip()
    if env_font and (fonts_dir / env_font).is_file():
        return env_font
    if target_lang == "ru":
        candidates = ("custom-dialogue.ttf", "Nunito.ttf", SYMBOL_FALLBACK, DEFAULT_DIALOGUE_FONT)
    else:
        candidates = ("custom-dialogue.ttf", DEFAULT_DIALOGUE_FONT, SECONDARY_DIALOGUE_FONT, "Nunito.ttf")
    for candidate in candidates:
        if (fonts_dir / candidate).is_file():
            return candidate
    return "Nunito.ttf" if target_lang == "ru" else DEFAULT_DIALOGUE_FONT


def _font_path(file: str) -> Path:
    fonts_dir = ROOT / "fonts"
    candidate = fonts_dir / file
    if candidate.is_file():
        return candidate
    for fallback in (DEFAULT_DIALOGUE_FONT, SECONDARY_DIALOGUE_FONT, "Nunito.ttf", SYMBOL_FALLBACK):
        alt = fonts_dir / fallback
        if alt.is_file():
            return alt
    return candidate


@lru_cache(maxsize=None)
def coverage(file: str) -> frozenset[int]:
    with TTFont(_font_path(file)) as font:
        return frozenset(font.getBestCmap())


@lru_cache(maxsize=256)
def face(file: str, size: int):
    return ImageFont.truetype(str(_font_path(file)), size)


class LetteringFace:
    def __init__(self, family: str, size: int):
        self.primary = face(family, size)
        self.fallback = face(SYMBOL_FALLBACK, size)
        self.codepoints = coverage(family)

    def segments(self, text: str):
        cursor = 0
        for primary, characters in groupby(text, key=lambda char: ord(char) in self.codepoints):
            segment = "".join(characters)
            font = self.primary if primary else self.fallback
            yield cursor, segment, font
            cursor += font.getlength(segment)

    def getbbox(self, text: str, anchor: str, stroke_width: int):
        measured = []
        for advance, segment, font in self.segments(text):
            left, top, right, bottom = font.getbbox(segment, anchor=anchor, stroke_width=stroke_width)
            measured.append((math.floor(left + advance), top, math.ceil(right + advance), bottom))
        return (
            min(b[0] for b in measured),
            min(b[1] for b in measured),
            max(b[2] for b in measured),
            max(b[3] for b in measured),
        )

    def draw(self, draw, position, text: str, fill, stroke: int = 0):
        x, y = position
        for advance, segment, font in self.segments(text):
            draw.text((x + advance, y), segment, fill=fill, font=font, anchor="ls", stroke_width=stroke, stroke_fill=fill)


def font_for(text: str, style: str = "dialogue", *, family: str | None = None) -> str | None:
    main = family or active_dialogue_font()
    codepoints = {ord(char) for char in text if not char.isspace()}
    preferred = main if style == "dialogue" else PROFILES.get(style, main)
    if main in {"custom-dialogue.ttf", os.getenv("EVERYWEEB_DIALOGUE_FONT", "").strip()} and style != "sfx":
        preferred = main
    for name in dict.fromkeys((preferred, main, *OPTIONAL_FONTS)):
        if (ROOT / "fonts" / name).is_file() and codepoints <= coverage(name) | coverage(SYMBOL_FALLBACK):
            return name
    return None


def apply_style(layout, bubble, surface):
    layout["ink"] = INK
    if surface in {"white_box", "white_bubble"}:
        if not chromatic(bubble):
            return
        if not bubble.get("bg_color") or min(bubble["bg_color"]) < 225:
            bubble = dict(bubble, bg_color=[255]*3)
    elif not bubble.get("bg_color"):
        return
    ink, halo = palette(bubble, bubble.get("region_class", "dialogue"))
    if not layout["stroke_px"] and contrast(ink, bubble["bg_color"]) < 4.5:
        ink = list(ink)
        while max(ink) and contrast(ink, bubble["bg_color"]) < 4.5:
            ink = [int(c * .9) for c in ink]
        if contrast(ink, bubble["bg_color"]) < 4.5:
            ink = [255]*3
    layout["ink"] = tuple(ink)
    if surface not in {"white_box", "white_bubble"}:
        for key in ("fill_type", "fill_colors", "stroke_layers", "shadow_offset", "shadow_color",
                    "glow_radius", "glow_color", "rotation_deg", "slant_deg"):
            if key in bubble:
                layout[key] = bubble[key]
        layout["bg_color"] = bubble["bg_color"]
    if halo and layout["stroke_px"]:
        layout["outline"] = tuple(halo)


def paint_layout(image, draw, layout):
    boxes = layout["ink_boxes"]
    snapshots = [(box, image.crop(box)) for box in boxes]
    try:
        for (line, x, y), box in zip(layout["runs"], boxes, strict=True):
            paint_line(image, draw, line, x, y, box, layout)
    except Exception:
        for box, snapshot in snapshots:
            image.paste(snapshot, box)
        return False
    return True


def caption(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(
        str.maketrans(
            {
                "〜": "~",
                "。": ".",
                "、": ",",
                "「": "“",
                "」": "”",
                "『": "“",
                "』": "”",
                "☉": "○",
            }
        )
    )


def wrapped(text: str, font, width: float, stroke: int) -> list[str]:
    lines = []
    line = ""
    for word in text.split():
        proposal = f"{line} {word}" if line else word
        a, _, b, _ = font.getbbox(proposal, anchor="ls", stroke_width=stroke)
        if b - a <= width:
            line = proposal
        else:
            a, _, b, _ = font.getbbox(word, anchor="ls", stroke_width=stroke)
            if b - a > width:
                return []
            if line:
                lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def ink_bounds(font, line: str, halo: bool, raster_scale: int, horizontal_scale: float):
    bounds = font.getbbox(line, anchor="ls", stroke_width=0)
    pad = 3 if halo else 0
    return tuple(
        math.floor(value * (horizontal_scale if index % 2 == 0 else 1) / raster_scale) - pad
        if index < 2
        else math.ceil(value * (horizontal_scale if index % 2 == 0 else 1) / raster_scale) + pad
        for index, value in enumerate(bounds)
    )


def inset(rect):
    x0, y0, x1, y1 = rect
    dx = math.ceil((x1 - x0) * PADDING)
    dy = math.ceil((y1 - y0) * PADDING)
    return x0 + dx, y0 + dy, x1 - dx, y1 - dy


def fit(
    text: str,
    family: str,
    rect,
    canvas_scale: float,
    halo: bool = False,
    align: str = "center",
    horizontal_scale: float = 1.0,
    min_size: int = MIN_SIZE,
    max_size: int = MAX_SIZE,
):
    x0, y0, x1, y1 = inset(rect)
    width, height = x1 - x0, y1 - y0

    def at_size(logical):
        size = round(logical * canvas_scale)
        raster_scale = 2 if halo or horizontal_scale != 1 else 1
        font = LetteringFace(family, size * raster_scale)
        usable = width - 6 if halo else width
        lines = wrapped(text, font, usable * raster_scale / horizontal_scale, 0)
        if not lines:
            return None
        step = round(size * LINE_HEIGHT)
        extents = [ink_bounds(font, line, halo, raster_scale, horizontal_scale) for line in lines]
        top = min(i * step + bounds[1] for i, bounds in enumerate(extents))
        bottom = max(i * step + bounds[3] for i, bounds in enumerate(extents))
        if bottom - top > height:
            return None
        baseline = (y0 + y1 - bottom - top) // 2
        runs, ink_boxes = [], []
        for i, (line, bounds) in enumerate(zip(lines, extents)):
            left, upper, right, lower = bounds
            x = x0 - left if align == "left" else (x0 + x1 - right - left) // 2
            y = baseline + i * step
            box = (x + left, y + upper, x + right, y + lower)
            if not (x0 <= box[0] <= box[2] <= x1 and y0 <= box[1] <= box[3] <= y1):
                return None
            ink_boxes.append(box)
            runs.append((line, x, y))
        return {
            "logical_font_px": logical,
            "font_px": size,
            "font": family,
            "safe_box": (x0, y0, x1, y1),
            "ink_boxes": ink_boxes,
            "runs": runs,
            "raster_scale": raster_scale,
            "horizontal_scale": horizontal_scale,
            "stroke_px": 2.5 if halo else 0.0,
        }

    low, high = min_size, max_size
    best = None
    while low <= high:
        middle = (low + high) // 2
        candidate = at_size(middle)
        if candidate:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    return best


def clear_art_rectangles(rect, occupied):
    x0, y0, x1, y1 = rect
    alternatives = set()
    for left, top, right, bottom in occupied:
        if not intersection_area(rect, (left, top, right, bottom)):
            continue
        alternatives.update(((x0, y0, left - 2, y1), (right + 2, y0, x1, y1), (x0, y0, x1, top - 2), (x0, bottom + 2, x1, y1)))
    return sorted(box for box in alternatives if box[2] - box[0] >= 12 and box[3] - box[1] >= 12)


def layered_tile(ink, style, fill, outline, stroke):
    """Composite a padded glyph alpha mask, then transform the complete tile."""
    if min(ink.size) <= 0 or ink.getbbox() is None:
        return Image.new("RGBA", (1, 1))
    radius = min(12, int(style.get("glow_radius", 0)))
    offset = style.get("shadow_offset") or (0, 0)
    rings = style.get("stroke_layers") or []
    if not rings and stroke:
        rings = [dict(color=outline, width_px=stroke)]
    widths = np.cumsum([max(1, min(8, round(layer["width_px"]))) for layer in rings])
    pad = int(3*radius+max(map(abs, offset))+(widths[-1] if len(widths) else 0)+2)
    ink = ImageOps.expand(ink, pad)
    tile = Image.new("RGBA", ink.size)

    def add(color, alpha, shift=(0, 0)):
        layer = Image.new("RGBA", ink.size, color if isinstance(color, str) else tuple(color))
        layer.putalpha(alpha)
        tile.alpha_composite(layer, dest=tuple(map(int, shift)))

    masks = [Image.fromarray(cv2.dilate(np.asarray(ink), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2*int(w)+1,)*2))) for w in widths]
    outer = masks[-1] if masks else ink
    if radius and style.get("glow_color"):
        from PIL import ImageFilter
        add(style["glow_color"], outer.filter(ImageFilter.GaussianBlur(radius)))
    if style.get("shadow_color"):
        add(style["shadow_color"], outer, offset)
    stops = style.get("fill_colors") if style.get("fill_type") == "linear_gradient" else None
    bg = style.get("bg_color")
    if bg and min(contrast(c, bg) for c in (stops or [fill])) < 4.5:
        if not rings:
            stops = None
        elif contrast(rings[-1]["color"], bg) < 4.5:
            best = max(([0]*3, [255]*3), key=lambda c: contrast(c, bg))
            rings = [*rings[:-1], dict(rings[-1], color=best)]
    for ring, mask in reversed(list(zip(rings, masks))):
        add(ring["color"], mask)
    if stops and len(stops) == 2:
        _, top, _, bottom = ink.getbbox()
        ramp = np.linspace(stops[0], stops[1], bottom-top).astype(np.uint8)
        gradient = Image.fromarray(ramp[:, None]).resize((ink.width, bottom-top))
        gradient.putalpha(ink.crop((0, top, ink.width, bottom)))
        tile.alpha_composite(gradient, (0, top))
    else:
        add(fill, ink)
    shear = math.tan(math.radians(np.clip(style.get("slant_deg", 0), -25, 25)))
    if abs(shear) > .04:
        extra = math.ceil(abs(shear)*tile.height)
        tile = tile.transform((tile.width+extra, tile.height), Image.Transform.AFFINE,
                              (1, shear, -extra if shear > 0 else 0, 0, 1, 0), Image.Resampling.BICUBIC)
    if style.get("rotation_deg"):
        tile = tile.rotate(-style["rotation_deg"], expand=True, resample=Image.Resampling.BICUBIC)
    bounds = tile.getbbox()
    return tile.crop(bounds) if bounds else Image.new("RGBA", (1, 1))


def paint_line(image, draw, line, x, y, box, layout):
    if not line.strip() or not box or box[2] <= box[0] or box[3] <= box[1]:
        return
    scale = layout["raster_scale"]
    font = LetteringFace(layout["font"], layout["font_px"] * scale)
    if (layout.get("stroke_layers") or layout.get("shadow_offset") or layout.get("glow_radius")
            or layout.get("fill_type") == "linear_gradient" or abs(layout.get("rotation_deg", 0)) >= 5
            or abs(layout.get("slant_deg", 0)) >= 5):
        bbox = font.getbbox(line, anchor="ls", stroke_width=0)
        if not bbox:
            return
        a, b, r, d = bbox
        if r <= a or d <= b:
            return
        ink = Image.new("L", (r-a, d-b))
        font.draw(ImageDraw.Draw(ink), (-a, -b), line, 255)
        ink = ink.resize((max(1, round(ink.width*layout["horizontal_scale"]/scale)),
                          max(1, round(ink.height/scale))), Image.Resampling.LANCZOS)
        tile = layered_tile(ink, layout, layout["ink"], layout.get("outline", (255,)*3), layout["stroke_px"])
        x0, y0, x1, y1 = box
        tile.thumbnail((x1-x0, y1-y0), Image.Resampling.LANCZOS)
        image.paste(tile, ((x0+x1-tile.width)//2, (y0+y1-tile.height)//2), tile.getchannel("A"))
        return
    if scale == 1:
        font.draw(draw, (x, y), line, layout["ink"])
        return
    x0, y0, x1, y1 = box
    size = x1 - x0, y1 - y0
    patch_size = size[0] * scale, size[1] * scale
    ratio = layout["horizontal_scale"]
    origin = (x-x0) * scale / ratio, (y-y0) * scale
    ink = Image.new("L", (math.ceil(patch_size[0] / ratio), patch_size[1]))
    font.draw(ImageDraw.Draw(ink), origin, line, 255)
    if ratio != 1:
        ink = ink.resize(patch_size, Image.Resampling.LANCZOS)
    if layout["stroke_px"]:
        halo = Image.fromarray(cv2.dilate(np.asarray(ink), HALO_KERNEL))
        image.paste(layout.get("outline", "#FFFFFF"), box, halo.resize(size, Image.Resampling.LANCZOS))
    image.paste(layout["ink"], box, ink.resize(size, Image.Resampling.LANCZOS))


def letter_page(image, bubbles, clean_plate: bool = False, protected=(), unreadable=()):
    draw = ImageDraw.Draw(image)
    occupied = list(protected)
    canvas_scale = max(1.0, max(image.size) / REFERENCE_SIZE)
    chinese = any(item.get("ocr") == "ocr48px_zh" for item in bubbles)
    for kind, rectangles, items in regions(
        image,
        bubbles,
        clean_ocr=not clean_plate,
        bubble_interior=True,
        expand_shared=chinese,
    ):
        if kind == "clean":
            x0, y0, x1, y1 = rectangles
            if x1 > x0 and y1 > y0:
                mask = Image.fromarray(items).resize((x1 - x0, y1 - y0), Image.Resampling.NEAREST)
                image.paste("white", rectangles, mask)
            continue
        for item in items:
            item.pop("render_warning", None)
        text = caption(" ".join(item["text"] for item in items))
        style = "narration" if kind == "white_box" else "dialogue"
        style = items[0].get("region_class", style)
        if kind in {"artwork", "colored_bubble"}:
            style = items[0].get("font_family") or style
        family = font_for(text, style)
        align = "left" if kind == "white_box" else "center"
        invalid = not text.strip() or bool(JAPANESE.search(text))
        layout, score = None, -math.inf
        rectangle = rectangles[0] if rectangles else pixel_box(items[0], image.size)
        if not invalid and family:
            if rectangles:
                rectangles = rectangles + clear_art_rectangles(rectangle, occupied)
            original = pixel_box(items[0], image.size)

            def preference(box):
                return (box[0] + box[2] - original[0] - original[2]) ** 2 + (
                    box[1] + box[3] - original[1] - original[3]
                ) ** 2

            rectangles.sort(key=preference)
            for ratio in (1.0, 0.95, 0.9):
                for candidate in rectangles:
                    found = fit(
                        text,
                        family,
                        candidate,
                        canvas_scale,
                        kind in {"artwork", "colored_bubble"},
                        align,
                        ratio,
                        BODY_MIN,
                        BODY_TARGET,
                    )
                    if not found or any(
                        intersection_area(mark, prior) for mark in found["ink_boxes"] for prior in occupied
                    ):
                        continue
                    line_count = len(found["runs"])
                    single_words = sum(len(line.split()) == 1 for line, _, _ in found["runs"])
                    quality = found["logical_font_px"] - 0.45 * line_count - 0.45 * single_words - 12 * (1 - ratio)
                    if quality > score:
                        layout, rectangle, score = found, candidate, quality
                    if found["logical_font_px"] == BODY_TARGET and line_count == 1:
                        break
                if layout and (kind == "artwork" or layout["logical_font_px"] >= BODY_COMFORT_SIZE):
                    break
        item_ids = [item["id"] for item in items]
        if not layout:
            warning = "invalid translation" if invalid else "font missing glyphs" if not family else "text did not fit"
            for item in items:
                item["render_warning"] = warning
                item["layout"] = {"rendered": False, "container": kind, "box": rectangle, "group": item_ids}
            continue
        apply_style(layout, items[0], kind)
        if not paint_layout(image, draw, layout):
            for item in items:
                item["render_warning"] = "paint failed"
                item["layout"] = {"rendered": False, "container": kind, "box": rectangle}
            continue
        occupied.extend(layout["ink_boxes"])
        for item in items:
            item["layout"] = {
                **layout,
                "container": kind,
                "box": rectangle,
                "group": item_ids,
                "font_role": style,
                "rendered": True,
                "aligned": align,
                "contained": True,
            }
