"""Responsive English diamond lettering, fallback fitting, and SFW sound-effect rendering."""

from functools import lru_cache
import math
import re
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.lettering import typeset_vi as typeset
from app.vision.bubble_geometry import intersection_area, pixel_box

SFX_MODES = ("replace", "note", "keep")
RING_THRESHOLD = 14.0
KANA = re.compile(r"[\u3041-\u3096\u30a1-\u30fa]")
HAN = re.compile(r"[\u3400-\u9fff]")
KATAKANA = re.compile(r"[\u30a1-\u30faー]")
HIRAGANA = re.compile(r"[\u3041-\u3096]+")
SENTENCE_CUE = re.compile(r"(?:して|する|しろ|ない|です|ます|だよ|だね|くれ|って|から|けど)$")
SPOKEN_WORDS = {
    "なに", "だれ", "どこ", "いつ", "いや", "はい", "おい", "やめて", "ええ", "うん",
    "こんにちは", "ありがとう", "ごめん", "すみません", "さようなら",
}
_TRAILING_SFX = "….・〜～~ー!?っッ"
_TO_HIRAGANA = str.maketrans({code: code - 0x60 for code in range(0x30A1, 0x30F7)})

LIVE_SFX_VI = {
    "どよっ": "Rầm rì",
    "ザッ": "Xoạt",
    "びしーっ": "Vút",
    "びしっ": "Vút",
    "くるっ": "Xoay phắt",
    "ボロッ": "Lã chã",
    "にやぁ": "Cười nhếch",
    "にやっ": "Cười nhếch",
    "ドキーッ": "Thịch!",
    "どきっ": "Thịch!",
    "どきどき": "Thình thịch",
    "さっ": "Vèo",
    "はっ": "Hả!",
    "ごくり": "Ực...",
    "すたすた": "Thoăn thoắt",
    "あはは": "A ha ha~",
}

EN_SFX = {
    "ドン": "BOOM", "ドーン": "KABOOM", "ドカン": "BOOM!", "ドゴン": "BOOM",
    "ドガッ": "THUD", "バン": "BANG", "バーン": "BAM!", "バタン": "SLAM",
    "バタッ": "THUD", "パタン": "CLACK", "パタッ": "FLOP", "パン": "POP",
    "パチン": "SNAP", "パチパチ": "CRACKLE", "パチッ": "SNAP",
    "ピシッ": "CRACK", "バシッ": "SLAP", "ペシッ": "SMACK", "ボカッ": "WHACK",
    "ボコッ": "WHUMP", "ズドン": "THOOM", "コンコン": "KNOCK KNOCK", "ガチャ": "CLACK",
    "カチッ": "CLICK", "ガチャン": "CRASH",
    "シュッ": "WHOOSH", "サッ": "SWISH", "さっ": "SWISH", "スッ": "SLIP",
    "スタスタ": "STOMP STOMP", "すたすた": "STOMP STOMP", "ドタドタ": "THUD THUD",
    "ザッ": "WHOOSH", "どよっ": "MURMUR", "びしーっ": "POINT!", "びしっ": "POINT!",
    "くるっ": "SPIN", "ボロッ": "DRIP",
    "ゴクリ": "GULP...", "ごくり": "GULP...", "ゴクッ": "GULP...",
    "ドキッ": "THUMP!", "ドキーッ": "THUMP!", "どきっ": "THUMP!", "ドクン": "THUMP!",
    "ドキドキ": "BA-DUMP", "どきどき": "BA-DUMP", "バクバク": "BA-DUMP",
    "ビクッ": "FLINCH!", "ピクッ": "TWITCH", "ハッ": "GASP!", "はっ": "GASP!",
    "ぎゅっ": "GRIP", "ギュッ": "GRIP",
    "にやぁ": "SMIRK~", "ニヤッ": "SMIRK~", "にやっ": "SMIRK~", "ニコッ": "SMILE",
    "あはは": "HAHA~", "クスクス": "GIGGLE",
    "シーン": "SILENCE", "ザワザワ": "BUZZ", "ヒソヒソ": "WHISPER", "ゾクッ": "SHIVER",
    "キラキラ": "SPARKLE", "チラッ": "GLANCE", "ジーッ": "STARE", "ムカッ": "IRRITATED",
    "ガーン": "SHOCK!", "ポカーン": "BLANK",
}

FALLBACK_WARNINGS = ("text did not fit", "font missing glyphs")
_PUNCTUATION = str.maketrans({
    "«": '"', "»": '"', "—": "-", "–": "-", "…": "...", "〜": "~", "～": "~",
    "。": ".", "、": ",", "「": '"', "」": '"', "『": '"', "』": '"',
})
_SHORT_ORPHANS = frozenset(("I", "A", "TO", "IT", "OF", "IN", "ME", "NO"))


def normalize_sfx(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split())


def _sfx_alias(text: str) -> str:
    return text.rstrip(_TRAILING_SFX).translate(_TO_HIRAGANA)


def _build_sfx_map(entries: dict[str, str]) -> dict[str, str]:
    terms = {normalize_sfx(key): value for key, value in entries.items()}
    aliases = {alias: value for key, value in terms.items() if (alias := _sfx_alias(key))}
    return {**aliases, **terms}


def build_sfx_map(rules: dict[str, str]) -> dict[str, str]:
    return _build_sfx_map({**rules, **LIVE_SFX_VI})


def build_en_sfx_map() -> dict[str, str]:
    return _build_sfx_map(EN_SFX)


def lookup_sfx(source: str, sfx_map: dict[str, str]) -> str | None:
    key = normalize_sfx(source)
    return sfx_map.get(key) or sfx_map.get(_sfx_alias(key))


def _spoken(kana: str) -> bool:
    return kana in SPOKEN_WORDS or bool(SENTENCE_CUE.search(kana))


def short_sfx(text: str) -> bool:
    text = normalize_sfx(text)
    kana = "".join(KANA.findall(text)).translate(_TO_HIRAGANA)
    return (
        bool(kana)
        and 0 < len(text) <= 4
        and "。" not in text
        and not _spoken(kana)
        and all(KATAKANA.fullmatch(char) or unicodedata.category(char)[0] in "PS" for char in text)
    )


def is_sfx_candidate(source: str, sfx_map: dict[str, str], ring_std: float = RING_THRESHOLD) -> bool:
    text = normalize_sfx(source)
    if ring_std < RING_THRESHOLD or not (KANA.search(text) or HAN.search(text)):
        return False
    if lookup_sfx(text, sfx_map):
        return True
    kana = "".join(char for char in text if unicodedata.category(char)[0] not in "PS")
    letters = kana.replace("ー", "")
    if HAN.search(text) or _spoken(letters.translate(_TO_HIRAGANA)):
        return False
    if 1 <= len(kana) <= 8 and all(KATAKANA.fullmatch(char) for char in kana):
        return True
    if not HIRAGANA.fullmatch(letters):
        return False

    elongation = "ー〜～~"
    hira = "".join(char for char in text if char in elongation or unicodedata.category(char)[0] not in "PS")
    size = len(hira)
    half = size // 2
    return 1 <= size <= 8 and (
        (size <= 5 and hira.endswith("っ"))
        or (size >= 4 and size % 2 == 0 and hira[:half] == hira[half:])
        or (size >= 3 and len(set(hira)) == 1)
        or (size <= 5 and any(char in elongation for char in hira))
    )


def sanitize_for_lettering(text: str, primary_font: str, fallback_font: str) -> str:
    covered = typeset.coverage(primary_font) | typeset.coverage(fallback_font)
    normalized = unicodedata.normalize("NFKC", text).translate(_PUNCTUATION)
    return "".join(char for char in normalized if char.isspace() or ord(char) in covered)


def _overlaps(box, blocked) -> bool:
    return any(intersection_area(box, other) for other in blocked)


def format_english_dialogue(text: str) -> str:
    text = text.strip()
    if not text or text.isupper() or any(
        unicodedata.name(char, "").startswith(("MATHEMATICAL ", "LATIN LETTER SMALL CAPITAL "))
        for char in text
    ):
        return text
    return text.upper()


def _page_baseline(size) -> int:
    return max(15, min(36, round(max(size) * 0.0185)))


def _row_span(row, center):
    edges = np.flatnonzero(np.diff(np.pad(row, 1)))
    if not edges.size:
        return 0, 0
    return max(zip(edges[::2], edges[1::2]), key=lambda span: (span[0] <= center <= span[1], span[1] - span[0]))


def _diamond_wrap(text, font, family, rect, bubble_mask, stroke, ratio):
    words = text.split()
    if not words:
        return None
    x0, y0, x1, y1 = rect
    width, height = x1 - x0, y1 - y0
    center = width // 2
    scale = 2 if stroke or ratio != 1 else 1
    size = getattr(font, "primary", font).size // scale
    step = round(size * typeset.LINE_HEIGHT)
    _, upper, _, lower = typeset.ink_bounds(font, text, stroke, scale, ratio)
    line_height = lower - upper
    best = None

    @lru_cache(maxsize=None)
    def measure(start, end):
        line = " ".join(words[start:end])
        return line, typeset.ink_bounds(font, line, stroke, scale, ratio)

    _, bounds = measure(0, len(words))
    total_width = bounds[2] - bounds[0]
    max_lines = min(len(words), 1 + (height - line_height) // step)
    for count in range(1, max_lines + 1):
        top = (height - line_height - (count - 1) * step) // 2
        rows = [
            _row_span(bubble_mask[y:y + line_height].all(axis=0), center) if bubble_mask is not None else (0, width)
            for y in range(top, top + count * step, step)
        ]
        if any(left == right for left, right in rows):
            continue
        profile = [1.0 - 0.25 * abs(2 * i - count + 1) / max(1, count - 1) for i in range(count)]
        typical_width = total_width / sum(profile)
        states = {0: (False, 0.0, [])}
        for i, (left, right) in enumerate(rows):
            remaining = count - i - 1
            target = min(right - left, typical_width * profile[i])
            next_states = {}
            for start, (_, cost, lines) in states.items():
                ends = range(start + 1, len(words) - remaining + 1) if remaining else (len(words),)
                for end in ends:
                    line, (a, b, c, d) = measure(start, end)
                    span = c - a
                    if span > right - left:
                        break
                    orphan = (
                        count > 1
                        and remaining == 0
                        and end == start + 1
                        and re.sub(r"^\W+|\W+$", "", line).upper() in _SHORT_ORPHANS
                    )
                    quality = cost + ((span - target) / max(1, typical_width)) ** 2
                    if end not in next_states or (orphan, quality) < next_states[end][:2]:
                        ink_left = max(left, min(right - span, center - span // 2))
                        x, y = x0 + ink_left - a, y0 + top + i * step - upper
                        ink = (x + a, y + b, x + c, y + d)
                        next_states[end] = (orphan, quality, [*lines, ((line, x, y), ink)])
            states = next_states
            if not states:
                break
        if len(words) in states:
            orphan, cost, lines = states[len(words)]
            if count == 1 and len(words) >= 2 and height >= width * 1.25 and total_width > width * 0.68:
                cost += 0.18
            score = (orphan, cost / count + 0.045 * (count - 1))
            if best is None or score < best[0]:
                best = score, lines
            if score == (False, 0.0):
                break
    if best is None:
        return None
    score, lines = best
    runs, boxes = zip(*lines)
    return {
        "runs": runs,
        "ink_boxes": boxes,
        "font": family,
        "font_px": size,
        "raster_scale": scale,
        "horizontal_scale": ratio,
        "stroke_px": 2.5 if stroke else 0.0,
        "orphan": score[0],
    }


def _detected_interior(plate, bounds, anchor):
    x0, y0, x1, y1 = bounds
    a, b, c, d = max(x0, anchor[0]), max(y0, anchor[1]), min(x1, anchor[2]), min(y1, anchor[3])
    if a >= c or b >= d:
        return None
    crop = plate[y0:y1, x0:x1]
    seed = np.s_[b - y0:d - y0, a - x0:c - x0]
    pixels = crop[seed]
    color = np.median(pixels.reshape(-1, 3), axis=0)
    flat = (np.abs(crop - color).max(axis=2) <= 26).astype(np.uint8)
    count, labels = cv2.connectedComponents(flat, connectivity=8)
    votes = np.bincount(labels[seed].ravel(), minlength=count)
    votes[0] = 0
    identity = int(votes.argmax())
    if not identity or votes[identity] < 0.45 * flat[seed].size:
        return None
    contours, _ = cv2.findContours((labels == identity).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(flat)
    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    return cv2.erode(
        filled,
        np.ones((7, 7), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)


def _english_surface(plate, bubble, kind, rectangles, size, blocked):
    anchor = pixel_box(bubble, size)
    bounds = bubble.get("bubble_box")
    mask = _detected_interior(plate, bounds, anchor) if bounds else None
    if bounds and (mask is None or mask.mean() < 0.35):
        x0, y0, x1, y1 = bounds
        width, height = x1 - x0, y1 - y0
        ellipse = np.zeros((height, width), dtype=np.uint8)
        cv2.ellipse(
            ellipse,
            (width // 2, height // 2),
            (round(0.44 * width), round(0.44 * height)),
            0,
            0,
            360,
            255,
            -1,
        )
        mask = ellipse.astype(bool)
        kind = "colored_bubble"
    elif mask is not None:
        if kind == "artwork":
            x0, y0, x1, y1 = anchor
            kind = "white_bubble" if np.median(plate[y0:y1, x0:x1]) >= 235 else "colored_bubble"
    elif kind == "artwork":
        bounds = _expand_uniform(plate, anchor, blocked)
        bx0, by0, bx1, by1 = bounds
        bw, bh = bx1 - bx0, by1 - by0
        if bh >= 2.2 * bw and bw < round(size[0] * 0.14):
            target_w = min(round(bw * 2.0), round(size[0] * 0.24))
            cx = (bx0 + bx1) // 2
            bx0 = max(6, min(size[0] - 6 - target_w, cx - target_w // 2))
            bx1 = min(size[0] - 6, bx0 + target_w)
            bounds = (bx0, by0, bx1, by1)
        mask = np.ones((bounds[3] - bounds[1], bounds[2] - bounds[0]), dtype=bool)
    else:
        rectangles = rectangles or [anchor]
        bounds = tuple(bound(values) for bound, values in zip((min, min, max, max), zip(*rectangles)))
        x0, y0, x1, y1 = bounds
        mask = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        for a, b, c, d in rectangles:
            mask[b - y0:d - y0, a - x0:c - x0] = True

    x0, y0, x1, y1 = bounds
    pad_edge = 8
    cx0, cy0 = max(pad_edge, x0), max(pad_edge, y0)
    cx1, cy1 = min(size[0] - pad_edge, x1), min(size[1] - pad_edge, y1)
    if cx1 > cx0 + 8 and cy1 > cy0 + 8 and (cx0, cy0, cx1, cy1) != (x0, y0, x1, y1):
        mask = mask[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        x0, y0, x1, y1 = bounds = (cx0, cy0, cx1, cy1)
    for a, b, c, d in blocked:
        left, top, right, bottom = max(x0, a), max(y0, b), min(x1, c), min(y1, d)
        if left < right and top < bottom:
            mask[top - y0:bottom - y0, left - x0:right - x0] = False
    rect = typeset.inset(bounds)
    left, top, right, bottom = rect
    mask = mask[top - y0:bottom - y0, left - x0:right - x0]
    return kind, rect, mask


def _fit_english(text, family, rect, mask, stroke, baseline, solid):
    if not mask.size or not mask.any():
        return None
    height, width = mask.shape
    high = baseline
    strong_shout = "!!" in text or text == "!"
    if solid and width >= 4.5 * baseline and height >= 4.5 * baseline:
        boost = 1.25
        if "!" in text:
            boost = 1.50 if strong_shout else 1.35
        high = round(baseline * boost)
    elif solid and width >= 4 * baseline and height >= 3.5 * baseline and re.search(r"![!?…\"'”’]*$", text):
        high = round(baseline * (1.45 if strong_shout else 1.25))
    high = min(46, high)
    orphan = None
    ratios = (1.0, 0.92, 0.85)
    for size in range(high, 8, -1):
        for ratio in ratios:
            font = typeset.LetteringFace(family, size * (2 if stroke or ratio != 1 else 1))
            layout = _diamond_wrap(text, font, family, rect, mask, stroke, ratio)
            if layout is not None:
                if not layout["orphan"]:
                    return layout
                if orphan is None:
                    orphan = layout
    if orphan:
        return orphan
    usable = max(right - left for left, right in (_row_span(row, -1) for row in mask))
    ratio = ratios[-1]
    split = _hyphenate(text, family, rect, 9, ratio, stroke, width=usable)
    if split != text:
        font = typeset.LetteringFace(family, 18)
        return _diamond_wrap(split, font, family, rect, mask, stroke, ratio)
    return None


def letter_english_page(image, plate, bubbles, protected=(), *, target_lang: str = "en"):
    baseline = _page_baseline(image.size)
    family = typeset.active_dialogue_font(target_lang=target_lang)
    draw = ImageDraw.Draw(image)
    occupied = list(protected)
    fallbacks = []
    for kind, rectangles, items in typeset.regions(
        image,
        bubbles,
        clean_ocr=False,
        bubble_interior=True,
        expand_shared=True,
    ):
        for bubble in items:
            surface, rect, mask = _english_surface(plate, bubble, kind, rectangles, image.size, occupied)
            text = format_english_dialogue(bubble["text"]) if target_lang == "en" else bubble["text"].strip()
            if not text or HAN.search(text) or KANA.search(text):
                bubble["render_warning"] = "invalid translation"
                continue
            text = "".join(
                char
                if char.isspace() or typeset.font_for(char, "dialogue", family=family)
                else sanitize_for_lettering(char, family, typeset.SYMBOL_FALLBACK)
                for char in text
            )
            layout = _fit_english(
                text,
                family,
                rect,
                mask,
                surface in {"artwork", "colored_bubble"},
                baseline,
                surface != "artwork",
            )
            if layout is None:
                bubble["render_warning"] = "text did not fit"
                fallbacks.append((bubble, text, surface))
                continue
            layout.update(ink=typeset.INK, rendered=True, box=rect, container=surface)
            for (line, x, y), ink in zip(layout["runs"], layout["ink_boxes"]):
                typeset.paint_line(image, draw, line, x, y, ink, layout)
            occupied.extend(layout["ink_boxes"])
            bubble["layout"] = layout
    for bubble, text, surface in fallbacks:
        neighbors = [other.get("bubble_box") or pixel_box(other, image.size) for other in bubbles if other is not bubble]
        candidate = {**bubble, "text": text, "layout": {"container": surface}}
        if fit_live_fallback(image, plate, candidate, occupied, neighbors, target_lang=target_lang):
            bubble["layout"] = candidate["layout"]
            bubble.pop("render_warning", None)


def _expand_uniform(plate, rect, blocked):
    x0, y0, x1, y1 = rect
    sample = plate[y0:y1, x0:x1]
    if not sample.size:
        return rect
    color = np.median(sample.reshape(-1, 3), axis=0)
    budget_x = min(72, max(24, x1 - x0))
    budget_y = min(72, max(24, y1 - y0))
    left, right = max(0, x0 - budget_x), min(plate.shape[1], x1 + budget_x)
    top, bottom = max(0, y0 - budget_y), min(plate.shape[0], y1 + budget_y)
    window = plate[top:bottom, left:right]
    safe = (cv2.cvtColor(window, cv2.COLOR_RGB2GRAY) >= 200) & (np.abs(window - color).max(axis=2) <= 24)
    start_x, end_x = x0 - left, x1 - left
    start_y, end_y = y0 - top, y1 - top
    if not safe[start_y:end_y, start_x:end_x].all():
        return rect
    for bx0, by0, bx1, by1 in blocked:
        if bx0 < right and bx1 > left and by0 < bottom and by1 > top:
            rows = slice(max(by0, top) - top, min(by1, bottom) - top)
            cols = slice(max(bx0, left) - left, min(bx1, right) - left)
            safe[rows, cols] = False
    while start_x > 0 and safe[start_y:end_y, start_x - 1].all():
        start_x -= 1
    while end_x < safe.shape[1] and safe[start_y:end_y, end_x].all():
        end_x += 1
    while start_y > 0 and safe[start_y - 1, start_x:end_x].all():
        start_y -= 1
    while end_y < safe.shape[0] and safe[end_y, start_x:end_x].all():
        end_y += 1
    return left + start_x, top + start_y, left + end_x, top + end_y


def _hyphenate(text, family, rect, size, ratio, halo, width=None):
    left, _, right, _ = typeset.inset(rect)
    if width is None:
        width = right - left
    scale = 2 if halo or ratio != 1 else 1
    font = typeset.LetteringFace(family, size * scale)

    def fits(word):
        a, _, b, _ = typeset.ink_bounds(font, word, halo, scale, ratio)
        return b - a <= width

    fragments = []
    for word in text.split():
        while not fits(word):
            cut = next(
                (i for i in range(len(word) - 1, 0, -1) if not unicodedata.combining(word[i]) and fits(word[:i] + "-")),
                0,
            )
            if not cut:
                return text
            fragments.append(word[:cut] + "-")
            word = word[cut:]
        fragments.append(word)
    return " ".join(fragments)


def fit_live_fallback(image, plate, bubble, occupied, protected=(), *, target_lang: str = "en"):
    family = typeset.active_dialogue_font(target_lang=target_lang)
    text = sanitize_for_lettering(bubble["text"], family, typeset.SYMBOL_FALLBACK).strip()
    if not text:
        return False
    prior = bubble.get("layout", {})
    raw_rect = prior.get("box", pixel_box(bubble, image.size))
    rect = (
        max(4, raw_rect[0]),
        max(4, raw_rect[1]),
        min(image.width - 4, raw_rect[2]),
        min(image.height - 4, raw_rect[3]),
    )
    if rect[2] <= rect[0] + 8 or rect[3] <= rect[1] + 8:
        rect = raw_rect
    blocked = [*occupied, *protected]
    expanded = _expand_uniform(plate, rect, blocked)
    clear = dict.fromkeys(typeset.clear_art_rectangles(rect, blocked) + typeset.clear_art_rectangles(expanded, blocked))
    candidates = dict.fromkeys([rect, expanded, *clear, *(_expand_uniform(plate, box, blocked) for box in clear)])
    x0, y0, x1, y1 = rect
    rect_width = x1 - x0
    sample = plate[y0:y1, x0:x1]
    white = prior.get("container") in {"white_box", "white_bubble"} or (
        prior.get("container") != "colored_bubble"
        and sample.size
        and np.median(sample) >= 235
        and np.std(sample.reshape(-1, 3), axis=0).max() < RING_THRESHOLD
    )
    align = "left" if prior.get("container") == "white_box" else "center"
    minimum = 8 if rect_width < 48 else max(9, round(10 * min(1.0, max(image.size) / typeset.REFERENCE_SIZE)))
    ratios = (1.0, 0.92, 0.85, 0.78, 0.72) if rect_width < 48 else (1.0, 0.92, 0.85, 0.78)

    def find_fit(boxes, halo, alignment):
        best = None
        for split_words in (False, True):
            for ratio in ratios:
                for box in boxes:
                    if box[2] <= box[0] or box[3] <= box[1]:
                        continue
                    caption = _hyphenate(text, family, box, minimum, ratio, halo) if split_words else text
                    layout = typeset.fit(
                        caption,
                        family,
                        box,
                        1.0,
                        halo,
                        alignment,
                        ratio,
                        minimum,
                        minimum if split_words else typeset.BODY_TARGET,
                    )
                    if not layout or any(_overlaps(mark, blocked) for mark in layout["ink_boxes"]):
                        continue
                    if best is None or layout["font_px"] > best["font_px"]:
                        best = {**layout, "box": box}
                if best and (split_words or best["font_px"] == typeset.BODY_TARGET):
                    return best
            if best:
                return best
        return None

    best = find_fit(candidates, not white, align)
    if best is None and rect_width < 48 and all(box[2] - box[0] <= 48 for box in candidates):
        width = min(image.width, 72, max(rect_width + 24, 56))
        left = max(0, min(image.width - width, (x0 + x1 - width) // 2))
        best = find_fit([(left, y0, left + width, y1)], True, "center")
    if best is None:
        return False
    draw = ImageDraw.Draw(image)
    best.update(ink=typeset.INK, rendered=True, container=prior.get("container", "artwork"))
    for (line, x, y), ink_box in zip(best["runs"], best["ink_boxes"]):
        typeset.paint_line(image, draw, line, x, y, ink_box, best)
    occupied.extend(best["ink_boxes"])
    bubble["layout"] = best
    bubble.pop("render_warning", None)
    return True


def _sfx_angle(region):
    edges = []
    for line in region.lines:
        quad = np.asarray(line, dtype=float)
        if quad.size == 8:
            a, b, c, d = quad.reshape(4, 2)
            dx, dy = (b - a) + (c - d)
            if dx or dy:
                edges.append(math.degrees(math.atan2(dy, dx)))
    if not edges:
        return 0
    angle = max(-35, min(35, float(np.median([(a + 90) % 180 - 90 for a in edges]))))
    return angle if abs(angle) >= 5 else 0


def _sfx_colors(original, raw_mask, box):
    x0, y0, x1, y1 = box
    if raw_mask is not None:
        pixels = original[y0:y1, x0:x1][raw_mask[y0:y1, x0:x1] > 0]
        if pixels.size:
            color = tuple(map(int, np.median(pixels, axis=0)))
            if np.dot(color, (0.299, 0.587, 0.114)) >= 128:
                return "#FFFFFF", typeset.INK
            return color, "#FFFFFF"
    return typeset.INK, "#FFFFFF"


def _sfx_tile(text, family, size, stroke, colors, width, height, angle):
    face = typeset.LetteringFace(family, size)
    lines = typeset.wrapped(text, face, width, stroke)
    if not lines:
        return None
    extents = [face.getbbox(line, anchor="ls", stroke_width=stroke) for line in lines]
    step = round(size * typeset.LINE_HEIGHT)
    w = max(right - left for left, _, right, _ in extents)
    top = min(i * step + upper for i, (_, upper, _, _) in enumerate(extents))
    bottom = max(i * step + lower for i, (_, _, _, lower) in enumerate(extents))
    if bottom - top > height:
        return None
    ink = Image.new("L", (w, bottom - top))
    draw = ImageDraw.Draw(ink)
    for i, (line, (left, _, right, _)) in enumerate(zip(lines, extents)):
        face.draw(draw, ((w - right - left) // 2, i * step - top), line, 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * stroke + 1,) * 2)
    halo = Image.fromarray(cv2.dilate(np.asarray(ink), kernel))
    tile = Image.new("RGBA", ink.size, colors[1])
    tile.putalpha(halo)
    foreground = Image.new("RGBA", ink.size, colors[0])
    foreground.putalpha(ink)
    tile.alpha_composite(foreground)
    if angle:
        tile = tile.rotate(-angle, expand=True, resample=Image.Resampling.BICUBIC)
    area = tile.getbbox()
    if area is None or area[2] - area[0] > width or area[3] - area[1] > height:
        return None
    return tile.crop(area)


def _note_positions(box, tile, canvas):
    x0, y0, x1, y1 = box
    w, h = tile.size
    pad = 6
    xs = [max(0, min(canvas[0] - w, x)) for x in (x1 - w, x0, (x0 + x1 - w) // 2)]
    ys = [max(0, min(canvas[1] - h, y)) for y in (y1 - h, y0, (y0 + y1 - h) // 2)]
    return [(x, y) for y in (y1 + pad, y0 - h - pad) for x in xs] + [
        (x, y) for x in (x1 + pad, x0 - w - pad) for y in ys
    ]


def render_sfx_items(rendered, original, raw_mask, items, occupied, protected=(), target_lang="en"):
    """Paint translated SFX and return IDs with no safe fit."""
    failed = set()
    scale = max(0.65, max(rendered.size) / typeset.REFERENCE_SIZE)
    for bubble, region in sorted(items, key=lambda item: item[0]["sfx_mode"] != "replace"):
        box = tuple(bubble["box"])
        x0, y0, x1, y1 = box
        replace = bubble["sfx_mode"] == "replace"
        family = typeset.SFX_DISPLAY_FONT if replace else typeset.SFX_NOTE_FONT
        text = format_english_dialogue(bubble["text"]) if target_lang == "en" else bubble["text"]
        label = sanitize_for_lettering(text, family, typeset.SYMBOL_FALLBACK).strip()
        colors = _sfx_colors(original, raw_mask, box) if replace else (typeset.INK, "#FFFFFF")
        angle = _sfx_angle(region) if replace else 0
        low, high = (round(14 * scale), round(44 * scale)) if replace else (11, 15)
        width, height = rendered.size
        if replace:
            target_width = max(x1 - x0, min(round((y1 - y0) * 1.4), 160))
            target_height = max(y1 - y0, 36)
            target_left = (x0 + x1 - target_width) // 2
            target_top = (y0 + y1 - target_height) // 2
            left, top = max(0, target_left), max(0, target_top)
            right = min(rendered.width, target_left + target_width)
            bottom = min(rendered.height, target_top + target_height)
            width, height = right - left, bottom - top
        blocked = [*occupied, *protected]
        blocked.extend(peer["box"] for peer, _ in items if peer is not bubble)
        for size in range(high, low - 1, -1) if label else ():
            tile = _sfx_tile(
                label,
                family,
                size,
                max(2, round(size * 0.15)) if replace else 2,
                colors,
                width,
                height,
                angle,
            )
            if tile is None:
                continue
            w, h = tile.size
            if replace:
                x = max(left, min(right - w, (x0 + x1 - w) // 2))
                y = max(top, min(bottom - h, (y0 + y1 - h) // 2))
                positions = [(x, y)]
            else:
                positions = _note_positions(box, tile, rendered.size)
            for x, y in positions:
                ink_box = (x, y, x + w, y + h)
                if (
                    0 <= x <= rendered.width - w
                    and 0 <= y <= rendered.height - h
                    and not _overlaps(ink_box, blocked)
                ):
                    rendered.paste(tile, (x, y), tile.getchannel("A"))
                    occupied.append(ink_box)
                    break
            else:
                continue
            break
        else:
            failed.add(bubble["id"])
    return failed
