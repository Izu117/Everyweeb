"""Hybrid redraw: instant solid-white bubble wipe + native-DPI LaMa cluster patches."""

from numbers import Integral
from time import perf_counter

import cv2
import numpy as np

from app.vision.bubble_geometry import intersection_area

_KERNEL_3 = np.ones((3, 3), dtype=np.uint8)
_KERNEL_5 = np.ones((5, 5), dtype=np.uint8)
_KERNEL_7 = np.ones((7, 7), dtype=np.uint8)
_KERNEL_11 = np.ones((11, 11), dtype=np.uint8)
_KERNEL_15 = np.ones((15, 15), dtype=np.uint8)


def _elapsed_ms(started):
    return (perf_counter() - started) * 1000


def clamped_box(region, width, height):
    x0, y0, x1, y1 = map(int, region.xyxy)
    return max(0, x0), max(0, y0), min(width, x1), min(height, y1)


def _text_mask(raw_mask, polygons):
    bounds = np.zeros(raw_mask.shape, dtype=np.uint8)
    cv2.fillPoly(bounds, polygons, 255)
    bounds = cv2.dilate(bounds, _KERNEL_5, iterations=2)
    mask = cv2.bitwise_and(raw_mask, bounds)
    return cv2.dilate(mask, _KERNEL_3, iterations=1)


def _region_mask(region, box, raw_mask):
    x0, y0, x1, y1 = box
    polygons = [np.round(line).astype(np.int32) - (x0, y0) for line in region.lines]
    if raw_mask is not None and polygons:
        mask = _text_mask(raw_mask[y0:y1, x0:x1], [p.astype(np.int32) for p in polygons])
        if np.any(mask):
            return cv2.compare(mask, 0, cv2.CMP_GT)

    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    inset_x = min(2, (x1 - x0 - 1) // 2)
    inset_y = min(2, (y1 - y0 - 1) // 2)
    mask[inset_y:y1 - y0 - inset_y, inset_x:x1 - x0 - inset_x] = 255
    return mask


def _expanded_box(box, width, height, padding):
    x0, y0, x1, y1 = box
    return max(0, x0 - padding), max(0, y0 - padding), min(width, x1 + padding), min(height, y1 + padding)


def _border_strip(shape):
    border = np.zeros(shape, dtype=bool)
    border[:2] = border[-2:] = True
    border[:, :2] = border[:, -2:] = True
    return border


def _ring_pixels(rgb, box, mask):
    x0, y0, x1, y1 = box
    left, top, right, bottom = _expanded_box(box, rgb.shape[1], rgb.shape[0], 8)
    area = rgb[top:bottom, left:right]
    expanded_mask = np.zeros(area.shape[:2], dtype=np.uint8)
    expanded_mask[y0 - top:y1 - top, x0 - left:x1 - left] = mask
    outer = cv2.dilate(expanded_mask, _KERNEL_11)
    inner = cv2.dilate(expanded_mask, _KERNEL_3)
    ring = cv2.bitwise_and(outer, cv2.bitwise_not(inner)) > 0
    if np.count_nonzero(ring) < 16:
        ring = _border_strip(expanded_mask.shape) & (expanded_mask == 0)
    return area[ring]


def sample_region_bg_color(rgb, box, mask) -> list[int]:
    pixels = _ring_pixels(rgb, box, mask)
    return np.median(pixels, axis=0).astype(int).tolist() if pixels.size else [255, 255, 255]


def _skip_regions(skip_boxes, width, height):
    indices, boxes = set(), set()
    for entry in () if skip_boxes is None else skip_boxes:
        if isinstance(entry, Integral):
            indices.add(entry)
        else:
            x0, y0, x1, y1 = map(int, entry)
            boxes.add((max(0, x0), max(0, y0), min(width, x1), min(height, y1)))
            if all(0 <= value <= 1 for value in entry):
                boxes.add(tuple(round(value * size) for value, size in zip(entry, (width, height) * 2)))
    return indices, boxes


def _exclude_box(mask, box, excluded):
    x0, y0, x1, y1 = box
    left, top = max(x0, excluded[0]), max(y0, excluded[1])
    right, bottom = min(x1, excluded[2]), min(y1, excluded[3])
    if left < right and top < bottom:
        mask[top - y0:bottom - y0, left - x0:right - x0] = 0


def _crop_extent(start, end, max_crop_size=640):
    core = (end - start + 7) // 8 * 8
    padded = max(128, core + 2 * 96)
    cap = max_crop_size // 8 * 8
    target = min(padded, cap) if core <= cap else padded
    extra = target - (end - start)
    left = extra // 2
    return start - left, end + extra - left


async def _inpaint_crop(rgb, box, mask, lama, inpainter_config, max_crop_size):
    x0, y0, x1, y1 = box
    left, right = _crop_extent(x0, x1, max_crop_size)
    top, bottom = _crop_extent(y0, y1, max_crop_size)
    height, width = rgb.shape[:2]
    pad = (max(0, -top), max(0, bottom - height), max(0, -left), max(0, right - width))
    crop_rgb = cv2.copyMakeBorder(
        rgb[max(0, top):min(height, bottom), max(0, left):min(width, right)],
        *pad,
        cv2.BORDER_REFLECT_101 | cv2.BORDER_ISOLATED,
    )
    crop_mask = np.zeros(crop_rgb.shape[:2], dtype=np.uint8)
    region_slice = np.s_[y0 - top:y1 - top, x0 - left:x1 - left]
    crop_mask[region_slice] = mask
    size = min(max_crop_size, max(crop_mask.shape))
    config = inpainter_config(inpainting_size=size)
    crop_repaired = await lama.inpaint(crop_rgb, crop_mask, config, config.inpainting_size)
    return crop_repaired[region_slice]


def _solid_white_bubble_interior(rgb, box, base, bubble_box, *, std_threshold):
    x0, y0, x1, y1 = box
    a, b, c, d = _expanded_box(tuple(map(int, bubble_box)), rgb.shape[1], rgb.shape[0], 0)
    left, top, right, bottom = max(x0, a), max(y0, b), min(x1, c), min(y1, d)
    if left >= right or top >= bottom:
        return None
    bubble_slice = np.s_[top - b:bottom - b, left - a:right - a]
    text_slice = np.s_[top - y0:bottom - y0, left - x0:right - x0]
    bubble_rgb = rgb[b:d, a:c]
    white = (bubble_rgb.min(axis=2) >= 230).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
    ctd_mask = np.zeros_like(white)
    ctd_mask[bubble_slice] = base[text_slice]
    nearby = labels[(cv2.dilate(ctd_mask, _KERNEL_11) > 0) & (labels != 0)]
    if not nearby.size:
        overlap = labels[bubble_slice]
        nearby = overlap[overlap != 0]
    if not nearby.size:
        return None
    candidates = np.unique(nearby)
    component = candidates[stats[candidates, cv2.CC_STAT_AREA].argmax()]
    if stats[component, cv2.CC_STAT_AREA] < 0.40 * white.size:
        return None
    component_mask = labels == component
    component_pixels = bubble_rgb[component_mask]
    median = np.median(component_pixels, axis=0)
    if not (median.min() >= 235 and np.std(component_pixels, axis=0).max() < std_threshold):
        return None
    color = median.astype(np.uint8)

    contours, _ = cv2.findContours(component_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    interior = np.zeros_like(white)
    cv2.drawContours(interior, contours, -1, 255, cv2.FILLED)
    interior = cv2.erode(interior, _KERNEL_11, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    delta = np.abs(bubble_rgb.astype(np.int16) - color).max(axis=2)
    return (a, b, c, d), interior, delta, color, ctd_mask


def _detect_solid_white_bubble(rgb, box, base, bubble_box, *, std_threshold=14.0):
    result = _solid_white_bubble_interior(rgb, box, base, bubble_box, std_threshold=std_threshold)
    if result is None:
        return None
    (a, b, c, d), interior, delta, color, _ = result
    dark = np.where((delta > 35) & (interior > 0), 255, 0).astype(np.uint8)
    ink = cv2.dilate(dark, _KERNEL_5) & interior

    x0, y0, x1, y1 = box
    left, top, right, bottom = min(x0, a), min(y0, b), max(x1, c), max(y1, d)
    combined = np.zeros((bottom - top, right - left), dtype=np.uint8)
    combined[b - top:d - top, a - left:c - left] = ink
    combined[y0 - top:y1 - top, x0 - left:x1 - left] |= base
    return (left, top, right, bottom), combined, color


def find_missed_white_bubble_strips(
    rgb, region, raw_mask, *, std_threshold=14.0,
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Locate dark text columns inside a solid-white bubble missed by the detector."""
    bubble_box = getattr(region, "bubble_box", None)
    if bubble_box is None:
        return []
    height, width = rgb.shape[:2]
    box = clamped_box(region, width, height)
    if box[0] >= box[2] or box[1] >= box[3]:
        return []
    base = _region_mask(region, box, raw_mask)
    result = _solid_white_bubble_interior(rgb, box, base, bubble_box, std_threshold=std_threshold)
    if result is None:
        return []
    (a, b, c, d), interior, delta, _, ctd_mask = result
    if raw_mask is not None:
        ctd_mask = (raw_mask[b:d, a:c] != 0).astype(np.uint8)
    ctd_dilated = cv2.dilate(ctd_mask, _KERNEL_15)
    dark = ((delta > 35) & (interior > 0) & (ctd_dilated == 0)).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)

    columns = []
    for x, y, w, h, area in sorted(stats[1:].tolist()):
        if area < 15:
            continue
        if columns and x <= columns[-1][2] + 16:
            left, top, right, bottom, count = columns[-1]
            columns[-1] = (left, min(top, y), max(right, x + w), max(bottom, y + h), count + area)
        else:
            columns.append((x, y, x + w, y + h, area))

    strips = []
    for left, top, right, bottom, count in reversed(columns):
        if count < 40 or right - left < 12 or bottom - top < 16:
            continue
        if a + right <= box[0] + 6:
            side = "left"
        elif a + left >= box[2] - 6:
            side = "right"
        else:
            continue
        strips.append(
            (side, (max(a, a + left - 4), max(b, b + top - 4), min(c, a + right + 4), min(d, b + bottom + 4)))
        )
        if len(strips) == 2:
            break
    return strips


def _uniform_fill_mask(rgb, region, box, mask, color):
    base = mask.copy()
    extra = np.zeros_like(base)
    origin = np.array(box[:2], dtype=np.int32)
    polygons = [np.rint(line).astype(np.int32).reshape(-1, 2) - origin for line in region.lines]
    if polygons:
        cv2.fillPoly(extra, polygons, 255)
        if len(polygons) > 1:
            cv2.fillConvexPoly(extra, cv2.convexHull(np.concatenate(polygons)), 255)
        extra = cv2.dilate(extra, _KERNEL_5)
        extra = cv2.bitwise_and(extra, cv2.bitwise_not(base))

    x0, y0, x1, y1 = box
    bubble_box = getattr(region, "bubble_box", None)
    if bubble_box is not None:
        a, b, c, d = (int(value) + pad for value, pad in zip(bubble_box, (3, 3, -3, -3)))
        clipped = np.zeros_like(extra)
        left, top, right, bottom = max(x0, a), max(y0, b), min(x1, c), min(y1, d)
        if left < right and top < bottom:
            inside = np.s_[top - y0:bottom - y0, left - x0:right - x0]
            clipped[inside] = extra[inside]
        extra = clipped
    left, top, right, bottom = _expanded_box(box, rgb.shape[1], rgb.shape[0], 6)
    expanded = rgb[top:bottom, left:right]
    dark = (np.abs(expanded.astype(np.int16) - color).max(axis=2) > 45).astype(np.uint8)
    edges = []
    if top < y0:
        edges.append(np.s_[0, :])
    if bottom > y1:
        edges.append(np.s_[-1, :])
    if left < x0:
        edges.append(np.s_[:, 0])
    if right > x1:
        edges.append(np.s_[:, -1])
    if any(dark[edge].any() for edge in edges):
        _, labels = cv2.connectedComponents(dark, connectivity=8)
        border = np.unique(np.concatenate([labels[edge] for edge in edges]))
        outline_guard = np.isin(labels[y0 - top:y1 - top, x0 - left:x1 - left], border[border != 0])
        extra[outline_guard] = 0
    return box, cv2.bitwise_or(base, extra)


def _refine_non_uniform_mask(mask):
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _KERNEL_5)
    return cv2.dilate(closed, _KERNEL_5, iterations=1)


def _expand_colored_glow_mask(rgb, box, mask, excluded=()):
    """Capture thick colored outer glows around floating dialogue text."""
    height, width = rgb.shape[:2]
    left, top, right, bottom = _expanded_box(box, width, height, 18)
    x0, y0, x1, y1 = box
    area = rgb[top:bottom, left:right]
    expanded = np.zeros(area.shape[:2], dtype=np.uint8)
    expanded[y0 - top:y1 - top, x0 - left:x1 - left] = mask
    inner = cv2.dilate(expanded, _KERNEL_3)
    halo_ring = cv2.bitwise_and(cv2.dilate(expanded, _KERNEL_15), cv2.bitwise_not(inner)) > 0
    if np.count_nonzero(halo_ring) < 24:
        return box, mask
    ring_rgb = area[halo_ring]
    ring_chroma = ring_rgb.max(axis=1).astype(np.int16) - ring_rgb.min(axis=1).astype(np.int16)
    if float(np.median(ring_chroma)) < 45.0:
        return box, mask
    sat_pixels = ring_rgb[ring_chroma >= 45]
    if sat_pixels.size < 24:
        return box, mask
    glow_color = np.median(sat_pixels, axis=0)
    chroma = area.max(axis=2).astype(np.int16) - area.min(axis=2).astype(np.int16)
    dist = np.abs(area.astype(np.float32) - glow_color).max(axis=2)
    near_text = cv2.dilate(expanded, _KERNEL_15, iterations=2) > 0
    glow_candidates = ((chroma >= 35) & (dist <= 55.0) & near_text).astype(np.uint8)
    if not np.any(glow_candidates):
        return box, mask
    _, labels = cv2.connectedComponents(
        cv2.bitwise_or(glow_candidates, (expanded > 0).astype(np.uint8)), connectivity=8
    )
    seed_labels = np.unique(labels[inner > 0])
    seed_labels = seed_labels[seed_labels != 0]
    if not seed_labels.size:
        return box, mask
    connected_glow = np.isin(labels, seed_labels).astype(np.uint8) * 255
    merged = cv2.bitwise_or(expanded, cv2.dilate(connected_glow, _KERNEL_5))
    new_box = (left, top, right, bottom)
    for protected in excluded:
        _exclude_box(merged, new_box, protected)
    return new_box, merged


def _clusters(regions, width, height):
    nearby = [_expanded_box(box, width, height, 64) for box, _ in regions]
    pending = dict.fromkeys(range(len(regions)))
    while pending:
        first = next(iter(pending))
        del pending[first]
        members = [first]
        for index in members:
            for other in [i for i in pending if intersection_area(nearby[index], nearby[i])]:
                del pending[other]
                members.append(other)
        yield [regions[i] for i in members]


async def _repair_cluster(repaired, cluster, protected, lama, config, max_crop_size):
    height, width = repaired.shape[:2]
    boxes = [box for box, _ in cluster]
    bounds = tuple(bound(values) for bound, values in zip((min, min, max, max), zip(*boxes)))
    box = _expanded_box(bounds, width, height, 5)
    x0, y0, x1, y1 = box
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    for (a, b, c, d), local in cluster:
        mask[b - y0:d - y0, a - x0:c - x0] |= local
    selected = (_refine_non_uniform_mask(mask) > 0) & ~protected[y0:y1, x0:x1]
    if not selected.any():
        return False
    alpha = cv2.GaussianBlur(selected.astype(np.float32), (7, 7), 0)
    alpha[selected] = 1.0
    alpha[protected[y0:y1, x0:x1]] = 0.0
    inpaint_mask = cv2.dilate(selected.astype(np.uint8) * 255, _KERNEL_7)
    inpaint_mask[alpha == 0] = 0
    crop = await _inpaint_crop(repaired, box, inpaint_mask, lama, config, max_crop_size)
    target = repaired[y0:y1, x0:x1]
    visible = alpha > 0
    weight = alpha[visible, None]
    target[visible] = np.rint(crop[visible] * weight + target[visible] * (1.0 - weight)).astype(np.uint8)
    return True


async def redraw_hybrid(
    rgb,
    regions,
    raw_mask,
    lama,
    inpainter_config,
    max_crop_size=640,
    std_threshold=14.0,
    skip_boxes=None,
    protected_boxes=(),
) -> tuple[np.ndarray, dict]:
    started = perf_counter()
    if max_crop_size < 128:
        raise ValueError("max_crop_size must be at least 128")
    repaired = rgb.copy()
    height, width = rgb.shape[:2]
    if raw_mask is not None:
        raw_mask = raw_mask.astype(np.uint8, copy=False)
    skip_indices, skip_rects = _skip_regions(skip_boxes, width, height)
    located = [(region, clamped_box(region, width, height)) for region in regions]
    excluded = [
        *protected_boxes,
        *(box for index, (_, box) in enumerate(located) if index in skip_indices or box in skip_rects),
    ]
    filled, non_uniform = [], []
    for index, (region, box) in enumerate(located):
        x0, y0, x1, y1 = box
        if x1 <= x0 or y1 <= y0 or index in skip_indices or box in skip_rects:
            continue
        mask = _region_mask(region, box, raw_mask)
        bubble_box = getattr(region, "bubble_box", None)
        white_fill = None
        if bubble_box is not None:
            white_fill = _detect_solid_white_bubble(rgb, box, mask, bubble_box, std_threshold=std_threshold)
        if white_fill is not None:
            uniform = True
            box, mask, color = white_fill
        else:
            pixels = _ring_pixels(rgb, box, mask)
            uniform = bool(pixels.size and np.std(pixels, axis=0).max() < std_threshold)
            if uniform:
                color = np.median(pixels, axis=0).astype(np.uint8)
                box, mask = _uniform_fill_mask(rgb, region, box, mask, color)
        for protected in excluded:
            _exclude_box(mask, box, protected)
        selected = mask > 0
        if not selected.any():
            continue
        if uniform:
            x0, y0, x1, y1 = box
            repaired[y0:y1, x0:x1][selected] = color
            filled.append((box, selected))
        else:
            if bubble_box is None:
                box, mask = _expand_colored_glow_mask(rgb, box, mask, excluded)
            non_uniform.append((box, mask))

    cluster_count = 0
    if non_uniform:
        protected = np.zeros((height, width), dtype=np.uint8)
        for x0, y0, x1, y1 in excluded:
            if x1 > 0 and y1 > 0:
                protected[max(0, y0):min(height, y1), max(0, x0):min(width, x1)] = 1
        protected = protected.astype(bool)
        for (x0, y0, x1, y1), selected in filled:
            protected[y0:y1, x0:x1] |= selected
        for cluster in _clusters(non_uniform, width, height):
            cluster_count += await _repair_cluster(repaired, cluster, protected, lama, inpainter_config, max_crop_size)
    return repaired, {
        "bubble_fill_count": len(filled),
        "crop_lama_count": len(non_uniform),
        "single_pass_lama": False,
        "cluster_count": cluster_count,
        "elapsed_ms": _elapsed_ms(started),
    }


def redraw_overlay_only(rgb, regions, raw_mask) -> tuple[np.ndarray, dict]:
    started = perf_counter()
    repaired = rgb.copy()
    height, width = rgb.shape[:2]
    fill_count = 0
    for region in regions:
        box = clamped_box(region, width, height)
        x0, y0, x1, y1 = box
        if x1 <= x0 or y1 <= y0:
            continue
        left, top, right, bottom = _expanded_box(box, width, height, 3)
        area = rgb[top:bottom, left:right]
        border = _border_strip(area.shape[:2])
        border[y0 - top:y1 - top, x0 - left:x1 - left] = False
        pixels = area[border]
        if not pixels.size:
            pixels = area[_border_strip(area.shape[:2])]
        color = tuple(map(int, np.median(pixels, axis=0)))
        cv2.rectangle(repaired, (x0, y0), (x1 - 1, y1 - 1), color, cv2.FILLED)
        fill_count += 1
    return repaired, {"fill_count": fill_count, "elapsed_ms": _elapsed_ms(started)}
