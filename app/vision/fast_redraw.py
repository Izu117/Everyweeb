"""Hybrid redraw: instant solid-white bubble wipe + native-DPI LaMa cluster patches."""

from numbers import Integral
from time import perf_counter

import cv2
import numpy as np

from app.vision.cg import border, gradient, segment_glyph_layers, unsafe_repair, expand_mask as _expand_colored_glow_mask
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
    target = min(padded, cap) if core <= cap else core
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
    crop_h, crop_w = crop_mask.shape
    oversized = max(crop_h, crop_w) > max_crop_size
    if oversized:
        scale = (max_crop_size // 8 * 8) / max(crop_h, crop_w)
        dims = tuple(max(8, round(length * scale / 8) * 8) for length in (crop_w, crop_h))
        crop_rgb = cv2.resize(crop_rgb, dims, interpolation=cv2.INTER_AREA)
        coverage = cv2.resize(crop_mask.astype(np.float32), dims, interpolation=cv2.INTER_AREA)
        crop_mask = (coverage > 0).astype(np.uint8) * 255
    config = inpainter_config(inpainting_size=max(crop_mask.shape))
    crop_repaired = await lama.inpaint(crop_rgb, crop_mask, config, config.inpainting_size)
    if oversized:
        crop_repaired = cv2.resize(crop_repaired, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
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


async def _repair_cluster(repaired, cluster, protected, lama, config, max_crop_size, owners, repair_masks, precise):
    height, width = repaired.shape[:2]
    boxes = [box for box, _ in cluster]
    bounds = tuple(bound(values) for bound, values in zip((min, min, max, max), zip(*boxes)))
    box = _expanded_box(bounds, width, height, 5)
    x0, y0, x1, y1 = box
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    for (a, b, c, d), local in cluster:
        mask[b - y0:d - y0, a - x0:c - x0] |= local
    exact = all(id(local) in precise for _, local in cluster)
    selected = ((mask if exact else _refine_non_uniform_mask(mask)) > 0) & ~protected[y0:y1, x0:x1]
    if not selected.any():
        return False
    alpha = cv2.GaussianBlur(selected.astype(np.float32), (7, 7), 0)
    alpha[selected] = 1.0
    if exact:
        alpha[~selected] = 0
        extent = max(mask.shape)+192
        max_crop_size = min(max_crop_size, next((n for n in (256, 512, 768) if n >= extent), 768))
    alpha[protected[y0:y1, x0:x1]] = 0.0
    # LaMa returns the original pixels outside its input mask. Request the
    # feather ring too so blending actually has repaired pixels there.
    inpaint_mask = cv2.dilate(selected.astype(np.uint8) * 255, _KERNEL_7)
    inpaint_mask[alpha == 0] = 0
    crop = await _inpaint_crop(repaired, box, inpaint_mask, lama, config, max_crop_size)
    target = repaired[y0:y1, x0:x1]
    visible = alpha > 0
    if repair_masks is not None:
        # Closing can join glyphs across regions. Attribute the actual alpha
        # support within each seed's maximum reach (4 close + 2 dilate + 3 blur).
        for (a, b, c, d), local in cluster:
            if exact:
                repair_masks[owners[id(local)]] = ((a, b, c, d), (local > 0) & visible[b-y0:d-y0, a-x0:c-x0])
                continue
            l, t, r, s = max(a-9, x0), max(b-9, y0), min(c+9, x1), min(d+9, y1)
            seed = np.zeros((s-t, r-l), np.uint8)
            seed[b-t:d-t, a-l:c-l] = local
            support = cv2.dilate(seed, np.ones((19, 19), np.uint8)) > 0
            repair_masks[owners[id(local)]] = ((l, t, r, s), support & visible[t-y0:s-y0, l-x0:r-x0])
    weight = alpha[visible, None]
    target[visible] = np.rint(crop[visible] * weight + target[visible] * (1.0 - weight)).astype(np.uint8)
    return True


def analyze_surface(rgb, box, mask, *, bubble_box=None, std_threshold=14.0):
    """Return surface class, robust background color and optional contour fill."""
    x, y, r, b = box
    if mask.shape[:2] == rgb.shape[:2]:
        mask = mask[y:b, x:r]
    mask = (mask > 0).astype(np.uint8)*255
    if bubble_box is not None and not gradient(rgb, box):
        white = _detect_solid_white_bubble(rgb, box, mask, bubble_box, std_threshold=std_threshold)
        if white is not None:
            pixels = _ring_pixels(rgb, box, mask)
            pixels = pixels[pixels.min(axis=1) >= 230]
            if pixels.size and np.percentile(abs(pixels.astype(float)-white[2]), 90) <= 4:
                return "white_bubble", white[2], white
    a, c, d, e = _expanded_box(box, rgb.shape[1], rgb.shape[0], 8)
    area = rgb[c:e, a:d]
    base = np.zeros(area.shape[:2], np.uint8)
    base[y-c:b-c, x-a:r-a] = mask
    ring = (cv2.dilate(base, _KERNEL_11) > 0) & (cv2.dilate(base, _KERNEL_3) == 0)
    if ring.sum() < 16:
        ring = _border_strip(base.shape) & (base == 0)
    if not ring.any():
        return "textured", None, None
    yy, xx = np.where(ring)
    pixels = area[ring].astype(float)
    q = np.percentile(pixels, [5, 25, 75, 95], axis=0)
    color = np.median(np.clip(pixels, q[1], q[2]), axis=0)
    dev = abs(pixels-color).max(axis=1)
    clean = dev <= max(6, np.percentile(dev, 97))
    plane = np.column_stack((xx, yy, np.ones_like(xx)))
    coeff = np.linalg.lstsq(plane[clean], pixels[clean], rcond=None)[0]
    residual = np.sqrt(np.mean((pixels[clean]-plane[clean]@coeff)**2))
    quadrants = [np.median(pixels[i & j], axis=0)
                 for i in (xx < xx.mean(), xx >= xx.mean())
                 for j in (yy < yy.mean(), yy >= yy.mean()) if (i & j).any()]
    lap = abs(cv2.Laplacian(area, cv2.CV_32F))[ring].max(axis=1)
    energy = np.percentile(lap, 90)
    outer = np.concatenate((area[0], area[-1], area[:, 0], area[:, -1]))
    shifted = False
    if bubble_box is None and (np.ptp(color) >= 12 or np.ptp(outer, axis=1).max() >= 12):
        outer = np.concatenate(border(rgb, box, 30))
        shifted = abs(np.median(outer, axis=0)-color).max() >= 8 or outer.std(axis=0).max() >= std_threshold
    flat = (not shifted and pixels[clean].std(axis=0).max() < std_threshold
            and (q[2]-q[1]).max() <= 3 and (q[3]-q[0]).max() <= 6
            and np.percentile(dev, 97) <= 5 and residual < 2
            and np.ptp(quadrants, axis=0).max() <= 4 and energy <= 8 and not gradient(rgb, box))
    if flat:
        trimmed = pixels[((pixels >= q[0]) & (pixels <= q[3])).all(axis=1)]
        return "flat", np.median(trimmed if trimmed.size else pixels[clean], axis=0).astype(np.uint8), None
    split = ((dev > 5).mean() > .15 and np.unique(pixels, axis=0).shape[0] <= 4)
    if energy > 12 or split or residual > 24:
        return "textured", None, None
    if residual < 1.6 and not shifted:
        return "linear_gradient", None, None
    return "curved_gradient", None, None


async def redraw_hybrid(
    rgb, regions, raw_mask, lama, inpainter_config, max_crop_size=640, std_threshold=14.0,
    skip_boxes=None, protected_boxes=(), roles=(), repair_masks=None,
) -> tuple[np.ndarray, dict]:
    started = perf_counter()
    if max_crop_size < 128:
        raise ValueError("max_crop_size must be at least 128")
    repaired = rgb.copy()
    height, width = rgb.shape[:2]
    if raw_mask is not None:
        raw_mask = raw_mask.astype(np.uint8, copy=False)
    skip_indices, skip_rects = _skip_regions(skip_boxes, width, height)
    skip_indices.update(i for i, role in enumerate(roles) if role in {"title", "uncertain"})
    located = [(region, clamped_box(region, width, height)) for region in regions]
    excluded = [*protected_boxes, *(box for index, (_, box) in enumerate(located)
                                    if index in skip_indices or box in skip_rects)]
    filled, non_uniform, owners = [], [], {}
    surface_counts = {}
    precise = set()
    for index, (region, box) in enumerate(located):
        x0, y0, x1, y1 = box
        if x1 <= x0 or y1 <= y0 or index in skip_indices or box in skip_rects:
            continue
        mask = getattr(region, "cg_seed", None)
        if mask is None:
            mask = _region_mask(region, box, raw_mask)
        bubble_box = getattr(region, "bubble_box", None)
        surface, color, white_fill = analyze_surface(rgb, box, mask, bubble_box=bubble_box,
                                                      std_threshold=std_threshold)
        surface_counts[surface] = surface_counts.get(surface, 0)+1
        uniform = surface in ("flat", "white_bubble")
        role = roles[index] if index < len(roles) else None
        if not uniform or role in ("sfx", "uncertain_artwork"):
            raw = getattr(region, "cg_seed", None)
            if raw is None and raw_mask is not None:
                raw = raw_mask[y0:y1, x0:x1] * (mask > 0)
            layers = segment_glyph_layers(rgb, box, raw, excluded, region.lines, bubble_box=bubble_box)
            if unsafe_repair(dict(region_class=role, repair_confidence=layers["repair_confidence"])):
                continue
        if white_fill is not None:
            box, mask, color = white_fill
        elif uniform:
            box, mask = _uniform_fill_mask(rgb, region, box, mask, color)
            if bubble_box is None:
                box, mask = _expand_colored_glow_mask(rgb, box, mask, excluded, region.lines)
        elif layers["repair_mask"].any() and layers["repair_confidence"] > 0:
            box = layers["box"]
            mask = layers["repair_mask"].astype(np.uint8)*255
            precise.add(id(mask))
        for protected in excluded:
            _exclude_box(mask, box, protected)
        selected = mask > 0
        if not selected.any():
            continue
        if uniform:
            x0, y0, x1, y1 = box
            repaired[y0:y1, x0:x1][selected] = color
            filled.append((box, selected))
            if repair_masks is not None:
                repair_masks[id(region)] = (box, selected)
        else:
            owners[id(mask)] = id(region)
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
        groups = [[pair for pair in non_uniform if (id(pair[1]) in precise) == exact] for exact in (True, False)]
        for cluster in (cluster for group in groups for cluster in _clusters(group, width, height)):
            cluster_count += await _repair_cluster(repaired, cluster, protected, lama, inpainter_config, max_crop_size,
                                                   owners, repair_masks, precise)
    if repair_masks:
        for identity, (box, support) in repair_masks.items():
            a, b, c, d = box
            changed = np.any(repaired[b:d, a:c] != rgb[b:d, a:c], axis=2)
            repair_masks[identity] = (box, support & changed)
    return repaired, {
        "surface_counts": surface_counts,
        "bubble_fill_count": len(filled),
        "crop_lama_count": len(non_uniform),
        "single_pass_lama": False,
        "cluster_count": cluster_count,
        "elapsed_ms": _elapsed_ms(started),
    }
