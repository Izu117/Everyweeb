"""Map OCR regions to safe lettering areas inside manga speech containers."""

from collections import defaultdict
import math

import cv2
import numpy as np


REFERENCE_SIZE = 2048


def pixel_box(item, size):
    return tuple(round(value * size[index % 2]) for index, value in enumerate(item["box"]))


def intersection_area(left, right):
    x0, y0, x1, y1 = left
    a0, b0, a1, b1 = right
    return max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))


def largest_rectangle(mask):
    """Maximal all-interior axis-aligned rectangle, using histogram stacks."""
    best = (0, None)
    heights = [0] * mask.shape[1]
    for y, row in enumerate(mask.tolist()):
        stack = []
        for x, visible in enumerate([*row, False]):
            height = (heights[x] + 1 if visible else 0) if x < len(heights) else 0
            if x < len(heights):
                heights[x] = height
            start = x
            while stack and stack[-1][1] > height:
                start, old_height = stack.pop()
                area = (x - start) * old_height
                if area > best[0]:
                    best = area, (start, y + 1 - old_height, x, y + 1)
            if height and (not stack or height != stack[-1][1]):
                stack.append((start, height))
    return best[1]


def interior_rectangles(mask):
    biggest = largest_rectangle(mask)
    if biggest is None:
        return []
    rows = np.flatnonzero(mask.any(axis=1))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    rectangles = [biggest]
    for fraction in (0.30, 0.46, 0.62, 0.78, 0.90):
        height = max(1, round((y1 - y0) * fraction))
        for middle in (0.38, 0.50, 0.62):
            low = max(y0, min(y1 - height, round(y0 + (y1 - y0) * middle - height / 2)))
            edges = np.flatnonzero(np.diff(np.pad(mask[low:low + height].all(axis=0), 1)))
            if len(edges):
                start, end = max(zip(edges[::2], edges[1::2]), key=lambda pair: pair[1] - pair[0])
                rectangle = (int(start), low, int(end), low + height)
                if rectangle not in rectangles:
                    rectangles.append(rectangle)
    return rectangles


def crop_rect(rect, scale, origin=(0, 0)):
    return tuple(
        (math.ceil if index < 2 else math.floor)((value + origin[index % 2]) * scale[index % 2])
        for index, value in enumerate(rect)
    )


def white_candidate(labels, stats, box):
    x0, y0, x1, y1 = box
    sample = labels[y0:y1, x0:x1]
    if not sample.size:
        return 0
    ids, counts = np.unique(sample, return_counts=True)
    for identity, count in sorted(zip(ids, counts), key=lambda entry: -entry[1]):
        if not identity or count / sample.size < 0.85:
            continue
        x, y, w, h, area = stats[identity]
        if (
            x > 0
            and y > 0
            and x + w < labels.shape[1]
            and y + h < labels.shape[0]
            and sample.size * 0.8 <= area <= sample.size * 26
            and h <= max(80, (y1 - y0) * 5.5)
            and w <= max(120, (x1 - x0) * 10)
        ):
            return int(identity)
    return 0


def lettering_rectangles(bubble, size):
    x0, y0, x1, y1 = pixel_box(bubble, size)
    box = max(0, x0), max(0, y0), min(size[0], x1), min(size[1], y1)
    polygon = bubble.get("ctd_polygon")
    x0, y0, x1, y1 = box
    if x1 <= x0 or y1 <= y0:
        return []
    if not polygon:
        return [box]
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    points = np.rint(np.asarray(polygon) * size - (x0, y0)).astype(np.int32)
    cv2.fillPoly(mask, [points], 1)
    inside = cv2.erode(
        mask,
        np.ones((3, 3), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return [(left + x0, top + y0, right + x0, bottom + y0) for left, top, right, bottom in interior_rectangles(inside != 0)]


def colored_bubble(rgb, box, scale, neighbors):
    x0, y0, x1, y1 = box
    crop = rgb[y0:y1, x0:x1]
    if not crop.size:
        return []
    color = np.median(crop.reshape(-1, 3), axis=0).astype(np.uint8)
    if int(color.max()) - int(color.min()) < 55 or color.max() < 150:
        return []
    w, h = x1 - x0, y1 - y0
    mx, my = max(180, w * 4), max(200, h * 2)
    left, top = max(0, x0 - mx), max(0, y0 - my)
    right, bottom = min(rgb.shape[1], x1 + mx), min(rgb.shape[0], y1 + my)
    search = rgb[top:bottom, left:right]
    low = np.maximum(0, color.astype(int) - 25).astype(np.uint8)
    high = np.minimum(255, color.astype(int) + 25).astype(np.uint8)
    mask = cv2.inRange(search, low, high)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    inside = labels[y0 - top:y1 - top, x0 - left:x1 - left]
    counts = np.bincount(inside.ravel())
    identity = int(counts.argmax())
    count = counts[identity]
    if not identity or count < inside.size * 0.65:
        return []
    x, y, cw, ch, area = map(int, stats[identity])
    if not 0.85 * w * h <= area <= 12 * w * h:
        return []
    if (
        (x == 0 and left > 0)
        or (y == 0 and top > 0)
        or (x + cw == search.shape[1] and right < rgb.shape[1])
        or (y + ch == search.shape[0] and bottom < rgb.shape[0])
    ):
        return []
    region = (labels[y:y + ch, x:x + cw] == identity).astype(np.uint8)
    contour, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid = np.zeros_like(region)
    cv2.drawContours(solid, contour, -1, 1, cv2.FILLED)
    if region.sum() < 0.94 * solid.sum():
        return []
    inner = cv2.erode(
        solid,
        np.ones((7, 7), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    origin = left + x, top + y
    yy, xx = np.ogrid[origin[1]:origin[1] + ch, origin[0]:origin[0] + cw]
    center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
    own_distance = (xx - center_x) ** 2 + (yy - center_y) ** 2
    for a, b, c, d in neighbors:
        nx, ny = (a + c) // 2, (b + d) // 2
        if left <= nx < right and top <= ny < bottom and labels[ny - top, nx - left] == identity:
            inner[own_distance > (xx - nx) ** 2 + (yy - ny) ** 2] = 0
    return [crop_rect(rect, scale, origin) for rect in interior_rectangles(inner != 0)]


def regions(image, bubbles, clean_ocr=True, bubble_interior=False, expand_shared=False):
    size = image.size
    factor = min(1.0, REFERENCE_SIZE / max(size))
    reference = tuple(max(1, round(dimension * factor)) for dimension in size)
    scale = tuple(a / b for a, b in zip(size, reference))
    rgb = cv2.resize(np.asarray(image), reference, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, labels, stats, _ = cv2.connectedComponentsWithStats((gray >= 242).astype(np.uint8), connectivity=8)
    enclosed = defaultdict(list)
    artwork = []
    for bubble in bubbles:
        box = pixel_box(bubble, reference)
        x0, y0, x1, y1 = box
        sample = gray[y0:y1, x0:x1]
        if bubble.get("layout_surface") == "artwork" or not sample.size or np.median(sample) < 235:
            artwork.append(bubble)
            continue
        identity = white_candidate(labels, stats, box)
        if identity:
            enclosed[identity].append((bubble, box))
        else:
            artwork.append(bubble)
    results = []
    for identity, items in enclosed.items():
        x, y, w, h, area = map(int, stats[identity])
        component = (labels[y:y + h, x:x + w] == identity).astype(np.uint8)
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        exterior = np.zeros_like(component)
        cv2.drawContours(exterior, contours, -1, 1, cv2.FILLED)
        interior = cv2.erode(
            exterior,
            np.ones((5, 5), dtype=np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        kind = "white_box" if area / (w * h) >= 0.90 else "white_bubble"
        if expand_shared and len(items) > 1:
            yy, xx = np.ogrid[y:y + h, x:x + w]
            centers = [((a + c) / 2, (b + d) / 2) for _, (a, b, c, d) in items]
            assignment = np.argmin([(xx - cx) ** 2 + (yy - cy) ** 2 for cx, cy in centers], axis=0)
        else:
            assignment = None
        for index, (bubble, box) in enumerate(items):
            if clean_ocr:
                bx0, by0, bx1, by1 = box
                a0, b0, a1, b1 = max(x, bx0 - 4), max(y, by0 - 4), min(x + w, bx1 + 4), min(y + h, by1 + 4)
                if a1 > a0 and b1 > b0:
                    cleaned = interior[b0 - y:b1 - y, a0 - x:a1 - x] * 255
                    results_box = crop_rect((a0, b0, a1, b1), scale)
                    yield "clean", results_box, cleaned
            rectangles = lettering_rectangles(bubble, size)
            if bubble_interior and bubble["kind"] != "sfx" and (len(items) == 1 or assignment is not None):
                area_mask = interior != 0
                if assignment is not None:
                    area_mask &= assignment == index
                rectangles = [crop_rect(rect, scale, (x, y)) for rect in interior_rectangles(area_mask)] + rectangles
            results.append((kind, rectangles, [bubble]))
    for bubble in artwork:
        if bubble_interior and bubble["kind"] != "sfx" and bubble.get("layout_surface") != "artwork":
            neighbors = [pixel_box(peer, reference) for peer in bubbles if peer is not bubble]
            rectangles = colored_bubble(rgb, pixel_box(bubble, reference), scale, neighbors)
            if rectangles:
                results.append(("colored_bubble", rectangles, [bubble]))
                continue
        results.append(("artwork", lettering_rectangles(bubble, size), [bubble]))
    yield from results
