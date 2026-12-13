"""CPU-only source analysis and bounded glyph repair. All colors are RGB."""

import cv2
import numpy as np

ROLES = {"dialogue", "narration", "free_text", "heading", "title", "sfx", "uncertain"}
BLACK, WHITE = [0] * 3, [255] * 3


def classify(region, box, text, size, *, sfx=False, cover=False):
    if cover:
        return "title"
    if sfx:
        return "sfx"
    if not text:
        return "uncertain"
    if getattr(region, "bubble_box", None) is not None:
        return "dialogue"
    x, y, r, b = box
    lines = max(1, len(getattr(region, "lines", ())))
    prominent = (b-y)/lines >= .038*min(size)
    banner = r-x >= .50*size[0] and lines <= 2
    styled = getattr(region, "bold", False) or getattr(region, "outlined", False)
    if r-x >= 1.6*(b-y) and prominent and (lines == 1 or banner or styled):
        return "heading"
    if len(getattr(region, "lines", ())) > 1 or len(text) >= 12:
        return "narration"
    return "free_text"


def border(rgb, box, pad):
    x, y, r, b = box
    roi = rgb[max(0, y-pad):b+pad, max(0, x-pad):r+pad]
    return roi[0], roi[-1], roi[:, 0], roi[:, -1]


def gradient(rgb, box):
    top, bottom, left, right = [np.median(edge, axis=0) for edge in border(rgb, box, 3)]
    return max(abs(top-bottom).max(), abs(left-right).max()) >= 8


def contrast(a, b):
    def luminance(color):
        v = np.asarray(color) / 255.
        return float(np.where(v <= .04045, v/12.92, ((v+.055)/1.055)**2.4) @ [.2126, .7152, .0722])
    x, y = sorted([luminance(a), luminance(b)])
    return (y+.05)/(x+.05)


def palette(style, role):
    bg = style["bg_color"]
    if role == "dialogue" and min(bg) >= 225 and not chromatic(style):
        return [17]*3, None
    ink, halo = style.get("fg_color") or [17]*3, style.get("stroke_color") or style.get("outline_color")
    opposite = max((BLACK, WHITE), key=lambda color: contrast(color, bg))
    # Either the core or the surrounding keyline must clear the background.
    if contrast(ink, bg) < 4.5 and (not halo or contrast(halo, bg) < 4.5 or contrast(ink, halo) < 4.5):
        if contrast(ink, opposite) >= 4.5 and max(ink)-min(ink) >= 25:
            halo = opposite
        else:
            ink = opposite
    if not halo or contrast(ink, halo) < 4.5:
        halo = max((BLACK, WHITE), key=lambda color: contrast(color, ink))
    return ink, halo


def estimate(rgb, box, raw_mask=None):
    x, y, r, b = box
    area = rgb[y:b, x:r]
    bg = np.median(np.concatenate(border(rgb, box, 12)), axis=0).astype(np.int16)
    delta = abs(area.astype(np.int16)-bg).max(axis=2)
    seed = raw_mask[y:b, x:r] > 0 if raw_mask is not None else delta > 38
    if not seed.any():
        seed = delta > 38

    def mode(pixels):
        # Quantize before counting to tolerate JPEG noise and antialiasing.
        keys = (pixels.astype(np.int32)//16) @ [256, 16, 1]
        return np.median(pixels[keys == np.bincount(keys).argmax()], axis=0).astype(int).tolist()

    core = cv2.erode(seed.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    fg = mode(area[core if core.any() else seed]) if seed.any() else [17]*3
    ring = cv2.dilate(seed.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    fringe = ring & (delta > 28) & (abs(area.astype(np.int16)-fg).max(axis=2) > 55)
    stroke = mode(area[fringe]) if fringe.sum() >= max(3, .04*seed.sum()) else None
    return dict(bg_color=bg.tolist(), fg_color=fg, stroke_color=stroke)


def expand_mask(rgb, box, mask, excluded=(), lines=()):
    """Grow within a glyph-scaled band. Reject components reaching the outer border."""
    x, y, r, b = box
    h, w = rgb.shape[:2]
    sizes = [np.ptp(np.asarray(line).reshape(-1, 2), axis=0).min() for line in lines]
    glyph = np.median(sizes) if sizes else min(r-x, b-y)
    radius = int(np.clip(round(.10*glyph), 1, 6))
    reach = int(np.clip(round(.48*glyph), 8, 26))
    pad = reach + 4
    left, top, right, bottom = max(0, x-pad), max(0, y-pad), min(w, r+pad), min(h, b+pad)
    area = rgb[top:bottom, left:right]
    seed = np.zeros(area.shape[:2], np.uint8)
    seed[y-top:b-top, x-left:r-left] = mask

    def grow(src, amount):
        return cv2.dilate(src, np.ones((2*amount+1,)*2, np.uint8))

    # Estimate a plane from opposite sides so smooth gradients do not join
    # the glyph component to the image boundary.
    north, south, west, east = [np.median(edge, axis=0).astype(np.float32)
                                for edge in border(rgb, box, pad)]
    center = (north + south + west + east) / 4
    dx = np.linspace(-.5, .5, area.shape[1], dtype=np.float32)
    dy = np.linspace(-.5, .5, area.shape[0], dtype=np.float32)
    bg = center + dx[:, None]*(east-west) + dy[:, None, None]*(south-north)
    diff = abs(area-bg).max(axis=2)
    if np.ptp(area, axis=2).max() < 12:
        merged = seed
    else:
        # Include pale and multicolored bands without matching a single hue.
        _, labels = cv2.connectedComponents((diff >= 16).astype(np.uint8))
        outer = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1], 0])
        near = np.unique(labels[grow(seed, radius+2) > 0])
        halo = np.isin(labels, np.setdiff1d(near, outer)) & (grow(seed, reach) > 0)
        merged = grow(seed, radius)
        merged[grow(halo.astype(np.uint8), 2) > 0] = 255
    for a, c, d, e in excluded:
        if d > left and e > top:
            merged[max(0, c-top):e-top, max(0, a-left):d-left] = 0
    if np.array_equal(merged, seed):
        return box, mask
    return (left, top, right, bottom), merged


def chromatic(style):
    ink = style.get("fg_color") or BLACK
    return max(ink) - min(ink) >= 35 and max(ink) >= 60


def restore_masks(image, original, regions, occupied):
    """Subtract successful repairs and new ink from the failed repair union."""
    from PIL import Image
    rollback = np.zeros((image.height, image.width), bool)
    for failed in (True, False):
        for footprint, failure in regions:
            if not footprint or failure != failed:
                continue
            (x, y, r, b), mask = footprint
            rollback[y:b, x:r][mask > 0] = failed
    for x, y, r, b in occupied:
        rollback[max(0, y):b, max(0, x):r] = False
    image.paste(original, (0, 0), Image.fromarray(rollback))
