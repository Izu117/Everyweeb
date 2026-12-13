"""CPU-only source analysis and bounded glyph repair. All colors are RGB."""

import base64

import cv2
import numpy as np

ROLES = {"dialogue", "narration", "free_text", "heading", "title", "sfx", "uncertain"}
BLACK, WHITE = [0] * 3, [255] * 3


def classify(region, box, text, size, *, sfx=False, cover=False, style=None):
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
    style = style or {}
    styled = (styled or getattr(region, "styled", False) or style.get("styled")
              or style.get("bold") or style.get("outlined")
              or style.get("stroke_layers") or style.get("stroke_color")
              or style.get("fill_type") == "linear_gradient" or style.get("weight", 0) >= 700)
    vertical = b-y >= 2.2*(r-x) and b-y >= .28*size[1]
    if prominent and styled and (vertical or r-x >= .24*size[0] or lines > 1):
        return "heading"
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


def font_profile(role, text="", style=None):
    style = style or {}
    if role in ("sfx", "title"):
        return "sfx" if role == "sfx" else "heading"
    if text.endswith(("!", "！")) and (style.get("weight", 400) >= 650 or text.endswith(("!!", "！！"))):
        return "shout"
    if text.endswith(("...", "…")) and style.get("weight", 400) <= 500:
        return "whisper"
    if abs(style.get("slant_deg", 0)) >= 10:
        return "handwriting"
    if text.startswith(("(", "（", "[", "【")) or (role == "free_text" and len(text) <= 8):
        return "ui_label"
    return role if role in ("heading", "narration", "whisper", "shout", "handwriting", "ui_label") else "dialogue"


def _mode(pixels):
    keys = (pixels.astype(np.int32)//16) @ [256, 16, 1]
    return np.median(pixels[keys == np.bincount(keys).argmax()], axis=0).astype(int)


def line_angle(line):
    points = np.asarray(line)
    if points.size < 4:
        return 0.0
    first, second = points.reshape(-1, 2)[:2]
    dx, dy = second - first
    return float((np.degrees(np.arctan2(dy, dx))+90) % 180-90)


def estimate(rgb, box, raw_mask=None, *, lines=(), role=None, ring_pixels=None):
    layers = segment_glyph_layers(rgb, box, raw_mask, lines=lines, ring_pixels=ring_pixels)
    x, y, r, b = layers["box"]
    area = rgb[y:b, x:r]
    bg = layers["local_bg"]
    if bg is None:
        bg = np.median(np.concatenate(border(rgb, box, 12)), axis=0).astype(int)
    core, stroke, glow = (layers[k+"_mask"] for k in ("core", "stroke", "glow"))
    fg = _mode(area[core]).tolist() if core.any() else [17]*3
    stops, rings = [fg], []
    weight, slant = 400, 0.
    if core.any():
        yy, xx = np.where(core)
        height = max(1, int(np.ptp(yy))+1)
        thick = cv2.distanceTransform(core.astype(np.uint8), cv2.DIST_L2, 5)
        weight = int(np.clip(350+2000*np.percentile(thick[core], 90)/height, 400, 900))
        # Median component shear avoids interpreting line spacing as italic.
        count, ids, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8))
        shears = []
        for i, (a, c, w, h, n) in enumerate(stats[1:129], 1):
            if h >= .6*height and n >= 12:
                m = cv2.moments((ids[c:c+h, a:a+w] == i).astype(np.uint8))
                shears.append(-m["mu11"]/max(1, m["mu02"]))
        if shears:
            slant = float(np.clip(np.degrees(np.arctan(np.median(shears))), -25, 25))
        colors = area[core]
        top, mid, bottom = [np.median(colors[group], axis=0) for group in
                            np.array_split(np.argsort(yy), 3)] if len(yy) >= 6 else [bg]*3
        if height >= 6 and abs(top-bottom).max() >= 24 and abs(mid-(top+bottom)/2).max() < 18:
            stops = [top.astype(int).tolist(), bottom.astype(int).tolist()]
        distance = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
        remaining = stroke.copy()
        for _ in range(2):
            if remaining.sum() < max(3, .002*core.sum()):
                break
            near = remaining & (distance <= distance[remaining].min()+1)
            color = _mode(area[near])
            same = remaining & (abs(area-color).max(axis=2) <= 32)
            width = float(np.percentile(distance[same], 90)-distance[same].min()+1)
            rings.append(dict(color=color.tolist(), width_px=round(width, 2)))
            remaining &= ~same
    offset = shadow = halo = None
    radius = 0
    if glow.any() and core.any():
        dark = glow & (area.mean(axis=2) < bg.mean()-22)
        if dark.any():
            delta = np.mean(np.where(dark), axis=1)-np.mean(np.where(core), axis=1)
            if np.linalg.norm(delta) > 1.5:
                offset = np.clip(np.rint(delta[::-1]*.5), -12, 12).astype(int).tolist()
                shadow = _mode(area[dark]).tolist()
                glow = glow & ~dark
        if glow.any():
            halo = _mode(area[glow]).tolist()
            radius = int(np.ceil(np.percentile(distance[glow], 95)))
    confidence = layers["repair_confidence"]
    return dict(bg_color=bg.tolist(), fg_color=fg, stroke_color=rings[0]["color"] if rings else None,
                font_family=font_profile(role or "dialogue"), weight=weight, slant_deg=slant,
                fill_type="linear_gradient" if len(stops) == 2 else "solid", fill_colors=stops,
                stroke_layers=rings, shadow_offset=offset, shadow_color=shadow,
                glow_radius=radius, glow_color=halo, rotation_deg=line_angle(lines[0]) if len(lines) else 0.,
                confidence=confidence, repair_confidence=confidence)


def segment_glyph_layers(rgb, box, raw_mask=None, excluded=(), lines=(), *, bubble_box=None, ring_pixels=None):
    """Grow within a glyph-scaled band. Reject components reaching the outer border."""
    x, y, r, b = box
    h, w = rgb.shape[:2]
    sizes = [np.ptp(np.asarray(line).reshape(-1, 2), axis=0).min() for line in lines if np.size(line) >= 4]
    glyph = np.median(sizes) if sizes else min(r-x, b-y)
    reach = int(np.clip(round(.48*glyph), 8, 26))
    pad = reach + 4
    left, top, right, bottom = max(0, x-pad), max(0, y-pad), min(w, r+pad), min(h, b+pad)
    area = rgb[top:bottom, left:right]
    seed = np.zeros(area.shape[:2], np.uint8)
    window = np.s_[y-top:b-top, x-left:r-left]
    if raw_mask is not None:
        local = raw_mask[y:b, x:r] if raw_mask.shape[:2] != (b-y, r-x) else raw_mask
        seed[window] = local > 0

    def grow(src, amount):
        return cv2.dilate(src, np.ones((2*amount+1,)*2, np.uint8))

    # A padded border can cross a narrow bubble wall into the surrounding art.
    local_bg = None
    if all(edge.min() >= 235 for edge in border(rgb, box, 0)):
        if ring_pixels is None and seed.any():
            ring_pixels = area[grow(seed, 5) > grow(seed, 1)]
        if ring_pixels is not None and ring_pixels.size and ring_pixels.min() >= 235:
            local_bg = np.median(ring_pixels, axis=0).astype(int)
    if local_bg is not None:
        bg = center = local_bg.astype(np.float32)
    else:
        # Estimate a plane so smooth gradients do not join the glyph to the border.
        north, south, west, east = [np.median(edge, axis=0).astype(np.float32)
                                    for edge in border(rgb, box, pad)]
        center = (north + south + west + east) / 4
        dx = np.linspace(-.5, .5, area.shape[1], dtype=np.float32)
        dy = np.linspace(-.5, .5, area.shape[0], dtype=np.float32)
        bg = center + dx[:, None]*(east-west) + dy[:, None, None]*(south-north)
    diff = abs(area-bg).max(axis=2)
    if not seed.any():
        seed[window] = diff[window] >= 38
    protected = np.zeros_like(seed, bool)
    for a, c, d, e in excluded:
        if d > left and e > top:
            protected[max(0, c-top):e-top, max(0, a-left):d-left] = True
    if bubble_box is not None:
        a, c, d, e = map(int, bubble_box)
        yy, xx = np.ogrid[top:bottom, left:right]
        protected |= ((xx < a) | (xx >= d) | (yy < c) | (yy >= e)) & (seed == 0)
    seed[protected] = 0
    # Reject artwork connected to the crop perimeter. Only grow from actual seeds.
    _, labels = cv2.connectedComponents(((diff >= 12) & ~protected).astype(np.uint8))
    outside = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1], 0])
    linked = np.setdiff1d(np.unique(labels[seed > 0]), outside)
    connected = np.isin(labels, linked) & (grow(seed, reach) > 0)
    # Dense alternating artwork can form a single closed component around a seed.
    if connected.any() and np.median(abs(cv2.Laplacian(area, cv2.CV_32F))[connected]) > 75:
        connected &= seed > 0
    protected |= (labels > 0) & ~connected & (seed == 0)
    support = connected | (seed > 0)
    core = seed > 0
    stroke = glow = np.zeros_like(core)
    confidence = 0.
    if core.any():
        depth = cv2.distanceTransform(seed, cv2.DIST_L2, 5)
        deep = depth >= np.percentile(depth[core], 80)
        center_color = _mode(area[deep])
        # A vertical fill ramp can have very different colors at its endpoints.
        yy = np.where(deep)[0]
        ramp = np.repeat(center_color[None, :], len(seed), axis=0)
        if np.ptp(yy) >= 4:
            lo, hi = np.percentile(yy, [25, 75])
            first, last = (_mode(area[deep][subset]) for subset in (yy <= lo, yy >= hi))
            if hi > lo and abs((first+last)/2-np.median(area[deep], axis=0)).max() < 25:
                t = (np.arange(len(seed))-yy[yy <= lo].mean())/(yy[yy >= hi].mean()-yy[yy <= lo].mean())
                ramp = np.clip(first+t[:, None]*(last-first), 0, 255)
        similar = (abs(area-ramp[:, None]).max(axis=2) < 40) | (abs(area-center_color).max(axis=2) < 30)
        core = support & similar
        if not core.any():
            core = seed > 0
        fringe = support & ~core
        dist = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
        # Symmetric, high-contrast rings precede the soft or displaced fringe.
        for _ in range(2):
            band = fringe & (dist <= max(3, glyph*.36)) & (diff >= 45)
            if not band.any():
                break
            color = _mode(area[band & (dist <= dist[band].min()+1)])
            ring = band & (abs(area-color).max(axis=2) < 35)
            # A displaced shadow may share the inner keyline color beyond a second ring.
            bins = np.bincount(np.ceil(dist[ring]).astype(int))
            occupied = np.flatnonzero(bins)
            gaps = np.flatnonzero(np.diff(occupied) > 1)
            if gaps.size:
                ring &= dist <= occupied[gaps[0]]
            if not ring.any():
                break
            drift = np.mean(np.where(ring), axis=1)-np.mean(np.where(core), axis=1)
            if np.linalg.norm(drift) > max(2, glyph*.12) and color.mean() < center.mean():
                break
            stroke = stroke | ring
            fringe &= ~ring
        glow = fringe & connected
        glow[[0, -1], :] = False
        glow[:, [0, -1]] = False
        core |= fringe & ~glow & (seed > 0)
        separation = min(1., float(np.median(diff[core]))/65)
        consistency = float((similar | stroke)[seed > 0].mean())
        margin = float(connected[seed > 0].mean())
        confidence = separation*(.15+.85*consistency)*(.35+.65*margin)
    repair = (core | stroke | glow) & ~protected
    return dict(box=(left, top, right, bottom), local_bg=local_bg, core_mask=core, stroke_mask=stroke,
                glow_mask=glow, protected_mask=protected, repair_mask=repair,
                repair_confidence=float(confidence))


def expand_mask(rgb, box, mask, excluded=(), lines=()):
    layers = segment_glyph_layers(rgb, box, mask, excluded, lines)
    a, c, d, e = layers["box"]
    if np.ptp(rgb[c:e, a:d], axis=2).max() < 12:
        return box, np.where(layers["protected_mask"][box[1]-c:box[3]-c, box[0]-a:box[2]-a], 0, mask)
    return layers["box"], layers["repair_mask"].astype(np.uint8)*255


def unsafe_repair(item):
    return (item.get("region_class") in ("uncertain_artwork", "sfx") or item.get("uncertain_artwork", False)) and (
        item.get("repair_confidence", 1.) < .25)


def chromatic(style):
    ink = style.get("fg_color") or BLACK
    return max(ink) - min(ink) >= 35 and max(ink) >= 60


def pack_mask(box, mask):
    ok, png = cv2.imencode(".png", mask)
    if not ok:
        raise ValueError("Cannot encode repair mask")
    return [list(map(int, box)), base64.b64encode(png).decode("ascii")]


def restore_masks(image, original, regions, occupied, *, plate=None):
    """Subtract successful repairs and new ink from the failed repair union."""
    from PIL import Image
    rollback = np.zeros((image.height, image.width), bool)
    for failed in (True, False):
        for footprint, failure in regions:
            if not footprint or failure != failed:
                continue
            (x, y, r, b), mask = footprint
            if isinstance(mask, str):
                mask = cv2.imdecode(np.frombuffer(base64.b64decode(mask), np.uint8), 0)
            rollback[y:b, x:r][mask > 0] = failed
    for x, y, r, b in occupied:
        bounds = np.s_[max(0, y):b, max(0, x):r]
        if plate is None:
            rollback[bounds] = False
        else:
            # An ink rectangle also encloses counters and inter-word space.
            patch = np.asarray(image.crop((max(0, x), max(0, y), min(image.width, r), min(image.height, b))))
            rollback[bounds] &= np.all(patch == plate[bounds], axis=2)
    image.paste(original, (0, 0), Image.fromarray(rollback))
