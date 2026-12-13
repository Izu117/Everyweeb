"""Synthetic pre-encode pixel, typography and rollback regressions."""
from collections import Counter
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw

from unittest.mock import patch
from PIL import ImageFont

from app import server
from app.lettering import typeset_en, typeset_vi as typeset
from app.vision import cg, fast_redraw, detector as v2_vision

COUNTS = dict(white_flat_bubble=8, gradient=8, skin_hair_texture_shading=10,
              multicolor_outline_glow=10, heading_ui_panel=8, rotated_vertical=6,
              artistic_sfx=5, mixed_style_page=5)
WORDS = ["Không thể tin nổi!", "Ước gì cậu ấy ở đây", "Đẹp quá!", "Đừng bỏ cuộc!"]


def lab(rgb):
    c = np.asarray(rgb, float) / 255
    c = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055)**2.4)
    xyz = c @ np.array([[.4124564, .2126729, .0193339], [.3575761, .7151522, .119192],
                        [.1804375, .072175, .9503041]]) / [.95047, 1, 1.08883]
    d = 6 / 29
    x, y, z = np.moveaxis(np.where(xyz > d**3, np.cbrt(xyz), xyz / (3*d*d) + 4/29), -1, 0)
    return np.stack((116*y-16, 500*(x-y), 200*(y-z)), axis=-1)


def de00(first, second):
    l1, a1, b1 = np.moveaxis(np.asarray(first, float), -1, 0)
    l2, a2, b2 = np.moveaxis(np.asarray(second, float), -1, 0)

    def ratio(c):
        return np.sqrt(c**7 / (c**7 + 25**7))

    g = .5 * (1 - ratio((np.hypot(a1, b1) + np.hypot(a2, b2)) / 2))
    a1, a2 = a1*(1+g), a2*(1+g)
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    h1, h2 = np.degrees(np.arctan2(b1, a1)) % 360, np.degrees(np.arctan2(b2, a2)) % 360
    achromatic = c1*c2 == 0
    diff, total = h2-h1, h1+h2
    dh = np.where(achromatic, 0, np.where(abs(diff) <= 180, diff, diff-360*np.sign(diff)))
    h = np.where(achromatic, total, np.where(abs(diff) <= 180, total/2,
                                            total/2 + np.where(total < 360, 180, -180)))
    c, l = (c1+c2)/2, (l1+l2)/2
    cos = lambda v: np.cos(np.radians(v))
    t = 1-.17*cos(h-30)+.24*cos(2*h)+.32*cos(3*h+6)-.20*cos(4*h-63)
    dl = (l2-l1)/(1+.015*(l-50)**2/np.sqrt(20+(l-50)**2))
    dc = (c2-c1)/(1+.045*c)
    dh = 2*np.sqrt(c1*c2)*np.sin(np.radians(dh/2))/(1+.015*c*t)
    rt = -2*ratio(c)*np.sin(np.radians(60*np.exp(-((h-275)/25)**2)))
    return np.sqrt(dl*dl+dc*dc+dh*dh+rt*dc*dh)


class CpuLama:
    async def inpaint(self, rgb, mask, *_):
        return cv2.inpaint(rgb, mask, 3, cv2.INPAINT_NS)


def fixtures():
    for category, count in COUNTS.items():
        for i in range(count):
            yield category, i, scene(category, i)


def scene(kind, i):
    y, x = np.indices((320, 360))
    plate = np.full((*x.shape, 3), (198, 208, 218), np.uint8)
    box = (48, 32, 312, 146)
    role, fg = "heading", (18+i, 17, 30)
    angle = 0
    vertical = False
    if kind == "white_flat_bubble":
        role = "dialogue"
        tint = (255, 255, 255) if i < 3 else (255, 250-i, 236-i)
        cv2.ellipse(plate, (180, 89), (177, 86), 0, 0, 360, tint, -1)
        if i % 2:
            cv2.fillPoly(plate, [np.array([[60, 110], [32, 170], [125, 135]])], tint)
    elif kind == "gradient":
        u = [x/359, y/180, (x/359+y/180)/2, (1-x/359+y/180)/2][i % 4]
        stops = [[255, 160, 110], [250, 226, 140], [240, 160, 180]] if i < 4 else [
            [100, 162, 240], [170, 242, 230], [200, 150, 250]]
        plate[:] = np.stack([np.interp(u, [0, .5, 1], c) for c in zip(*stops)], -1)
    elif kind == "skin_hair_texture_shading":
        shade = (x-135-i*6)**2/600 + (y-85)**2/200
        plate[:] = np.clip([253, 190, 164] - shade[..., None], 0, 255)
        if i % 3 == 1:
            plate[(x % 6 < 2) & (y % 5 < 2)] = (148, 78, 81)
        if i >= 3:
            hair = x > 240-i*10+(y-80)**2/320
            plate[hair] = (53, 35, 58)
            plate[hair & ((x+y//4) % 12 < 3)] = (104, 60, 80)
    elif kind == "heading_ui_panel":
        dark = i % 2
        plate[10:170, 15:345] = 47 if dark else 233
        fg = (250, 245, 238) if dark else fg
        cv2.rectangle(plate, (21, 15), (339, 164), (150, 95, 47), 2+i//2)
        vertical = i in (2, 3)
    elif kind == "rotated_vertical":
        vertical = i >= 4
        angle = 0 if vertical else [-17, -9, 11, 18][i]
    elif kind == "artistic_sfx":
        role = "sfx"
        if i >= 3:
            plate[:] = np.random.default_rng(i).integers(40, 210, plate.shape, dtype=np.uint8)
    elif kind == "mixed_style_page":
        plate[:180] = np.linspace([210, 100+i*9, 125], [160, 245, 213], 360)
        cv2.circle(plate, (330, 84), 16, (125, 30, 90), -1)
    plate[200:] = 248
    plate[181:195] = (18+i, 72, 212)  # protected artwork and page fingerprint
    core = np.zeros(x.shape, np.uint8)
    if vertical:
        box = (153, 18, 207, 160)
        # Two ideographs, drawn by strokes independently of host CJK fonts.
        for top in (32, 95):
            cv2.rectangle(core, (164, top), (195, top+42), 255, 4)
            cv2.line(core, (164, top+21), (195, top+21), 255, 4)
        cv2.line(core, (179, 95), (179, 137), 255, 4)
    else:
        cv2.putText(core, "BOOM" if role == "sfx" else "TEXT", (92+i, 111), 0, 2.1, 255, 6)
    matrix = cv2.getRotationMatrix2D((180, 88), angle, 1)
    core = cv2.warpAffine(core, matrix, (360, 320), flags=cv2.INTER_NEAREST)
    quad = cv2.transform(np.array([v2_vision.rect_quad(box)], np.float32), matrix)[0]
    primary = SimpleNamespace(xyxy=box, lines=[quad], styled=True,
                              bubble_box=(4, 3, 356, 175) if role == "dialogue" else None)
    rgb = plate.copy()
    colorful = kind in ("multicolor_outline_glow", "artistic_sfx")
    if colorful:
        fg = (255, 180+i*6, 30)
        rgb[np.roll(core, (8, 11), (0, 1)) > 0] = (60, 35, 68)
        for n, color in [(17+i%3*2, (70, 245, 240)), (13, (174, 32, 112)), (7, (24, 15, 40))]:
            rgb[cv2.dilate(core, np.ones((n, n), np.uint8)) > 0] = color
    rgb[core > 0] = fg
    raw = np.any(rgb != plate, axis=-1).astype(np.uint8)*255
    sibling = (42, 212, 318, 300)
    second = SimpleNamespace(xyxy=sibling, lines=[v2_vision.rect_quad(sibling)], bubble_box=(12, 204, 348, 316))
    cv2.putText(raw, "NEXT", (106, 274), 0, 1.7, 255, 5)
    rgb[(raw > 0) & (y > 200)] = 20
    return plate, rgb, core, raw, [primary, second], role, fg, colorful


def offline_font():
    # Use the system font cmap and rasterizer, without downloading project assets.
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            font = ImageFont.truetype(name, 20)
        except OSError:
            continue
        if {ord(c) for c in "".join(WORDS) if c.isalpha()} <= typeset.coverage(font.path):
            return font.path
    raise RuntimeError("A local Vietnamese-capable TrueType font is required")


class Golden60(unittest.IsolatedAsyncioTestCase):
    def test_reference_pairs(self):
        self.assertAlmostEqual(de00([50, 2.6772, -79.7751], [50, 0, -82.7485]), 2.0425, places=4)
        self.assertAlmostEqual(de00([50, 0, 0], [50, -1, 2]), 2.3669, places=4)
        self.assertAlmostEqual(de00(lab([255]*3), lab([0]*3)), 100, places=3)

    async def test_golden(self):
        family = offline_font()
        self.enterContext(patch.object(typeset, "SYMBOL_FALLBACK", family))
        self.enterContext(patch.object(typeset, "font_for", return_value=family))
        counts, bg, ink, rendered_ink, residual = Counter(), [], [], [], []
        for kind, i, data in fixtures():
            with self.subTest(category=kind, index=i):
                clean, rgb, core, raw, regions, role, fg, colorful = data
                main, sibling = regions
                box = main.xyxy
                layers = cg.segment_glyph_layers(rgb, box, raw, lines=main.lines)
                self.assertFalse((layers["protected_mask"] & layers["repair_mask"]).any())
                surface, *_ = fast_redraw.analyze_surface(rgb, box, raw, bubble_box=main.bubble_box)
                style = cg.estimate(rgb, box, core, lines=main.lines, role=role)
                self.assertEqual(cg.classify(main, box, "文字", (360, 320), sfx=role == "sfx", style=style), role)
                masks = {}
                repaired, _ = await fast_redraw.redraw_hybrid(
                    rgb, regions, raw, CpuLama(), SimpleNamespace, roles=[role, "dialogue"],
                    protected_boxes=[(0, 181, 360, 195)], repair_masks=masks)
                support = np.zeros(raw.shape, bool)
                for region in regions:
                    (a, b, c, d), selected = masks[id(region)]
                    support[b:d, a:c] |= selected
                allowed = cv2.dilate(raw, np.ones((61, 61), np.uint8)) > 0
                self.assertFalse(np.any((rgb != repaired).any(2) & ~(allowed & support)))
                np.testing.assert_array_equal(repaired[181:195], clean[181:195])
                source = raw > 0
                ratio = np.all(repaired[source] == rgb[source], axis=1).mean()
                self.assertLess(ratio, .02)
                residual.append(ratio)
                if kind == "white_flat_bubble":
                    self.assertIn(surface, ("flat", "white_bubble"))
                    selected = core > 0
                    error = np.median(de00(lab(repaired[selected]), lab(clean[selected])))
                    self.assertLessEqual(error, 3)
                    bg.append(error)
                if not colorful:
                    error = de00(lab(style["fg_color"]), lab(fg))
                    self.assertLessEqual(error, 5)
                    ink.append(error)
                original = Image.fromarray(rgb)
                items = [server._lettering_bubble(dict(id=str(n), box=r.xyxy, region_class=label,
                         text=WORDS[(i+n) % len(WORDS)]), r, original.size, "ja")
                         for n, (r, label) in enumerate(zip(regions, (role, "dialogue")))]
                for item in items:
                    family = typeset.font_for(item["text"], item["region_class"])
                    self.assertTrue(family)
                    self.assertFalse({ord(c) for c in item["text"] if c.isalpha()} - typeset.coverage(family))
                if kind == "white_flat_bubble":
                    english = dict(items[1], text="Next")
                    preview = Image.fromarray(repaired)
                    self.assertTrue(typeset_en.fit_live_fallback(preview, repaired, english, [], [(0, 181, 360, 195)]))
                    np.testing.assert_array_equal(np.asarray(preview)[:195], repaired[:195])
                    self.assertTrue(np.any(np.asarray(preview)[195:] != repaired[195:]))
                items[0].update(style)
                if box[2] - box[0] < 100:
                    items[0]["text"] = "Ở"
                success = Image.fromarray(repaired)
                typeset.letter_page(success, items, clean_plate=True, protected=[(0, 181, 360, 195)])
                for n, item in enumerate(items):
                    self.assertTrue(item["layout"]["rendered"], item.get("render_warning"))
                    for _, top, _, bottom in item["layout"]["ink_boxes"]:
                        self.assertTrue(bottom <= 181 if n == 0 else top >= 195)
                painted = np.any(np.asarray(success) != repaired, axis=2)
                self.assertTrue(painted[:181].any() and painted[195:].any())
                self.assertFalse(painted[181:195].any())
                permitted_ink = np.zeros_like(painted)
                for item in items:
                    layout = item["layout"]
                    missing = {ord(c) for c in item["text"] if c.isalpha()} - typeset.coverage(layout["font"])
                    self.assertFalse(missing)
                    for x, y, r, b in layout["ink_boxes"]:
                        permitted_ink[y:b, x:r] = True
                self.assertFalse(np.any(painted & ~permitted_ink))
                if not colorful:
                    # Repaint a coverage stencil so the much wider keyline cannot dominate the ink median.
                    stencil = Image.new("RGB", success.size)
                    layout = dict(items[0]["layout"], ink=(255,)*3, outline=(0,)*3)
                    for (line, x, y), bounds in zip(layout["runs"], layout["ink_boxes"]):
                        typeset.paint_line(stencil, ImageDraw.Draw(stencil), line, x, y, bounds, layout)
                    coverage = np.asarray(stencil)[..., 0]
                    self.assertGreater(coverage.max(), 128)
                    pixels = np.asarray(success)[coverage >= .98 * coverage.max()]
                    rendered_ink.append(np.median(de00(lab(pixels), lab(fg))))
                # Force one real layout failure, keep the sibling's actual rendered pixels.
                items[0]["text"] = ""
                rendered = Image.fromarray(repaired)
                typeset.letter_page(rendered, items, clean_plate=True, protected=[(0, 181, 360, 195)])
                self.assertIn("render_warning", items[0])
                self.assertTrue(items[1]["layout"]["rendered"])
                before = np.asarray(rendered)
                letters = np.any(before != repaired, axis=2)
                self.assertTrue(letters.any())
                self.assertFalse(letters[:200].any())
                cg.restore_masks(rendered, original, [(masks[id(main)], True), (masks[id(sibling)], False)],
                                 items[1]["layout"]["ink_boxes"], plate=repaired)
                final = np.asarray(rendered)
                np.testing.assert_array_equal(final[:200], rgb[:200])
                np.testing.assert_array_equal(final[200:], before[200:])
                counts[kind] += 1
        self.assertEqual(counts, COUNTS)
        self.assertEqual(sum(counts.values()), 60)
        self.assertLessEqual(np.median(rendered_ink), 5)
        print(f"Golden60 rendered DE00={np.median(rendered_ink):.3f} bg DE00={np.median(bg):.3f} fg DE00={np.median(ink):.3f} "
              f"worst residual={max(residual):.3%}")
