"""Deterministic CPU golden scenes. No model weights, input pages or network."""
import base64
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app import server
from app.lettering import typeset_vi as typeset
from app.lettering import typeset_en
from app.vision import cg, fast_redraw, detector as v2


def banner(angle=19, color=(245, 55, 40)):
    rgb = np.full((180, 360, 3), (30, 150, 120), np.uint8)
    cv2.putText(rgb, "HELLO", (65, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 4)
    return cv2.warpAffine(rgb, cv2.getRotationMatrix2D((180, 90), angle, 1),
                          (360, 180), borderMode=cv2.BORDER_REPLICATE)


def styled_scene():
    rgb = np.full((150, 280, 3), (120, 130, 145), np.uint8)
    for n, color in [(10, (150, 160, 171)), (6, (178, 15, 100)), (3, (15, 15, 15))]:
        rgb[50-n:100+n, 60-n:220+n] = color
    rgb[50:100, 60:220] = np.linspace([255, 240, 70], [255, 155, 50], 50)[:, None]
    rgb[106:110, 95:216] = 30
    return rgb, (45, 35, 235, 115)


def skin_scene():
    y, x = np.indices((160, 260))
    shade = (x-105)**2/520 + (y-80)**2/180
    rgb = ([250, 188, 150] - shade[..., None]).astype(np.uint8)
    edge = x - (171 + (y-80)**2//240)
    rgb[edge >= 0] = [58, 32, 45]
    rgb[(edge >= 3) & (edge < 8)] = [133, 74, 60]
    raw = np.zeros(x.shape, np.uint8)
    raw[55:105, 65:76] = raw[55:105, 156:169] = 255
    rgb[raw > 0] = 255
    return rgb, raw, (50, 45, 190, 115)


def region_at(box, **kwargs):
    return SimpleNamespace(xyxy=box, lines=[v2.rect_quad(box)], **kwargs)


class GoldenScenes(unittest.IsolatedAsyncioTestCase):
    def test_tall_vertical_dialogue_without_bubble(self):
        region = SimpleNamespace(lines=[None]*3)
        box, size = (20, 20, 55, 310), (700, 500)
        for text in ("ちょっと待って", "本当なの", "そうだね",
                     "これは本当に長い縦書きのセリフだよ！", "こんな所で何してるの？",
                     "これは本当に長い縦書きのセリフだよ", "何してるの？"):
            with self.subTest(text=text):
                role = cg.classify(region, box, text, size)
                self.assertEqual(role, "narration")
        self.assertEqual(cg.classify(region_at(box), box, "新章", size), "free_text")
        self.assertEqual(cg.classify(region_at(box), box, "新しい冒険の始まり", size,
                                     style={"weight": 800}), "heading")

    async def test_skin_hair_shading_requires_crop_repair(self):
        rgb, raw, box = skin_scene()
        region = region_at(box)
        surface = fast_redraw.analyze_surface(rgb, box, raw)[0]
        self.assertIn(surface, ("textured", "curved_gradient"))
        layers = cg.segment_glyph_layers(rgb, box, raw, lines=region.lines)
        x, y, r, b = layers["box"]
        protected = layers["protected_mask"]
        self.assertTrue(protected[80-y, 175-x])  # Hair highlight beside the right stroke.
        repair = np.zeros_like(raw, bool)
        repair[y:b, x:r] = layers["repair_mask"]
        self.assertTrue(repair[raw > 0].all())
        lama = SimpleNamespace(inpaint=AsyncMock(side_effect=lambda im, *_: np.zeros_like(im)))
        out, stats = await fast_redraw.redraw_hybrid(rgb, [region], raw, lama, SimpleNamespace)
        lama.inpaint.assert_awaited_once()
        self.assertEqual(stats["crop_lama_count"], 1)
        self.assertEqual(stats["bubble_fill_count"], 0)
        np.testing.assert_array_equal(out[y:b, x:r][protected], rgb[y:b, x:r][protected])
        np.testing.assert_array_equal(out[~repair], rgb[~repair])
        self.assertFalse(out[repair].any())

    async def test_mixed_page_section_4_12(self):
        rgb = np.full((500, 640, 3), 145, np.uint8)
        raw = np.zeros(rgb.shape[:2], np.uint8)
        rgb[:160, :260], raw[:160, :260], skin = skin_scene()
        rgb[180:360, :360] = banner()
        rgb[180:330, 360:], _ = styled_scene()
        heading = (405, 215, 595, 295)
        bubble = (280, 10, 380, 150)
        rgb[10:150, 280:380] = 255
        rgb[:160, 400:] = [75, 140, 185]
        vertical, panel = (310, 35, 350, 125), (440, 50, 590, 110)
        raw[45:115, 325:335] = raw[70:90, 460:515] = 255
        rgb[45:115, 325:335] = rgb[70:90, 460:515] = 0
        gradient = (80, 400, 240, 460)
        rgb[360:] = np.linspace([70, 90, 110], [134, 154, 174], 640)
        raw[415:445, 95:225] = 255
        rgb[415:445, 95:225] = 255
        # Artistic ink overlaps the panel's detection and must survive repair.
        sfx = (530, 55, 585, 105)
        cv2.putText(rgb, "!!", (532, 95), cv2.FONT_HERSHEY_TRIPLEX, 1.3, (255, 190, 10), 3)
        raw[55:105, 530:585] = (rgb[55:105, 530:585, 0] == 255)*255
        self.assertTrue(raw[55:105, 530:585].any())
        regions = [region_at(vertical, bubble_box=bubble), region_at(panel), region_at(skin),
                   region_at(gradient)]
        self.assertEqual(fast_redraw.analyze_surface(rgb, vertical, raw, bubble_box=bubble)[0],
                         "white_bubble")
        self.assertEqual(fast_redraw.analyze_surface(rgb, panel, raw)[0], "flat")
        self.assertEqual(fast_redraw.analyze_surface(rgb, gradient, raw)[0], "linear_gradient")
        self.assertIn(fast_redraw.analyze_surface(rgb, skin, raw)[0], ("curved_gradient", "textured"))
        style = cg.estimate(rgb, heading, role="heading")
        self.assertEqual(style["fill_type"], "linear_gradient")
        self.assertEqual([s["color"] for s in style["stroke_layers"]], [[15]*3, [178, 15, 100]])
        self.assertGreater(style["glow_radius"], 0)
        self.assertGreater(style["shadow_offset"][1], 0)
        self.assertEqual(cg.classify(region_at(heading), heading, "Chapter One", (640, 500),
                                     style=style), "heading")
        self.assertEqual(cg.classify(regions[0], vertical, "何？", (640, 500)), "dialogue")
        candidates = v2.find_cg_text_candidates(rgb, [*regions, heading, sfx])
        tilted, = [c for c in candidates if c.xyxy[0] < 360 and 180 <= c.xyxy[1] < 360]
        self.assertAlmostEqual(cg.line_angle(tilted.lines[0]), -19, delta=2)
        x, y, r, b = tilted.xyxy
        self.assertGreater(rgb[y:b, x:r, 0][tilted.cg_seed > 0].mean(), 200)

        lama = SimpleNamespace(inpaint=AsyncMock(side_effect=lambda im, *_: np.zeros_like(im)))
        out, stats = await fast_redraw.redraw_hybrid(rgb, regions, raw, lama, SimpleNamespace,
                                                     protected_boxes=[sfx])
        self.assertEqual(stats["bubble_fill_count"], 2)
        self.assertEqual(stats["crop_lama_count"], 2)
        np.testing.assert_array_equal(out[80, 330], [255]*3)
        np.testing.assert_array_equal(out[80, 480], [75, 140, 185])
        np.testing.assert_array_equal(out[80, 160], [0]*3)
        np.testing.assert_array_equal(out[430, 160], [0]*3)
        np.testing.assert_array_equal(out[55:105, 530:585], rgb[55:105, 530:585])
        np.testing.assert_array_equal(out[180:360], rgb[180:360])

    async def test_narrow_white_bubble_without_bubble_box(self):
        rgb = np.full((160, 100, 3), 190, np.uint8)
        rgb[20:140, 20:66] = 10
        rgb[22:138, 22:64] = 255
        rgb[64:87, 35:50] = 0
        box = (22, 32, 64, 128)
        style = cg.estimate(rgb, box, (rgb[:, :, 0] == 0).astype(np.uint8))
        self.assertEqual(style["bg_color"], [255]*3)
        self.assertEqual(style["fg_color"], [0]*3)
        self.assertEqual(style["stroke_layers"], [])
        self.assertEqual(style["glow_radius"], 0)

        engine = server.LiveEngine(typeset.ROOT, next(iter(server.PROFILES.values())))
        raw = (rgb[:, :, 0] == 0).astype(np.uint8) * 255
        engine.vision = SimpleNamespace(detect=AsyncMock(return_value=([region_at(box)], raw)),
                                        read_ja=Mock(return_value="こんにちは"))
        engine.llama = SimpleNamespace(translate=AsyncMock(return_value={"b001": "Hello"}))
        result = await engine.translate_page(Image.fromarray(rgb), "ja", "fast_overlay", "auto", [])
        bubble, = result["bubbles"]
        self.assertEqual(bubble["region_class"], "dialogue")
        self.assertEqual(bubble["font_family"], "dialogue")
        for key in ("bg_color", "stroke_layers", "glow_radius"):
            self.assertEqual(bubble[key], style[key])

    def test_vertical_first_edge_keeps_crop_upright(self):
        image = Image.fromarray(banner())
        for drift in (-3, 0, 3):
            quad = [(80, 20), (80+drift, 140), (120+drift, 140), (120, 20)]
            crop = v2.crop_deskewed_polygon(image, quad)
            expected = image.crop((76+min(0, drift), 16, 124+max(0, drift), 144))
            np.testing.assert_array_equal(np.asarray(crop), np.asarray(expected))

    def test_surfaces(self):
        y, x = np.indices((100, 200))
        box, mask = (30, 30, 170, 70), np.ones((40, 140), np.uint8)
        for expected, field in [
            ("flat", x*0), ("linear_gradient", .15*x),
            ("curved_gradient", (x-100)**2/300+(y-50)**2/80),
            ("textured", x % 2*8), ("textured", ((x < 100) ^ (y < 50))*14)
        ]:
            rgb = (field[..., None]+[190, 140, 115]).astype(np.uint8)
            actual, color, _ = fast_redraw.analyze_surface(rgb, box, mask)
            self.assertEqual(actual, expected)
            if expected == "flat":
                np.testing.assert_array_equal(color, [190, 140, 115])
        rgb[:] = 255
        rgb[30:70, 30:170] = 0
        self.assertEqual(fast_redraw.analyze_surface(rgb, box, mask, bubble_box=(5, 5, 195, 95))[0],
                         "white_bubble")

    async def test_oversized_crop_preserves_full_region(self):
        for h, w in ((80, 700), (700, 80)):
            with self.subTest(height=h, width=w):
                rgb = np.zeros((h, w, 3), np.uint8)
                mask = np.zeros((h, w), np.uint8)
                mask[0, 0] = mask[-1, -1] = 255
                lama = SimpleNamespace(inpaint=AsyncMock(side_effect=lambda im, *_: np.full_like(im, 73)))
                out = await fast_redraw._inpaint_crop(rgb, (0, 0, w, h), mask, lama, SimpleNamespace, 512)
                image, scaled, config, size = lama.inpaint.await_args.args
                self.assertLessEqual(max(image.shape[:2]), 512)
                self.assertEqual(image.shape[:2], scaled.shape)
                self.assertEqual(sorted(scaled.shape), [200, 512])
                self.assertLessEqual(config.inpainting_size, 512)
                self.assertEqual(size, config.inpainting_size)
                self.assertEqual(scaled[:100, :100].max(), 255)
                self.assertEqual(scaled[-100:, -100:].max(), 255)
                np.testing.assert_array_equal(out, np.full_like(rgb, 73))

    async def test_exact_repair_support(self):
        rgb = np.full((140, 260, 3), (155, 100, 90), np.uint8)
        rgb += (np.arange(260)//5).astype(np.uint8)[None, :, None]
        raw = np.zeros(rgb.shape[:2], np.uint8)
        raw[50:90, 52:63] = raw[50:90, 185:196] = 255
        rgb[raw > 0] = 255
        rgb[54:85, 100:111] = [15, 5, 40]
        box = (40, 40, 205, 100)
        region = SimpleNamespace(xyxy=box, lines=[v2.rect_quad(box)])
        excluded = [(54, 58, 60, 64)]
        layers = cg.segment_glyph_layers(rgb, box, raw, excluded)
        a, c, d, e = layers["box"]
        self.assertTrue(layers["protected_mask"][65-c, 105-a])
        self.assertFalse((layers["protected_mask"] & layers["repair_mask"]).any())
        mask = np.zeros_like(raw)
        mask[c:e, a:d] = layers["repair_mask"]
        footprints = {}
        lama = SimpleNamespace(inpaint=AsyncMock(side_effect=lambda im, *_: np.zeros_like(im)))
        out, stats = await fast_redraw.redraw_hybrid(rgb, [region], raw, lama, SimpleNamespace,
                                                     protected_boxes=excluded, repair_masks=footprints)
        self.assertEqual(stats["crop_lama_count"], 1)
        self.assertEqual(sum(stats["surface_counts"].values()), 1)
        np.testing.assert_array_equal(out[mask == 0], rgb[mask == 0])
        self.assertTrue(np.all(out[mask > 0] == 0))
        np.testing.assert_array_equal(footprints[id(region)][1], layers["repair_mask"])

    def test_double_keyline_shadow_glow_gradient(self):
        rgb, box = styled_scene()
        style = cg.estimate(rgb, box, role="heading")
        json.dumps(style)
        self.assertEqual(style["fill_type"], "linear_gradient")
        self.assertEqual([s["color"] for s in style["stroke_layers"]], [[15]*3, [178, 15, 100]])
        self.assertGreater(style["shadow_offset"][1], 0)
        self.assertGreater(style["glow_radius"], 0)
        self.assertGreater(style["confidence"], .5)
        masks = cg.segment_glyph_layers(rgb, box)
        self.assertFalse(masks["glow_mask"][[0, -1]].any())
        self.assertFalse(masks["glow_mask"][:, [0, -1]].any())
        self.assertTrue(masks["core_mask"].any())
        self.assertFalse((masks["core_mask"] & masks["stroke_mask"]).any())
        ink = Image.new("L", (140, 70))
        ImageDraw.Draw(ink).rectangle((12, 9, 128, 60), fill=255)
        tile = typeset.layered_tile(ink, dict(style, bg_color=[0]*3), (255,)*3, (0,)*3, 1)
        self.assertGreater(len(tile.getcolors(100000)), 100)
        self.assertTrue(tile.getbbox())
        for layer in style["stroke_layers"]:
            self.assertIn(tuple(layer["color"]) + (255,), set(tile.getdata()))
        self.assertIsNone(typeset.layered_tile(Image.new("L", ink.size), style, "white", "black", 1).getbbox())
        self.assertEqual(cg.line_angle([(1, 2)]), 0)

    def test_roles_and_vietnamese(self):
        region = SimpleNamespace(lines=[None]*3)
        vertical = (20, 20, 55, 310)
        self.assertNotEqual(cg.classify(region, vertical, "新章", (700, 500)), "heading")
        self.assertEqual(cg.classify(region, vertical, "新章", (700, 500),
                                     style={"weight": 800}), "heading")
        self.assertEqual(cg.classify(region, (20, 20, 410, 150), "Long chapter name", (700, 500),
                                     style={"weight": 800}), "heading")
        for text, cues, expected in [("BÙM!!", {}, "shout"), ("ừ...", {}, "whisper"),
                                     ("[OK]", {}, "ui_label"), ("abc", {"slant_deg": 14}, "handwriting")]:
            self.assertEqual(cg.font_profile("free_text", text, cues), expected)
        letters = "ĂÂÊÔƠƯĐÀÁÃÈÉÌÍÒÓÕÙÚÝ"+ "".join(map(chr, range(0x1ea0, 0x1efa)))
        letters += letters.lower()
        samples = dict(zip(server.TARGET_LANGUAGES, ("Hello", letters, "¡Sí!", "Olá", "Hai", "Ça", "Grüße", "Привет")))
        symbols = {ord("★")}
        latin = set(range(128)) | set(map(ord, "".join(list(samples.values())[:-1])))
        def coverage(name):
            if name == typeset.SYMBOL_FALLBACK:
                return symbols
            if name == "Nunito.ttf":
                return latin | set(map(ord, samples["ru"]))
            return latin if name != typeset.SFX_DISPLAY_FONT else set(range(128))

        with patch.object(typeset, "coverage", side_effect=coverage), patch.object(
                typeset.Path, "is_file", lambda path: path.name != "custom-dialogue.ttf"), patch.dict(
                typeset.os.environ, EVERYWEEB_DIALOGUE_FONT=""):
            for lang, text in samples.items():
                main = typeset.active_dialogue_font(target_lang=lang)
                self.assertEqual(main, "Nunito.ttf" if lang == "ru" else typeset.DEFAULT_DIALOGUE_FONT)
                for profile in typeset.PROFILES:
                    family = typeset.font_for(text + "★", profile, family=main)
                    self.assertIsNotNone(family)
                    self.assertLessEqual(set(map(ord, text)), coverage(family))
            self.assertIsNone(typeset.font_for("☃"))
            with patch.object(typeset.Path, "is_file", return_value=True):
                self.assertEqual(typeset.font_for("Chào", "heading"), "custom-dialogue.ttf")
                with patch.dict(typeset.os.environ, EVERYWEEB_DIALOGUE_FONT="local.ttf"):
                    self.assertEqual(typeset.font_for("Chào", "heading"), "local.ttf")
                    self.assertEqual(typeset.font_for("ABC", "sfx"), typeset.SFX_DISPLAY_FONT)

    def test_white_fallback_profile(self):
        bubble = dict(region_class="dialogue", font_family="ui_label")
        for surface in ("white_box", "white_bubble"):
            with patch.object(typeset, "active_dialogue_font", return_value="Nunito.ttf"), patch.object(
                    typeset, "font_for", return_value=None) as choose:
                item = dict(bubble, text="Привет", layout={"container": surface})
                typeset_en.fit_live_fallback(None, None, item, [], target_lang="ru")
                choose.assert_called_once_with("Привет", "dialogue", family="Nunito.ttf")
        self.assertEqual(typeset_en._font_profile(bubble, "artwork"), "ui_label")

    def test_proposals_and_rectification(self):
        for angle, color in ((19, (245, 55, 40)), (-19, (255,)*3)):
            rgb = banner(angle, color)
            candidates = v2.find_cg_text_candidates(rgb, [])
            self.assertEqual(len(candidates), 1)
            quad = candidates[0].lines[0]
            self.assertAlmostEqual(cg.line_angle(quad), -angle, delta=2)
            crop = v2.crop_deskewed_polygon(Image.fromarray(rgb), quad)
            self.assertGreater(crop.width, 3*crop.height)
            self.assertFalse(v2.find_cg_text_candidates(rgb, candidates))
        self.assertGreater(len(list(v2.contrast_crops(Image.fromarray(banner())))), 2)
        rng = np.random.default_rng(12)
        for field in [np.full_like(rgb, 215), rng.integers(0, 256, rgb.shape, dtype=np.uint8),
                      np.broadcast_to(np.arange(180, dtype=np.uint8)[:, None, None], rgb.shape)]:
            self.assertFalse(v2.find_cg_text_candidates(field, []))

    def test_batch_retry_reaches_chroma(self):
        image = Image.fromarray(banner())
        proposal, = v2.find_cg_text_candidates(np.asarray(image), [])
        model = Mock()
        model.ocr.side_effect = [[""], [""], [""], [("こんにちは", .97)]]
        reader = SimpleNamespace(model=model, processor=None)
        result = v2.HayaiOcrEngine.read_batch(reader, image, [proposal.xyxy],
                                               quads=proposal.lines, batch_size=8)
        self.assertEqual(result, ["こんにちは"])
        for call in model.ocr.call_args_list:
            self.assertEqual(call.kwargs["batch_size"], 8)
            crop, = call.args[0]
            self.assertGreater(crop.width, 3*crop.height)

    def test_grouping_separates_caption(self):
        boxes = [(10, 15, 110, 37), (15, 45, 102, 55), (120, 20, 142, 112)]
        regions = [SimpleNamespace(xyxy=b, lines=[v2.rect_quad(b)]) for b in boxes]
        result = v2.group_regions_by_bubbles(regions, {"bubbles": [(0, 0, 150, 120)]}, 150, 120)
        self.assertEqual(len(result), 3)

    async def test_pass2_split_kanji_slots(self):
        rgb = np.full((100, 180, 3), 140, np.uint8)
        for x in (45, 70, 95):
            rgb[40:45, x:x+16] = rgb[47:52, x:x+16] = 255
        proposal, = v2.find_cg_text_candidates(rgb, [])
        self.assertEqual(cv2.connectedComponents(proposal.cg_seed)[0]-1, 6)
        self.assertEqual(proposal.glyph_count, 3)
        for read, expected in [("日本語", True), ("日本", False), ("日", False)]:
            with self.subTest(read=read):
                engine = server.LiveEngine(typeset.ROOT, next(iter(server.PROFILES.values())))
                engine.vision = SimpleNamespace(detect=AsyncMock(return_value=([], None)),
                                                read_ja=Mock(return_value=read))
                engine.llama = SimpleNamespace(translate=AsyncMock(return_value={"b001": "Japanese"}))
                result = await engine.translate_page(Image.fromarray(rgb), "ja", "fast_overlay",
                                                     "auto", [], region_trace=True)
                self.assertEqual(result["regions"][0]["reason"],
                                 "pass2_recovered" if expected else "partial_pass2")
                self.assertEqual(bool(result["bubbles"]), expected)

    async def test_pass2_live_accepts_only_complete_read(self):
        for read, expected in [("こんにちは", True), ("こん", False), (("こんにちは", .51), False)]:
            engine = server.LiveEngine(typeset.ROOT, next(iter(server.PROFILES.values())))
            engine.vision = SimpleNamespace(detect=AsyncMock(return_value=([], None)), read_ja=Mock(return_value=read))
            engine.llama = SimpleNamespace(translate=AsyncMock(return_value={"b001": "Xin chào"}))
            result = await engine.translate_page(Image.fromarray(banner()), "ja", "fast_overlay", "auto", [], region_trace=True)
            json.dumps(result)
            self.assertEqual(result["regions"][0]["reason"] == "pass2_recovered", expected)
            self.assertEqual(bool(result["bubbles"]), expected)
            self.assertEqual(engine.llama.translate.await_count, int(expected))
            if not expected:
                engine.vision.inpainter_config = SimpleNamespace
                engine.vision.inpaint = AsyncMock()
                result = await engine.translate_page(Image.fromarray(banner()), "ja", "web_redraw",
                                                     "auto", [], image_format="PNG")
                engine.vision.inpaint.assert_not_awaited()
                with Image.open(io.BytesIO(base64.b64decode(result["image_base64"]))) as output:
                    np.testing.assert_array_equal(np.asarray(output), banner())

    async def test_unsafe_sfx_stays_intact(self):
        box = (25, 20, 65, 60)
        rgb = np.full((80, 110, 3), 120, np.uint8)
        rgb[:, ::2] = 130
        raw = np.zeros(rgb.shape[:2], np.uint8)
        raw[35:45, 40:50] = 255
        lines = [v2.rect_quad(box)]
        bubble = dict(region_class="sfx")
        self.assertTrue(cg.unsafe_repair({**bubble, **cg.estimate(rgb, box, raw, lines=lines)}))
        lama = SimpleNamespace(inpaint=AsyncMock())
        repaired, _ = await fast_redraw.redraw_hybrid(rgb, [SimpleNamespace(xyxy=box, lines=lines)],
                                                       raw, lama, SimpleNamespace, roles=["sfx"])
        lama.inpaint.assert_not_awaited()
        np.testing.assert_array_equal(repaired, rgb)

        engine = server.LiveEngine(typeset.ROOT, next(iter(server.PROFILES.values())))
        engine.vision = SimpleNamespace(detect=AsyncMock(return_value=([region_at(box, is_free_text=True)], raw)),
                                        read_ja=Mock(return_value="ドキドキ"))
        engine.llama = SimpleNamespace(translate=AsyncMock())
        with patch.object(server, "is_sfx_candidate", return_value=True), patch.object(
                server, "lookup_sfx", return_value="Thump"):
            result = await engine.translate_page(Image.fromarray(rgb), "ja", "fast_overlay", "auto", [],
                                                 region_trace=True)
        self.assertEqual(result["regions"][0]["reason"], "low_repair_confidence")
        self.assertEqual(result["bubbles"][0]["sfx_mode"], "keep")
        engine.llama.translate.assert_not_awaited()

    def test_overlap_only_success_and_actual_ink_survive(self):
        original = Image.new("RGB", (60, 40), "white")
        plate = np.full((40, 60, 3), 70, np.uint8)
        rendered = Image.fromarray(plate)
        rendered.putpixel((13, 12), (9, 8, 7))
        mask = np.full((20, 25), 255, np.uint8)
        failed = cg.pack_mask((5, 5, 30, 25), mask)
        success = ((22, 5, 47, 25), mask)
        cg.restore_masks(rendered, original, [(failed, True), (success, False)], [(10, 10, 20, 20)], plate=plate)
        expected = plate.copy()
        expected[5:25, 5:22] = 255
        expected[12, 13] = (9, 8, 7)
        np.testing.assert_array_equal(np.asarray(rendered), expected)
