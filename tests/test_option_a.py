"""Offline synthetic canvas, recognition and repair tests."""
import json
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from PIL import Image

from app import server
from app.runtime import ROOT
from app.vision import cg, detector, fast_redraw
from app.lettering import typeset_vi as typeset


class CanvasTests(unittest.TestCase):
    def test_extension(self):
        ext = ROOT / "extension"
        manifest = json.loads((ext / "manifest.json").read_text(encoding="utf8"))
        self.assertIn("activeTab", manifest["permissions"])
        for filename in ("content.js", "background.js", "page_bridge.js"):
            subprocess.run(["node", "--check", str(ext / filename)], check=True)
        self.assertIn('targetLang: "en"', (ext / "background.js").read_text(encoding="utf8"))

    def test_screenshot_independent_scales_and_centered_bars(self):
        subprocess.run(["node", "-"], input="""
const assert = require('node:assert/strict');
const src = require('fs').readFileSync('extension/content.js','utf8');
const captureBounds=()=>[100,40,500,240,0,.1,1,.5,800,400];
const record={img:{isConnected:true},layer:{style:{setProperty(){}}}};
const requestAnimationFrame=fn=>fn(), syncLayer=()=>{}, sampleCanvasSignature=()=> 'painted';
const send=async()=>({ok:true,dataUrl:'mock'}), encodeCanvas=c=>[c.width,c.height];
class Image {naturalWidth=1600; naturalHeight=600; async decode(){}}
const ctx={
  drawImage(shot,...args){assert.deepEqual(args,[200,60,800,300,0,0,800,300])},
  getImageData(x,y,width,height){
    const data=new Uint8Array(width*height*4);
    data.fill(80,80*4,(800-80)*4);
    return {width,data};
  }, putImageData(){}
};
const document={createElement:()=>({getContext:()=>ctx})};
const capture=eval('('+src.slice(src.indexOf('async function captureCanvasRegion'),
  src.indexOf('async function readUrlInPage'))+')');
capture(record).then(size=>{
  assert.deepEqual(size,[640,300]);
  assert.deepEqual(record.segment,{x:.1,y:.1,w:.8,h:.5});
});
""", text=True, cwd=ROOT, check=True, timeout=10)

    def test_visible_segment_and_tainted_repaint(self):
        # Execute the extension functions against a synthetic clipped, padded DOM canvas.
        subprocess.run(["node", "-"], input="""
const assert = require('node:assert/strict');
const src = require('fs').readFileSync('extension/content.js','utf8');
const section = (from,to) => src.slice(src.indexOf(from),src.indexOf(to,src.indexOf(from)));
const innerWidth=1000,innerHeight=500, window={innerWidth,innerHeight}, location={href:'same'};
const getComputedStyle=()=>new Proxy({}, {get:()=> '5px'});
const canvas={width:800,height:1200,offsetWidth:820,offsetHeight:1220,closest:()=>null,
  ownerDocument:{defaultView:window},getBoundingClientRect:()=>({left:90,top:-210,width:820,height:1220})};
const paintEpoch=new WeakMap(), SIGNATURE_SIZE=32;
const document={createElement:()=>{throw {name:'SecurityError'}}};
eval(section('  function pageRect','  function isInViewport')+
     section('  function captureBounds','  async function captureCanvasRegion')+
     section('  let signatureCanvas','  function resetCanvasRecord')+
     'assert.deepEqual(captureBounds(canvas).slice(0,8),[100,0,900,500,0,1/6,1,5/12]);'+
     'const sig=sampleCanvasSignature(canvas);paintEpoch.set(canvas,1);'+
     'assert.notEqual(sampleCanvasSignature(canvas),sig);');
""", text=True, cwd=ROOT, check=True, timeout=10)


class RedrawTests(unittest.IsolatedAsyncioTestCase):
    async def test_gentle_gradient(self):
        rgb = np.full((120, 200, 3), (90, 60, 110), np.uint8)
        rgb += (np.arange(200)//5).astype(np.uint8)[None, :, None]
        box = (30, 40, 170, 70)
        region = SimpleNamespace(xyxy=box, lines=[detector.rect_quad(box)])
        lama = SimpleNamespace(inpaint=AsyncMock(side_effect=lambda image, *_: image))
        _, counts = await fast_redraw.redraw_hybrid(rgb, [region], None, lama, SimpleNamespace)
        self.assertEqual(counts["bubble_fill_count"], 0)
        lama.inpaint.assert_awaited_once()

    async def test_uniform_purple_halo_is_not_background(self):
        rgb = np.full((120, 180, 3), (45, 65, 80), np.uint8)
        rgb[31:89, 41:139] = (98, 41, 170)
        rgb[40:80, 50:130] = 255
        raw = np.zeros(rgb.shape[:2], np.uint8)
        raw[40:80, 50:130] = 255
        box = (50, 40, 130, 80)
        protected = (130, 34, 140, 80)
        regions = [SimpleNamespace(xyxy=b, lines=[detector.rect_quad(b)]) for b in (box, protected)]
        lama = SimpleNamespace(inpaint=AsyncMock(side_effect=lambda im, *_: np.full_like(im, (45, 65, 80))))
        repaired, stats = await fast_redraw.redraw_hybrid(rgb, regions, raw, lama, SimpleNamespace,
                                                           roles=["heading", "title"])
        self.assertEqual(stats["crop_lama_count"], 1)
        np.testing.assert_array_equal(repaired[34:80, 130:140], rgb[34:80, 130:140])
        np.testing.assert_array_equal(repaired[88, 80], [45, 65, 80])

    async def test_glow_failure_restores_whole_render_and_sfx(self):
        from unittest.mock import patch
        import io
        import base64
        rgb = np.full((180, 260, 3), (45, 65, 80), np.uint8)
        rgb[40:140, 42:218] = (98, 41, 170)
        rgb[60:120, 62:198] = 255
        raw = np.zeros(rgb.shape[:2], np.uint8)
        raw[60:120, 62:198] = 255
        box = (62, 60, 198, 120)
        region = SimpleNamespace(xyxy=box, lines=[detector.rect_quad(box)])
        lama = SimpleNamespace(inpaint=AsyncMock(side_effect=lambda im, *_: np.full_like(im, (45, 65, 80))))
        masks = {}
        repaired, _ = await fast_redraw.redraw_hybrid(rgb, [region], raw, lama, SimpleNamespace, repair_masks=masks)
        self.assertFalse(np.array_equal(repaired[41, 90], rgb[41, 90]))
        original = Image.fromarray(rgb)
        bubble = dict(box=box, id="b1", text="test", is_sfx=False)
        def fail(image, bubbles, **kwargs):
            bubbles[0]["render_warning"] = "forced"
        with patch.object(typeset, "letter_page", fail):
            encoded, warnings = server.LiveEngine._encode_image(
                SimpleNamespace(assets_root=ROOT), original, repaired, "ja", [(bubble, region)], [], [],
                target_lang="vi", repair_masks=masks)
        self.assertIn("b1", warnings)
        np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded)))), rgb)
        sfx = dict(bubble, is_sfx=True, sfx_mode="replace")
        with patch.object(server, "render_sfx_items", return_value={"b1"}):
            encoded, warnings = server.LiveEngine._encode_image(
                SimpleNamespace(assets_root=ROOT), original, repaired, "ja", [], [], [],
                [(sfx, region)], raw, repair_masks=masks)
        self.assertIn("b1", warnings)
        np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded)))), rgb)

    def test_white_color_and_long_heading(self):
        for surface in ("white_bubble", "white_box"):
            for color in ([140, 20, 35], [255, 165, 60], [5, 5, 5]):
                layout = {"stroke_px": 0}
                typeset.apply_style(layout, {"fg_color": color, "bg_color": [255]*3}, surface)
                ink = layout["ink"]
                if max(color) == 5:
                    self.assertEqual(ink, "#111111")
                    continue
                self.assertGreaterEqual(cg.contrast(ink, [255]*3), 4.5)
                self.assertGreater(max(ink)-min(ink), 35)
        layout = {"stroke_px": 2.5}
        typeset.apply_style(layout, {"fg_color": [140, 20, 35], "outline_color": [240, 245, 255]}, "white_box")
        self.assertEqual(layout["outline"], (240, 245, 255))
        for n in (1, 2):
            self.assertEqual(cg.classify(SimpleNamespace(lines=[None]*n), (30, 30, 650, 160),
                                         "A very long heading", (700, 900)), "heading")


    def test_atomic_paint(self):
        image = Image.new("RGB", (50, 50), "white")
        before = image.tobytes()
        layout = dict(runs=[("A", 0, 0), ("B", 0, 10)], ink_boxes=[(0, 0, 30, 10), (0, 10, 30, 20)])
        def draw(image, _, line, x, y, box, layout):
            image.paste("black", box)
            if line == "B":
                raise OSError("failed paint")
        with patch.object(typeset, "paint_line", draw):
            self.assertFalse(typeset.paint_layout(image, None, layout))
        self.assertEqual(image.tobytes(), before)

    def test_hayai_mixed_and_retries(self):
        engine = object.__new__(detector.HayaiOcrEngine)
        engine.processor = None
        engine.model = Mock()
        engine.model.ocr.side_effect = [[{"text": "声"}, ("字", .98), "Ah!", ("低", .2)], [""], ["音"]]
        result = engine.read_batch(Image.new("RGB", (40, 40), "purple"), [(5, 5, 35, 35)] * 4)
        self.assertEqual(result, ["声", "字", "Ah!", "音"])
        self.assertEqual(engine.model.ocr.call_count, 3)

    def test_successful_neighbor_and_ink_survive_rollback(self):
        original = Image.new("RGB", (12, 12), "white")
        painted = Image.new("RGB", original.size, "black")
        masks = [(((0, 0, 12, 12), np.ones((12, 12), bool)), True),
                 (((4, 2, 9, 7), np.ones((5, 5), bool)), False)]
        cg.restore_masks(painted, original, masks, [(0, 0, 2, 2)])
        expected = np.full((12, 12, 3), 255, dtype=np.uint8)
        expected[2:7, 4:9] = 0
        expected[:2, :2] = 0
        np.testing.assert_array_equal(np.asarray(painted), expected)

    async def test_trace_and_interjection_pipeline(self):
        engine = object.__new__(server.LiveEngine)
        engine.assets_root = ROOT
        engine.profile = server.PROFILES["rtx_8gb"]
        engine.sfx_map = engine.en_sfx_map = engine.sfx_candidates = {}
        engine.en_glossary = engine.vi_glossary = engine.custom_glossary = {}
        engine.llama = SimpleNamespace(translate=AsyncMock(return_value={"b001": "Oh!"}))
        box = (30, 20, 100, 60)
        region = SimpleNamespace(xyxy=box, lines=[detector.rect_quad(box)], bubble_box=(10, 10, 110, 70))
        engine.vision = SimpleNamespace(detect=AsyncMock(return_value=([region], None)),
                                        read_ja=lambda *_: "Ah!", inpainter_config=SimpleNamespace)
        image = Image.new("RGB", (120, 80), "white")
        with patch.object(server, "_read_missed_white_bubble_strips", AsyncMock()):
            result = await engine.translate_page(image, "ja", "web_redraw", "auto", [], region_trace=True)
        self.assertEqual(result["regions"][0]["region_class"], "dialogue")
        self.assertEqual(result["bubbles"][0]["src"], "Ah!")
        self.assertIn("webp_encode_ms", result["timings"])
