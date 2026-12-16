const fs = require("node:fs");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const read = file => fs.readFileSync("extension/" + file + ".js", "utf8");
for (const file of ["content", "background", "popup"]) assert.match(read(file), /model: "auto"/);
const source = read("content");
const background = read("background");
function between(text, first, last) {
  const start = text.indexOf(first), end = text.indexOf(last, start);
  assert.ok(start >= 0 && end > start);
  return text.slice(start, end);
}
const revoked = [];
let id = 0;
const env = {
  assert, Blob, atob, URL: { createObjectURL: () => String(++id), revokeObjectURL: url => revoked.push(url) },
  performance: { now: () => 100 }, setTimeout: (callback, ms) => ({ callback, ms }),
  sampleCanvasSignature: img => img.sig, records: new Map(), pump() {},
  activeJobs: new Set([{priority: "prefetch"}]), MAX_CONCURRENT: 2, queue: [{priority: "prefetch"}],
};
vm.runInNewContext([
  between(source, "const CANVAS_SETTLE_MAX_MS", "const HREF_WATCH_MS"),
  between(source, "function scheduleSettle", "function checkCanvasSignatures"),
  between(background, "function takeNextJob", "function drain"),
  `
  for(let i = 0; i < 10; i++) storeHot(i, {image_base64: "AQID"}, "image/webp");
  assert.equal(hot.size, 7);
  clearHot();
  assert.equal(takeNextJob(), null);
  queue.push({priority:"high"});
  assert.equal(takeNextJob().priority, "high");
  const record = {img: {sig:"new"}, canvasPendingSig:"old", turnStarted:0};
  records.set(record.img,record);
  scheduleSettle(record);
  assert.equal(record.canvasSettleTimer.ms, 100);
  record.canvasSettleTimer.callback();
  assert.equal(record.canvasPendingSig, "new");
  assert.equal(record.canvasSig, undefined);
  record.canvasSettleTimer.callback();
  assert.equal(record.canvasSig, "new");
  `
].join("\n"), env);
assert.deepEqual(revoked, Array.from({length:10}, (_, i) => String(i + 1)));

// Idle canvases are never read back while auto and manual translation are both off.
vm.runInNewContext(between(source, "const tracksCanvas", "function scheduleSettle") + `
  let samples = 0;
  function sampleCanvasSignature() { samples++; return "same"; }
  const record = {img: {}, status: "idle", canvasSig: "stale"};
  checkCanvasRecord(record);
  assert.equal(samples, 0);
  assert.equal(record.canvasSig, null);
  for (const active of [{manual: true}, {waitManual: true}, {status: "done"}, {layer: {}}])
    checkCanvasRecord({img: {}, status: "idle", canvasSig: "same", ...active});
  assert.equal(samples, 4);
  autoEnabled = true;
  checkCanvasRecord({img: {}, status: "idle", canvasSig: "same"});
  autoEnabled = false;
  pretranslateActive = true;
  checkCanvasRecord({img: {}, status: "idle", canvasSig: "same"});
  assert.equal(samples, 6);
`, { assert, clearTimeout() {}, autoEnabled: false, pretranslateActive: false });

assert.match(background, /case "CACHE_SCOPE":\s*return reply\(callServer\("\/cache\/scope"/);
vm.runInNewContext(between(source, "const CANVAS_SETTLE_MAX_MS", "const HREF_WATCH_MS") + `
  let scope = "first";
  const send = async () => ({ok: true, data: {cache_scope: scope}});
  (async () => {
    const record = { isCanvas: true, canvasSig: "same", img: {
      width: 1, height: 1, getContext: () => ({getImageData: () => ({data: new Uint8Array(4)})})
    }};
    updateGlossaryRevision();
    updateScope(scope);
    const first = await frameKey(record);
    assert.ok(first);
    storeHot(first, {image_base64: "AQID"}, "image/webp");
    assert.equal(await verifiedFrameKey(record), first);
    record.hotFrame = {sig: "same", key: first};
    scope = "second";
    const second = await verifiedFrameKey(record);
    assert.ok(second);
    assert.notEqual(first, second);
    assert.equal(hot.size, 0);
    storeHot(second, {image_base64: "AQID"}, "image/webp");
    chapterGlossary.name = "corrected";
    updateGlossaryRevision();
    assert.notEqual(await frameKey(record), second);
    assert.equal(hot.size, 0);
    const third = await frameKey(record);
    storeHot(third, {image_base64: "AQID"}, "image/webp");
    scope = "";
    assert.equal(await verifiedFrameKey(record), null);
    assert.equal(hot.size, 0);
  })()
`, { ...env, crypto: require("node:crypto").webcrypto, settings: {}, chapterPathKey: () => "/chapter",
  chapterGlossary: { name: "old" } }).catch(error => { console.error(error); process.exitCode = 1; });

// A frame clipped inside another scaled frame must stay inside both viewports.
const parent = { innerWidth: 400, innerHeight: 200 };
const outer = { clientLeft: 0, clientTop: 0, offsetWidth: 400, offsetHeight: 200,
  getBoundingClientRect: () => ({ left: 20, top: 30, width: 800, height: 300 }) };
const inner = { clientLeft: 0, clientTop: 0, offsetWidth: 300, offsetHeight: 150,
  getBoundingClientRect: () => ({ left: -30, top: 10, width: 300, height: 150 }) };
const win = {};
Object.assign(parent, { parent: win, frameElement: outer });
const child = { innerWidth: 300, innerHeight: 150, parent, frameElement: inner };
const canvas = { ownerDocument: { defaultView: child },
  getBoundingClientRect: () => ({left: 10, top: 10, width: 100, height: 80}) };
const rect = vm.runInNewContext(between(source, "function pageRect", "function isInViewport") +
  "pageRect(canvas)", { window: win, canvas });
assert.deepEqual([rect.left, rect.top, rect.width, rect.height], [-20, 60, 200, 120]);
assert.deepEqual([...rect.clip], [20, 45, 560, 270]);

const notifications = [];
class Context {
  constructor() { this.canvas = { isConnected: true, width: 800, dispatchEvent: e => notifications.push(e.type) }; }
  drawImage() { return 11; }
}
const bridgeWindow = {CanvasRenderingContext2D: Context, document: {}};
bridgeWindow.top = {document: {}};
const frames = [];
vm.runInNewContext(read("page_bridge"), {
  window: bridgeWindow, requestAnimationFrame: cb => frames.push(cb), Event: class {constructor(type) {this.type=type;}}
});
const ctx = new Context();
assert.equal(ctx.drawImage(), 11);
ctx.drawImage();
assert.equal(frames.length, 1);
frames.shift()();
assert.deepEqual(notifications, ["everyweeb-paint"]);
