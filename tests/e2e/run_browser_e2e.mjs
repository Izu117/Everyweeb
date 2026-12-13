import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { execFileSync, spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { createServer } from "node:http";
import { once } from "node:events";
import { createInterface } from "node:readline";
import { setTimeout as delay } from "node:timers/promises";

const require = createRequire(import.meta.url);
const here = import.meta.dirname;
const extension = resolve(here, "../../extension");
function playwright() {
  for (const name of [process.env.PLAYWRIGHT_CORE_PATH, "playwright-core"].filter(Boolean)) {
    try { return require(name); } catch {}
  }
  const root = execFileSync("npm", ["root", "-g"], { shell: process.platform === "win32" }).toString().trim();
  for (const path of ["playwright-core", "@playwright/cli/node_modules/playwright-core"]) {
    if (existsSync(join(root, path))) return require(join(root, path));
  }
  throw Error("Missing playwright-core");
}
const { chromium } = playwright();
const profiles = mkdtempSync(join(tmpdir(), "everyweeb-mv3-"));
const servers = [];
let context, child, base;
async function launch() {
  const browsers = [process.env.CHROMIUM_PATH, chromium.executablePath(),
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files/BraveSoftware/Brave-Browser/Application/brave.exe"].filter(p => p && existsSync(p));
  const errors = [];
  for (const headless of [true, false]) for (const executablePath of browsers) {
    try {
      context = await chromium.launchPersistentContext(join(profiles, String(errors.length)), {
        executablePath, headless: false, viewport: { width: 640, height: 560 },
        ignoreDefaultArgs: ["--disable-extensions"],
        args: [...(headless ? ["--headless=new"] : []), "--disable-extensions-except=" + extension,
          "--load-extension=" + extension, "--no-first-run", "--disable-gpu", "--enable-unsafe-extension-debugging",
          "--disable-background-networking", "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE localhost"]
      });
      const match = worker => worker.url().endsWith("/background.js") && worker.url().startsWith("chrome-extension:");
      let worker = context.serviceWorkers().find(match);
      if (!worker) {
        const cdp = await context.browser().newBrowserCDPSession();
        await cdp.send("Extensions.loadUnpacked", { path: extension }).catch(() => {});
        worker = context.serviceWorkers().find(match) ||
          await context.waitForEvent("serviceworker", { predicate: match, timeout: 4000 });
      }
      await worker.evaluate(serverUrl => chrome.storage.local.set({
        serverUrl, autoEnabledByHost: { "127.0.0.1": true }, targetLang: "vi"
      }), base);
      console.log("MV3", executablePath, headless, worker.url());
      return;
    } catch (e) {
      errors.push(e.message.slice(0, 300));
      await context?.close();
    }
  }
  throw Error("No MV3 worker " + errors.join("\n"));
}

async function listen(handle) {
  const s = createServer(handle);
  servers.push(s);
  s.listen(0, "127.0.0.1");
  await once(s, "listening");
  return "http://127.0.0.1:" + s.address().port;
}

try {
  const python = process.env.PYTHON || [
    "../../.venv/Scripts/python.exe", "../../venv/Scripts/python.exe",
    "../../.venv/bin/python", "../../venv/bin/python"
  ].map(path => resolve(here, path)).find(existsSync) || "python";
  child = spawn(python, [join(here, "mock_server_runner.py"), "--cache-dir", join(profiles, "cache")],
    { windowsHide: true, stdio: ["pipe", "pipe", "inherit"] });
  const lines = createInterface({ input: child.stdout });
  const [line] = await Promise.race([once(lines, "line"), once(child, "exit"),
    delay(15000, "timeout", { ref: false })]);
  assert.match(String(line), /^READY \d+$/);
  base = "http://127.0.0.1:" + line.split(" ")[1];
  await launch();
  const isHostAvScript = url => /^https?:\/\/[^/]*\.kaspersky-labs\.com\//i.test(url);
  await context.route(url => isHostAvScript(url.href), route =>
    route.fulfill({ status: 200, contentType: "application/javascript", body: "" })
  );
  const cross = await listen((req, res) => {
    res.writeHead(200, { "Content-Type": "image/svg+xml" });
    res.end('<svg xmlns="http://www.w3.org/2000/svg" width="360" height="420">' +
      '<rect width="360" height="420" fill="rgb(1,96,185)"/><rect y="150" width="360" height="180" fill="white"/>' +
      '<rect x="200" y="230" width="5" height="5" fill="rgb(1,22,77)"/></svg>');
  });
  const html = readFileSync(join(here, "reader_fixtures.html"));
  const reader = await listen((req, res) => {
    res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
    res.end(html);
  });
  const stats = () => fetch(base + "/test/stats").then(r => r.json());
  const profile = () => fetch(base + "/v1/profiler/traces").then(r => r.json());
  const errors = [];
  const fields = ("page_turn_detected canvas_first_paint canvas_stable capture_start capture_end " +
    "extension_queue_ms upload_ms download_ms overlay_decode_ms overlay_visible end_to_end_ms " +
    "server_queue_ms cache_lookup_ms decode_ms detect_ms bubble_detect_ms ocr_primary_ms " +
    "ocr_retry_ms ocr_retry_count style_ms translate_ms llm_retry_count redraw_ms lama_crop_count " +
    "typeset_ms webp_encode_ms").split(" ");
  const modes = ["tainted_canvas", "tiled_settle", "lookahead5", "repaint_same", "hud_canvas",
    "zoom_dpr", "near_identical", "rapid_turn", "canvas200", "img200"];
  for (const mode of modes) {
    errors.length = 0;
    const page = await context.newPage();
    page.setDefaultTimeout(12000);
    page.on("pageerror", err => errors.push(err.message));
    page.on("request", req => {
      const url = req.url();
      if (isHostAvScript(url)) return;
      const { protocol, hostname } = new URL(url);
      if (["data:", "blob:", "chrome-extension:"].includes(protocol)) return;
      if (!["127.0.0.1", "localhost"].includes(hostname)) errors.push("External request: " + url);
    });
    page.on("requestfailed", req => errors.push(`${req.method()} ${req.url()} ${req.failure()?.errorText}`));
    page.on("console", msg => {
      if (msg.type() === "error") errors.push(`${msg.location().url || page.url()} ${msg.text()}`);
    });
    const initial = await stats();
    const visible = async (id, index = 0) => {
      const result = await page.waitForFunction(([id, index]) => {
        const sample = overlay(index);
        return sample && sample[0] === id + ",22,77" && { sample, channel, trace: traces.at(-1) };
      }, [id, index]);
      const { sample, channel, trace } = await result.jsonValue();
      await result.dispose();
      assert.equal(sample[1], "17,201,73");
      assert.equal(sample[2], [mode === "near_identical" ? 1 : id, channel, 185].join());
      return trace;
    };
    try {
      await page.goto(reader + "/" + mode + "?cross=" + encodeURIComponent(cross));
      await page.bringToFront();
      if (mode === "tiled_settle") {
        await page.waitForFunction(() => performance.now() > 400);
        await page.evaluate(() => startTiles());
      }
      if (mode === "tainted_canvas") {
        await page.waitForSelector(".everyweeb-ready, .everyweeb-badge-error", { state: "attached" });
        if (await page.locator(".everyweeb-badge-error").count()) {
          // Some Chromium builds require an explicit action click for activeTab.
          const detail = await page.locator(".everyweeb-tooltip > span").textContent();
          const messages = ["en", "vi"].map(lang =>
            JSON.parse(readFileSync(join(extension, "_locales", lang, "messages.json"), "utf8")).errCanvasReadFailed.message);
          assert.ok(messages.includes(detail), detail);
          assert.equal((await stats()).calls, initial.calls);
          assert.equal(await page.locator(".everyweeb-ready").count(), 0);
          assert.equal(await page.evaluate(() => {
            try { pages[0].toDataURL(); } catch (e) { return e.name; }
          }), "SecurityError");
          await page.evaluate(() => { pages[0].width = 360; turn(2); });
          await visible(2);
          console.log("tainted_canvas: screenshot permission denied, clean repaint recovered");
        } else {
          await visible(1);
          assert.equal(await page.evaluate(() => {
            try { pages[0].toDataURL(); } catch (e) { return e.name; }
          }), "SecurityError");
        }
      } else if (mode === "rapid_turn") {
        for (let i = 0; i < 120 && (await stats()).calls === initial.calls; i++) await delay(25);
        assert.equal((await stats()).calls, initial.calls + 1);
        await page.evaluate(async () => {
          for (let i=2;i<=9;i++) { turn(i); await new Promise(r => setTimeout(r, 22)); }
        });
        await visible(9);
        await delay(400);
        assert.equal(await page.evaluate(() => traces.length), 1);
        await visible(9);
      } else {
        await visible(1);
      }
      if (mode === "tiled_settle") {
        assert.ok(await page.evaluate(() => traces[0].capture_start >= finished && traces[0].canvas_stable >= finished));
        assert.equal((await stats()).calls - initial.calls, 1);
      } else if (mode === "lookahead5") {
        for (let i=0; i<100 && (await stats()).calls < initial.calls+5; i++) await delay(50);
        assert.equal((await stats()).calls - initial.calls, 5);
        assert.equal(await page.evaluate(() => traces.length), 1);
        await page.evaluate(() => pages[4].scrollIntoView());
        assert.match((await visible(5,4)).cache_status, /^(ram|disk)_hit$/);
      } else if (mode === "repaint_same") {
        const before = (await profile()).summary.count;
        await page.evaluate(async () => {
          for (let i=0; i<6; i++) { turn(1); await new Promise(r => setTimeout(r, 140)); }
        });
        await visible(1);
        assert.equal((await profile()).summary.count, before);
      } else if (mode === "zoom_dpr") {
        await page.evaluate(() => {
          pages[0].width = 450;
          pages[0].style.width = "450px";
          turn(2);
        });
        assert.equal((await visible(2)).cache_miss_reason, "different_capture_geometry");
      } else if (mode === "near_identical") {
        await page.evaluate(() => turn(2));
        assert.equal((await visible(2)).cache_miss_reason, "different_image_bytes");
        assert.equal((await stats()).calls - initial.calls, 2);
      } else if (mode === "canvas200") {
        for (let id=2; id<=200; id++) {
          await page.evaluate(id => turn(id), id);
          await visible(id);
        }
        await page.evaluate(() => turn(1));
        assert.equal((await visible(1)).cache_status, "disk_hit");
        assert.equal((await stats()).calls - initial.calls, 200);
      } else if (mode === "img200") {
        for (let pass=0; pass<2; pass++) {
          if (pass) await page.reload();
          const before = (await stats()).calls;
          for (let i=0; i<200; i++) {
            await page.evaluate(i => pages[i].scrollIntoView(), i);
            await visible(i+1, i);
          }
          const info = await stats();
          assert.ok(info.evictions > 0);
          if (pass) {
            const hits = await page.evaluate(() => traces.filter(t => /^(ram|disk)_hit$/.test(t.cache_status)).length);
            assert.ok(hits >= 198);
            assert.equal(info.calls, before);
            console.log("img replay", hits, "/200");
          } else assert.equal(info.calls - initial.calls, 200);
          await validate(page);
        }
      }
      await validate(page);
      assert.deepEqual(errors, []);
      console.log("PASS", mode);
    } catch (e) {
      console.error("FAIL", mode, errors, await page.evaluate(() => ({
        count: traces.length, badges: [...document.querySelectorAll(".everyweeb-badge")].map(el => el.textContent).slice(0,3)
      })).catch(() => null));
      throw e;
    } finally {
      await page.close();
    }
  }
  async function validate(page) {
    const rows = await page.evaluate(() => traces);
    assert.equal(await page.evaluate(() => wrongOverlays), 0);
    assert.equal(await page.evaluate(() => Number(document.documentElement.dataset.ewTraceCount)), Math.min(100, rows.length));
    assert.ok(rows.length);
    assert.deepEqual(await page.evaluate(() => JSON.parse(document.documentElement.dataset.ewLastTrace)), rows.at(-1));
    for (const row of rows) {
      for (const k of fields) assert.ok(Number.isFinite(row[k]) && row[k] >= 0, k);
      assert.match(row.cache_status, /^(miss|ram_hit|disk_hit|hot_hit|inflight_hit)$/);
      assert.match(row.cache_miss_reason, /^(none|inflight_wait|ram_evicted|disk_missing|different_image_bytes|different_capture_geometry|different_settings|pipeline_revision|glossary_revision|never_prefetched)$/);
      assert.ok(Object.keys(row).every(k => fields.includes(k) || ["trace_id", "cache_status", "cache_miss_reason"].includes(k)));
      if (row.trace_id) assert.match(row.trace_id, /^[a-f0-9]{24}$/);
    }
    const last = rows.findLast(r => r.trace_id);
    assert.ok(last);
    for (let n=0;n<40;n++) {
      const server = (await profile()).traces.find(r => r.trace_id === last.trace_id);
      if (server?.end_to_end_ms === last.end_to_end_ms) return;
      await delay(50);
    }
    assert.fail("Client trace did not reach server");
  }
  console.log("PASS 10/10");
} finally {
  try { await context?.close(); } finally {
    await Promise.all(servers.map(s => new Promise(done => {
      s.close(done);
      s.closeAllConnections();
    })));
    if (child?.pid && child.exitCode == null && !child.signalCode) {
      const stopped = once(child, "exit");
      child.stdin.end("\n");
      await Promise.race([stopped, delay(4000, null, { ref: false })]);
      if (child.exitCode == null) { child.kill(); await stopped; }
    }
    rmSync(profiles, { recursive: true, force: true, maxRetries: 8, retryDelay: 150 });
  }
}
