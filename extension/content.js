// Everyweeb content script: detects manga pages, requests local translation, and draws overlays.

(() => {
  const MIN_NATURAL_WIDTH = 350;
  const MIN_NATURAL_HEIGHT = 400;
  const MIN_RENDERED_SIZE = 200;
  const PREFETCH_COUNT = 5;
  const PRETRANSLATE_INFLIGHT = 2;
  const BRIDGE_REQ_TYPE = "EVERYWEEB_CHAPTER_URLS_REQ";
  const BRIDGE_RES_TYPE = "EVERYWEEB_CHAPTER_URLS_RES";
  const BRIDGE_TIMEOUT_MS = 200;
  const CANVAS_SETTLE_MAX_MS = 850;
  const CANVAS_TURN_CHECK_MS = 32;
  const hot = new Map();
  let cacheScope = "";
  let glossaryRevision = "";
  const receipts = new Map();
  const ready = new Set();
  const targetKey = (record) => record.isCanvas ? record.img : normalizeHttpUrl(record.src);

  function clearHot() {
    for (const entry of hot.values()) URL.revokeObjectURL(entry.url);
    hot.clear();
  }

  function updateScope(scope) {
    const next = typeof scope === "string" ? scope : "";
    if (cacheScope !== next) clearHot();
    cacheScope = next;
  }

  function updateGlossaryRevision() {
    const next = JSON.stringify(Object.entries(chapterGlossary).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0));
    if (glossaryRevision !== next) clearHot();
    glossaryRevision = next;
  }

  function storeHot(key, result, mime) {
    const raw = atob(result.image_base64.split(",").pop());
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; ++i) bytes[i] = raw.charCodeAt(i);
    const url = URL.createObjectURL(new Blob([bytes], { type: mime }));
    if (hot.has(key)) URL.revokeObjectURL(hot.get(key).url);
    hot.delete(key);
    const { image_base64, regions, ...metadata } = result;
    hot.set(key, { ...metadata, url, cached: true });
    while (hot.size > 7) {
      const oldest = hot.keys().next().value;
      const expired = hot.get(oldest).url;
      URL.revokeObjectURL(expired);
      for (const rec of records.values()) {
        if (rec.status === "done" && rec.overlay?.src === expired && !isInViewport(rec.img)) {
          removeLayer(rec);
          rec.status = "warm";
        }
      }
      hot.delete(oldest);
    }
    return url;
  }

  const captureGeometry = img => `${img.offsetWidth}x${img.offsetHeight}@${globalThis.devicePixelRatio || 1}`;

  async function frameKey(record) {
    // A sampled signature only schedules work. Reuse requires exact RGBA.
    const img = record.img;
    try {
      let canvas = img;
      if (!record.isCanvas) {
        canvas = document.createElement("canvas");
        canvas.width = img.naturalWidth;
        canvas.height = img.naturalHeight;
        canvas.getContext("2d").drawImage(img, 0, 0);
      }
      const { width, height } = canvas;
      const pixels = canvas.getContext("2d").getImageData(0, 0, width, height).data;
      const digest = await crypto.subtle.digest("SHA-256", pixels);
      return JSON.stringify([chapterPathKey(), settings.language, settings.model, settings.llmUrl, settings.llmModel,
        settings.targetLang, settings.sfxMode, cacheScope, glossaryRevision, width, height,
        record.isCanvas ? captureGeometry(img) : "", ...new Uint8Array(digest)]);
    } catch {
      return null; // Cross-origin and WebGL frames use the server's byte identity.
    }
  }

  async function verifiedFrameKey(record) {
    // A canvas probe can predate a server restart or a glossary edit.
    const probe = record.hotFrame;
    record.hotFrame = null;
    let key = null;
    if (cacheScope) {
      key = probe && probe.sig === record.canvasSig && hot.has(probe.key) ? probe.key : await frameKey(record);
      if (!key || !hot.has(key)) return key;
    }
    const reply = await send({ type: "CACHE_SCOPE" });
    updateScope(reply?.ok && reply.data?.cache_scope);
    if (!cacheScope) return null;
    return hot.has(key) ? key : frameKey(record);
  }

  function rememberReceipt(target, result) {
    const body_sha = result.cache_body_sha || result.body_sha;
    if (!target || !body_sha) return;
    ready.delete(target);
    receipts.set(target, { body_sha, capture_geometry: isCanvas(target) ? captureGeometry(target) : undefined,
      context_hash: result.context_hash, glossary_revision: result.glossary_revision });
  }

  async function verifyResidency() {
    const entries = [...receipts];
    ready.clear();
    for (let i = 0; i < entries.length; i += 256) {
      const chunk = entries.slice(i, i + 256);
      const reply = await send({ type: "CACHE_CHECK", pages: chunk.map(([, receipt]) => receipt),
        settings: { language: settings.language, model: settings.model, target_lang: settings.targetLang,
          llm_url: settings.llmUrl, llm_model: settings.llmModel, sfx_mode: settings.sfxMode, mode: "web_redraw" } });
      chunk.forEach(([key, receipt], index) => {
        if (receipts.get(key) === receipt && reply?.data?.pages?.[index]?.ready) ready.add(key);
      });
    }
  }
  const SIGNATURE_SIZE = 32;
  const BLANK_RANGE = 6; // per-channel spread under which a sampled canvas counts as empty
  const PAGE_TURN_KEYS = new Set(["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space", "PageUp", "PageDown"]);
  const CONTEXT_LIMIT = 10;
  const VIEW_MARGIN = "200px";
  const SCAN_THROTTLE_MS = 200;
  const DROP_COOLDOWN_MS = 1500;
  const BADGE_FLASH_MS = 2500;
  const LAYER_TAG = "everyweeb-layer";
  const OVERLAY_CLASS = "everyweeb-overlay-img";
  const IMAGE_MIMES = new Set(["image/webp", "image/png", "image/jpeg", "image/gif"]);
  const IMAGE_DATA_URL = /^data:image\/(webp|png|jpeg|gif);base64,/i;
  const HREF_WATCH_MS = 1000;

  const records = new Map(); // <img> or <canvas> -> record (the field is still called `img`)
  const awaitingLoad = new WeakSet();
  const hostRefCount = new Map();
  const host = location.hostname;
  let settings = {
    serverUrl: "",
    autoEnabledByHost: {},
    language: "auto",
    model: "auto",
    sfxMode: "replace",
    targetLang: "en",
    llmUrl: "",
    llmModel: "",
    studyMode: false,
  };
  let autoEnabled = false;
  let showOriginal = false;
  let shiftHeld = false;
  let generation = Date.now();
  let requestSequence = 0;
  let scanTimer = null;
  let syncFrame = null;
  let pretranslateActive = false;
  let pretranslatePath = "";
  let pretranslateQueue = [];
  let lastChapterPath = "";
  let canvasTurnTimer = null;
  let bridgeSeq = 0;
  let bridgeChapter = { path: "", source: "none", urls: [], currentIndex: 0, fetchedAt: 0 };
  const urlRecords = new Map(); // URL -> { status: "pending"|"done"|"error", requestId, cooldownUntil, contextOut }

  // ---------- Chapter glossary ----------

  const GLOSSARY_MAX = 48;
  let chapterGlossary = {};
  let glossaryStorageKey = "";

  function getSeriesKey() {
    let path = location.pathname;
    path = path.replace(/\/page\/\d+\/?$/i, "");
    path = path.replace(/\/\d{1,3}\/?$/, ""); // short page numbers only; long IDs stay intact
    path = path.replace(/\/+$/, "");
    return location.origin + path;
  }

  const currentGlossaryKey = () => `everyweeb-glossary:${getSeriesKey()}:${settings.targetLang || "en"}`;

  function loadGlossary() {
    glossaryStorageKey = currentGlossaryKey();
    chapterGlossary = {};
    try {
      const parsed = JSON.parse(sessionStorage.getItem(glossaryStorageKey) || "{}");
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        for (const [k, v] of Object.entries(parsed)) {
          if (Object.keys(chapterGlossary).length >= GLOSSARY_MAX) break;
          if (typeof k === "string" && typeof v === "string" && k && v) chapterGlossary[k] = v;
        }
      }
    } catch {
      chapterGlossary = {};
    }
    updateGlossaryRevision();
  }

  function resetGlossary() {
    chapterGlossary = {};
    updateGlossaryRevision();
    try {
      sessionStorage.removeItem(glossaryStorageKey || currentGlossaryKey());
    } catch {
      // Storage unavailable.
    }
  }

  function syncGlossaryKey() {
    if (glossaryStorageKey !== currentGlossaryKey()) loadGlossary();
  }

  function mergeGlossary(incoming) {
    if (!incoming || typeof incoming !== "object" || Array.isArray(incoming)) return;
    syncGlossaryKey();
    let changed = false;
    for (const [k, v] of Object.entries(incoming)) {
      if (Object.keys(chapterGlossary).length >= GLOSSARY_MAX) break;
      if (typeof k !== "string" || typeof v !== "string") continue;
      const key = k.trim();
      const val = v.trim();
      if (!key || !val || key.length > 32 || val.length > 48) continue;
      if (Object.prototype.hasOwnProperty.call(chapterGlossary, key) && chapterGlossary[key]) continue;
      chapterGlossary[key] = val;
      changed = true;
    }
    if (!changed) return;
    updateGlossaryRevision();
    try {
      sessionStorage.setItem(glossaryStorageKey, JSON.stringify(chapterGlossary));
    } catch {
      // Storage unavailable.
    }
  }

  function t(key, subs = [], fallback = "") {
    const value = chrome.i18n?.getMessage?.(key, Array.isArray(subs) ? subs.map(String) : [String(subs)]);
    return value || fallback || key;
  }

  document.querySelectorAll(LAYER_TAG).forEach((node) => node.remove());

  async function send(message) {
    try {
      return await chrome.runtime.sendMessage(message);
    } catch {
      const invalidated = !chrome.runtime || !chrome.runtime.id;
      return {
        ok: false,
        error: invalidated ? t("errExtensionUpdated") : t("errWorkerDisconnected"),
      };
    }
  }

  function isMangaImage(img) {
    return (
      !img.classList.contains(OVERLAY_CLASS) &&
      img.complete &&
      img.naturalWidth >= MIN_NATURAL_WIDTH &&
      img.naturalHeight >= MIN_NATURAL_HEIGHT &&
      img.offsetWidth >= MIN_RENDERED_SIZE &&
      img.offsetHeight >= MIN_RENDERED_SIZE
    );
  }

  const isCanvas = (el) => el?.localName === "canvas";
  const sourceOf = (el) => (isCanvas(el) ? "" : el.currentSrc || el.src);

  // Some web readers paint (or unscramble) manga tiles onto a <canvas>.
  const isMangaCanvas = (el) =>
    el?.localName === "canvas" &&
    !el.closest(LAYER_TAG) &&
    el.width >= MIN_NATURAL_WIDTH &&
    el.height >= MIN_NATURAL_HEIGHT &&
    el.offsetWidth >= MIN_RENDERED_SIZE &&
    el.offsetHeight >= MIN_RENDERED_SIZE;

  const isPreloadedMangaImage = (img) =>
    !img.classList.contains(OVERLAY_CLASS) &&
    img.complete &&
    img.naturalWidth >= MIN_NATURAL_WIDTH &&
    img.naturalHeight >= MIN_NATURAL_HEIGHT &&
    Boolean(sourceOf(img));

  function isVisibleImage(img) {
    if (typeof img.checkVisibility === "function") {
      return img.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true });
    }
    const style = getComputedStyle(img);
    return style.display !== "none" && style.visibility !== "hidden" && parseFloat(style.opacity) > 0;
  }

  const paintEpoch = new WeakMap();
  const watchedRoots = new WeakSet();
  let canvasList = null;
  function readerCanvases() {
    // pump, context collection and prefetch can all ask in the same task.
    if (!canvasList) {
      canvasList = collectCanvases(document);
      queueMicrotask(() => { canvasList = null; });
    }
    return canvasList;
  }

  function collectCanvases(root) {
    const found = [];
    if (!watchedRoots.has(root)) {
      watchedRoots.add(root);
      if (root !== document) {
        root.addEventListener("scroll", scheduleSync, true);
        root.addEventListener("click", scheduleCanvasCheck, true);
      }
    }
    for (const node of root.querySelectorAll("*")) {
      if (node.localName === "canvas") found.push(node);
      if (node.shadowRoot) found.push(...collectCanvases(node.shadowRoot));
      if (node.localName === "iframe" && node.contentDocument)
        found.push(...collectCanvases(node.contentDocument));
    }
    return found;
  }

  // Map same-origin nested frames into top-level screenshot CSS coordinates.
  function pageRect(img) {
    const r = img.getBoundingClientRect();
    let { left, top, width, height } = r;
    let clip = [0, 0, img.ownerDocument.defaultView?.innerWidth || innerWidth, img.ownerDocument.defaultView?.innerHeight || innerHeight];
    for (let win = img.ownerDocument.defaultView; win && win !== window; win = win.parent) {
      const frame = win.frameElement;
      if (!frame) return new DOMRect();
      const f = frame.getBoundingClientRect();
      const sx = f.width / (frame.offsetWidth || 1), sy = f.height / (frame.offsetHeight || 1);
      const x = f.left + frame.clientLeft * sx, y = f.top + frame.clientTop * sy;
      left = x + left * sx;
      top = y + top * sy;
      width *= sx;
      height *= sy;
      clip = [x + Math.max(0, clip[0]) * sx, y + Math.max(0, clip[1]) * sy,
        x + Math.min(win.innerWidth, clip[2]) * sx, y + Math.min(win.innerHeight, clip[3]) * sy];
    }
    return { left, top, width, height, right: left + width, bottom: top + height, clip };
  }

  function isInViewport(img, margin = 200) {
    const rect = pageRect(img);
    return (
      rect.bottom > -margin &&
      rect.top < innerHeight + margin &&
      rect.right > -margin &&
      rect.left < innerWidth + margin
    );
  }

  function scanOnLoad(img) {
    if (img.complete || awaitingLoad.has(img)) return;
    awaitingLoad.add(img);
    img.addEventListener(
      "load",
      () => {
        awaitingLoad.delete(img);
        scheduleScan();
      },
      { once: true }
    );
  }

  const isLoadingPage = (img) =>
    !img.complete &&
    !records.has(img) &&
    !img.classList.contains(OVERLAY_CLASS) &&
    img.offsetWidth >= MIN_RENDERED_SIZE &&
    img.offsetHeight >= MIN_RENDERED_SIZE &&
    isInViewport(img) &&
    isVisibleImage(img);

  function getMangaImages() {
    return [...Array.from(document.images).filter(isMangaImage), ...readerCanvases().filter(isMangaCanvas)]
      .map((img) => ({ img, top: Math.round(pageRect(img).top) }))
      .sort((a, b) => a.top - b.top) // Stable: same-row targets keep DOM order.
      .map((entry) => entry.img);
  }

  const getPrefetchSequence = () => Array.from(document.images).filter(isPreloadedMangaImage);

  const intersectionObserver = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        const record = records.get(entry.target);
        if (record) record.near = entry.isIntersecting;
      }
      pump();
    },
    { rootMargin: VIEW_MARGIN, scrollMargin: VIEW_MARGIN }
  );

  const resizeObserver = new ResizeObserver(() => scheduleSync());

  function track(img) {
    let record = records.get(img);
    if (record) return record;
    if (isCanvas(img) && !paintEpoch.has(img)) {
      paintEpoch.set(img, 0);
      img.addEventListener("everyweeb-paint", () => {
        paintEpoch.set(img, paintEpoch.get(img) + 1);
        if (records.has(img)) checkCanvasRecord(records.get(img));
      });
    }
    record = {
      img,
      src: sourceOf(img),
      srcAttribute: img.getAttribute("src"),
      status: "idle",
      priority: null,
      manual: false,
      near: isInViewport(img),
      requestId: null,
      cooldownUntil: 0,
      isCanvas: isCanvas(img),
      canvasSig: null,
      canvasPendingSig: null,
      canvasSettleTimer: null,
      contextOut: [],
      bubbles: [],
      layer: null,
      overlay: null,
      studyLayer: null,
      badge: null,
    };
    records.set(img, record);
    intersectionObserver.observe(img);
    resizeObserver.observe(img);
    return record;
  }

  function untrack(record) {
    intersectionObserver.unobserve(record.img);
    resizeObserver.unobserve(record.img);
    record.listenerController?.abort();
    record.listenerController = null;
    clearTimeout(record.hoverTimer);
    clearTimeout(record.flashTimer);
    clearTimeout(record.canvasSettleTimer);
    releaseHost(record);
    removeLayer(record);
    records.delete(record.img);
    if (record.isCanvas) {
      pretranslateQueue = pretranslateQueue.filter(target => target !== record.img);
      ready.delete(record.img);
      receipts.delete(record.img);
    }
    record.requestId = null;
  }

  function scan() {
    const currentPath = chapterPathKey();
    if (!lastChapterPath) lastChapterPath = currentPath;
    if (currentPath !== lastChapterPath) {
      lastChapterPath = currentPath;
      urlRecords.clear();
      clearHot();
      ready.clear();
      receipts.clear();
      pretranslateQueue = [];
      bridgeChapter = { path: "", source: "none", urls: [], currentIndex: 0, fetchedAt: 0 };
      if (pretranslateActive) stopPretranslate();
      bumpGeneration();
    }
    const cancelled = [];
    for (const record of Array.from(records.values())) {
      const { img } = record;
      const changed = sourceOf(img) !== record.src || img.getAttribute("src") !== record.srcAttribute;
      if (!img.isConnected || !img.ownerDocument.defaultView || changed) {
        if (record.status === "pending") cancelled.push(record.requestId);
        untrack(record);
        if (img.isConnected && !record.isCanvas) scanOnLoad(img);
      }
    }
    if (cancelled.length) send({ type: "CANCEL_REQUESTS", requestIds: cancelled });
    Array.from(document.images).filter(isLoadingPage).forEach(scanOnLoad);
    getMangaImages().forEach(track);
    checkCanvasSignatures();
    refreshBridgeChapter(false);
    scheduleSync();
    pump();
  }

  function scheduleScan() {
    if (scanTimer) return;
    scanTimer = setTimeout(() => {
      scanTimer = null;
      scan();
    }, SCAN_THROTTLE_MS);
  }

  function bumpGeneration() {
    generation++;
    for (const record of records.values()) {
      if (record.status === "pending") {
        record.status = "idle";
        record.requestId = null;
        removeLayer(record);
      }
    }
    for (const [url, entry] of Array.from(urlRecords.entries())) {
      if (entry.status === "pending") urlRecords.delete(url);
    }
    send({ type: "CANCEL_STALE", frameGeneration: generation });
  }

  function pump() {
    pretranslateStep();
    if (!autoEnabled) return;
    const pages = getMangaImages();
    const visible = [];
    pages.forEach((img, index) => {
      if ((records.get(img)?.near || isInViewport(img)) && isVisibleImage(img)) visible.push(index);
    });

    for (const record of records.values()) {
      if (
        record.status === "pending" &&
        record.priority === "high" &&
        !record.near &&
        !record.manual &&
        !isInViewport(record.img)
      ) {
        record.priority = "prefetch";
        send({ type: "SET_PRIORITY", requestId: record.requestId, priority: "prefetch" });
      }
    }

    if (!visible.length) return;
    visible.forEach((index) => request(track(pages[index]), "high", pages));
    prefetchAfter(visible[visible.length - 1], pages);
  }

  function prefetchAfter(index, pages) {
    for (let step = 1; step <= PREFETCH_COUNT; step++) {
      const img = pages[index + step];
      if (img) request(track(img), "prefetch", pages);
    }
    if (index === pages.length - 1) prefetchHidden(pages[index], pages);
    prefetchBridgeUpcoming();
  }

  function prefetchHidden(current, pages) {
    const sequence = getPrefetchSequence();
    const start = sequence.indexOf(current);
    if (start < 0) return;
    const seen = new Set(pages.map(sourceOf));
    let slots = PREFETCH_COUNT;
    for (let i = start + 1; i < sequence.length && slots > 0; i++) {
      const img = sequence[i];
      const src = sourceOf(img);
      if (seen.has(src)) continue;
      if (img.offsetWidth && img.offsetHeight && isVisibleImage(img) && !isMangaImage(img)) continue;
      seen.add(src);
      slots--;
      const duplicate = Array.from(records.values()).some(
        (other) => other.img !== img && other.src === src && other.status !== "idle"
      );
      if (duplicate) continue;
      const record = track(img);
      if (record.status === "idle") request(record, "prefetch", sequence);
    }
  }

  function collectContext(img, pages) {
    const context = [];
    for (let i = pages.indexOf(img) - 1; i >= 0 && context.length < CONTEXT_LIMIT; i--) {
      const record = records.get(pages[i]);
      if (["done", "warm"].includes(record?.status)) context.unshift(...record.contextOut);
    }
    return context.slice(-CONTEXT_LIMIT);
  }

  function request(record, priority, pages, { manual = false } = {}) {
    if (record.status === "done" || (record.status === "warm" && priority === "prefetch")) return;
    if (record.status === "error" && !manual) return;
    // A canvas is translated only after its tiles stopped changing.
    if (record.isCanvas && record.canvasSig === null) {
      if (manual) {
        record.waitManual = true;
        if (sampleCanvasSignature(record.img) === "BLANK") {
          record.captureError = "canvas_blank";
          fail(record, t("errCanvasReadFailed"));
        }
      }
      checkCanvasRecord(record);
      return;
    }
    if (manual) record.manual = true;
    if (record.status === "pending") {
      if (priority === "high" && record.priority !== "high") {
        record.priority = "high";
        send({ type: "SET_PRIORITY", requestId: record.requestId, priority: "high" });
      }
      return;
    }
    if (priority === "prefetch" && !manual && Date.now() < record.cooldownUntil) return;
    run(record, priority, collectContext(record.img, pages));
  }

  const traceRing = [];
  const stages = ("server_queue_ms cache_lookup_ms decode_ms detect_ms bubble_detect_ms ocr_primary_ms " +
    "ocr_retry_ms ocr_retry_count style_ms translate_ms llm_retry_count redraw_ms lama_crop_count " +
    "typeset_ms webp_encode_ms").split(" ");

  function publishTrace(record, result, decodeStart, visible, hotHit) {
    const number = value => Number.isFinite(value) && value >= 0 ? value : 0;
    const trace = { ...record.profile, overlay_decode_ms: visible - decodeStart, overlay_visible: visible,
      end_to_end_ms: record.end_to_end_ms, cache_status: hotHit ? "hot_hit" :
        (["ram_hit", "disk_hit", "inflight_hit"].includes(result.cache_status) ? result.cache_status : "miss"),
      cache_miss_reason: hotHit ? "none" : (["none", "ram_evicted", "disk_missing", "different_settings",
        "different_image_bytes", "different_capture_geometry", "pipeline_revision", "glossary_revision",
        "inflight_wait"].includes(result.cache_miss_reason) ? result.cache_miss_reason : "never_prefetched") };
    for (const field of stages) trace[field] = hotHit ? 0 : number(result.timings?.[field]);
    for (const field of ["extension_queue_ms", "upload_ms", "download_ms"])
      trace[field] = hotHit ? 0 : number(result.client?.[field]);
    if (!hotHit && typeof result.trace_id === "string" && /^[0-9a-f]{24}$/.test(result.trace_id)) {
      trace.trace_id = result.trace_id;
      send({ type: "PROFILE", trace });
    }
    traceRing.push(Object.freeze(trace));
    if (traceRing.length > 100) traceRing.shift();
    const { dataset } = document.documentElement;
    dataset.ewTraceCount = String(traceRing.length);
    dataset.ewLastTrace = JSON.stringify(trace);
    window.dispatchEvent(new CustomEvent("everyweeb-live-trace", { detail: trace }));
  }

  async function run(record, priority, context) {
    const requestId = `${generation}-${++requestSequence}`;
    const startedAt = record.turnStarted ?? performance.now();
    const capture = performance.now();
    record.profile = { page_turn_detected: startedAt, canvas_first_paint: record.firstPaint ?? startedAt,
      canvas_stable: record.stableAt ?? capture, capture_start: capture, capture_end: capture };
    record.firstPaint = record.stableAt = null;
    record.turnStarted = null;
    record.status = "pending";
    record.priority = priority;
    record.requestId = requestId;
    ensureLayer(record);
    setBadge(record, "pending", t("badgePending"));

    const isStale = () => record.requestId !== requestId || sourceOf(record.img) !== record.src;
    const src = record.src;
    const isInline = /^(blob|data):/i.test(src);
    syncGlossaryKey();
    const key = priority === "high" ? await verifiedFrameKey(record) : null;
    const requestScope = cacheScope;
    const requestGlossary = glossaryRevision;
    record.hotFrame = null;
    if (isStale()) return;
    if (record.isCanvas && sampleCanvasSignature(record.img) !== record.canvasSig) {
      checkCanvasRecord(record);
      return;
    }
    if (key && hot.has(key)) {
      const entry = hot.get(key);
      hot.delete(key);
      hot.set(key, entry);
      record.profile.capture_end = performance.now();
      await show(record, entry, startedAt, requestId, key);
      return;
    }
    let inlineBase64 = null;
    if (record.isCanvas) {
      record.captureError = null;
      inlineBase64 = await readCanvasBytes(record);
      if (isStale()) return;
      if (sampleCanvasSignature(record.img) !== record.canvasSig) {
        record.waitManual = record.manual;
        checkCanvasRecord(record);
        return;
      }
      if (!inlineBase64) {
        record.captureError ||= "canvas_encode_failed";
        console.warn("[Everyweeb]", record.captureError);
      }
    }
    else if (isInline) inlineBase64 = await readInPage(record.img, src);
    if (record.isCanvas && !inlineBase64 && !isStale()) {
      if (record.priority === "prefetch" && !record.manual) {
        record.status = "idle";
        record.requestId = null;
        record.cooldownUntil = Date.now() + DROP_COOLDOWN_MS;
        removeLayer(record);
      } else {
        fail(record, t("errCanvasReadFailed"));
      }
      return;
    }
    if (isStale()) return;
    record.profile.capture_end = performance.now();
    const message = {
      type: "TRANSLATE_IMAGE",
      geometry: record.isCanvas ? captureGeometry(record.img) : undefined,
      glossary: { ...chapterGlossary },
      requestId,
      pageId: record.isCanvas ? chapterPathKey() : normalizeHttpUrl(src) || "",
      precacheOnly: priority === "prefetch",
      imageUrl: isInline || record.isCanvas ? "" : src,
      fallbackBase64: inlineBase64,
      language: settings.language,
      targetLang: settings.targetLang || "en",
      model: settings.model || "auto",
      llmUrl: settings.llmUrl || "",
      llmModel: settings.llmModel || "",
      sfxMode: settings.sfxMode || "replace",
      priority,
      context,
      frameGeneration: generation,
    };
    if (isStale()) return;
    message.priority = record.priority;
    let response = await send(message);

    if (!isStale() && response?.code === "IMAGE_FETCH_FAILED" && !message.fallbackBase64 && !record.isCanvas) {
      const fallbackBase64 = await readInPage(record.img, src);
      if (fallbackBase64 && !isStale()) {
        record.profile.capture_end = performance.now();
        response = await send({ ...message, imageUrl: "", fallbackBase64, priority: record.priority });
      }
    }
    if (isStale()) return;

    if (response?.dropped) {
      record.status = "idle";
      record.requestId = null;
      record.cooldownUntil = Date.now() + DROP_COOLDOWN_MS;
      removeLayer(record);
      return;
    }
    if (!response?.ok) {
      fail(record, response?.error || t("errTranslateFailed"));
    } else {
      updateScope(response.result.cache_scope);
      if (message.precacheOnly) {
        rememberReceipt(targetKey(record), response.result);
        record.status = "warm";
        record.contextOut = response.result.context_out || [];
        mergeGlossary(response.result.glossary_out);
        removeLayer(record);
        if (record.priority === "high") request(record, "high", getMangaImages());
      } else {
        const valid = requestScope === cacheScope && requestGlossary === glossaryRevision;
        await show(record, response.result, startedAt, requestId, valid ? key : null);
      }
    }
    pump();
  }

  // ---------- Canvas pages ----------

  let signatureCanvas = null;
  let signatureContext = null;

  // Cheap fingerprint of what a canvas currently shows: "BLANK" while nothing is painted.
  function sampleCanvasSignature(canvas) {
    try {
      if (!signatureContext) {
        signatureCanvas = document.createElement("canvas");
        signatureCanvas.width = signatureCanvas.height = SIGNATURE_SIZE;
        signatureContext = signatureCanvas.getContext("2d", { willReadFrequently: true });
      }
      signatureContext.clearRect(0, 0, SIGNATURE_SIZE, SIGNATURE_SIZE);
      signatureContext.drawImage(canvas, 0, 0, SIGNATURE_SIZE, SIGNATURE_SIZE);
      const data = signatureContext.getImageData(0, 0, SIGNATURE_SIZE, SIGNATURE_SIZE).data;
      let hash = 2166136261; // FNV-1a
      let maxAlpha = 0;
      const low = [255, 255, 255];
      const high = [0, 0, 0];
      for (let i = 0; i < data.length; i++) {
        const value = data[i];
        hash = Math.imul(hash ^ value, 16777619);
        const channel = i & 3;
        if (channel === 3) {
          if (value > maxAlpha) maxAlpha = value;
        } else {
          if (value < low[channel]) low[channel] = value;
          if (value > high[channel]) high[channel] = value;
        }
      }
      if (maxAlpha < 8 || high.every((value, channel) => value - low[channel] <= BLANK_RANGE)) return "BLANK";
      return `${(hash >>> 0).toString(16)}:${canvas.width}x${canvas.height}:${captureGeometry(canvas)}:${paintEpoch.get(canvas)}`;
    } catch (error) {
      // Drawing a cross-origin canvas taints the scratch canvas for good, so start a new one.
      signatureCanvas = signatureContext = null;
      if (error?.name === "SecurityError") {
        const page = canvas.closest("[data-page],[data-page-index]")?.dataset;
        return ["TAINTED", canvas.width, canvas.height, location.href, page?.page, page?.pageIndex,
          paintEpoch.get(canvas), ...captureBounds(canvas).slice(4, 8)
            .map((v, i) => Math.round(v * (i % 2 ? canvas.height : canvas.width)))].join(":");
      }
      console.warn("[Everyweeb] canvas_signature_failed", error.name);
      return "BLANK";
    }
  }

  function resetCanvasRecord(record) {
    if (record.status === "pending" && record.requestId) {
      send({ type: "CANCEL_REQUESTS", requestIds: [record.requestId] });
    }
    record.requestId = null;
    record.status = "idle";
    record.priority = null;
    record.manual = false;
    record.contextOut = [];
    record.cooldownUntil = 0;
    record.segment = null;
    record.canvasSig = null;
    record.hotFrame = null;
    ready.delete(record.img);
    receipts.delete(record.img);
    removeLayer(record);
  }

  // Pixel readback is only paid while something depends on this canvas.
  const tracksCanvas = (record) => autoEnabled || pretranslateActive || record.manual || record.waitManual ||
    record.status !== "idle" || Boolean(record.layer);

  function checkCanvasRecord(record) {
    if (!tracksCanvas(record)) {
      // Forget the old fingerprint so a later translation samples the canvas afresh.
      clearTimeout(record.canvasSettleTimer);
      record.canvasSettleTimer = record.canvasSig = record.canvasPendingSig = record.hotFrame = null;
      record.turnStarted = record.firstPaint = record.stableAt = null;
      return;
    }
    const sig = sampleCanvasSignature(record.img);
    if (sig === record.canvasSig) return;
    if (sig === record.canvasPendingSig && record.canvasSettleTimer) return; // Already waiting for it to settle.
    if (record.canvasSig !== null) resetCanvasRecord(record);
    clearTimeout(record.canvasSettleTimer);
    record.canvasSettleTimer = null;
    record.canvasPendingSig = sig === "BLANK" ? null : sig;
    if (sig === "BLANK") {
      record.turnStarted = record.firstPaint = record.stableAt = null;
      return;
    }
    record.turnStarted ??= performance.now();
    record.firstPaint ??= performance.now();
    scheduleSettle(record);
    if (hot.size && (record.waitManual || autoEnabled) && !record.probingHot && !sig.startsWith("TAINTED:")) {
      record.probingHot = true;
      frameKey(record).then(key => {
        record.probingHot = false;
        if (!key || !hot.has(key) || record.canvasPendingSig !== sig || !record.canvasSettleTimer ||
            records.get(record.img) !== record || sampleCanvasSignature(record.img) !== sig) return;
        clearTimeout(record.canvasSettleTimer);
        record.hotFrame = { sig, key };
        settleCanvas(record);
      });
    }
  }

  function scheduleSettle(record) {
    const remaining = CANVAS_SETTLE_MAX_MS - (performance.now() - record.turnStarted);
    record.canvasSettleTimer = setTimeout(() => settleCanvas(record), Math.max(0, Math.min(100, remaining)));
  }

  // Two equal samples 100 ms apart, extending only during active repaint.
  function settleCanvas(record) {
    record.canvasSettleTimer = null;
    if (records.get(record.img) !== record) return;
    const sig = sampleCanvasSignature(record.img);
    if (sig === "BLANK") {
      record.turnStarted = record.firstPaint = record.stableAt = null;
      record.canvasPendingSig = null;
      return;
    }
    if (sig !== record.canvasPendingSig && performance.now() - record.turnStarted < CANVAS_SETTLE_MAX_MS) {
      record.canvasPendingSig = sig;
      scheduleSettle(record);
      return;
    }
    record.stableAt = performance.now();
    record.canvasSig = sig;
    if (record.waitManual) {
      record.waitManual = false;
      request(record, "high", getMangaImages(), { manual: true });
    } else pump();
  }

  function checkCanvasSignatures() {
    for (const record of Array.from(records.values())) {
      const canvas = record.img;
      if (record.isCanvas && canvas.isConnected && isInViewport(canvas) && isVisibleImage(canvas)) {
        checkCanvasRecord(record);
      }
    }
  }

  function scheduleCanvasCheck() {
    if (canvasTurnTimer) return;
    for (const { img, canvasSig, canvasPendingSig } of records.values()) {
      if ((canvasSig || canvasPendingSig)?.startsWith("TAINTED:")) paintEpoch.set(img, paintEpoch.get(img) + 1);
    }
    canvasTurnTimer = setTimeout(() => {
      canvasTurnTimer = null;
      scan();
    }, CANVAS_TURN_CHECK_MS);
  }

  function encodeCanvas(canvas) {
    const png = canvas.toDataURL("image/png");
    return /^data:image\/png;base64,/.test(png) ? png : null;
  }

  async function readCanvasBytes(record) {
    try {
      return encodeCanvas(record.img);
    } catch (error) {
      if (error?.name !== "SecurityError") return null;
      return captureCanvasRegion(record);
    }
  }

  function captureBounds(canvas) {
    const r = pageRect(canvas), style = getComputedStyle(canvas);
    const [l, t, right, bottom] = r.clip || [0, 0, 0, 0];
    const sx = r.width / (canvas.offsetWidth || 1), sy = r.height / (canvas.offsetHeight || 1);
    const pad = (side) => parseFloat(style["padding" + side]) + parseFloat(style["border" + side + "Width"]);
    const x = r.left + pad("Left") * sx, y = r.top + pad("Top") * sy;
    const w = r.right - pad("Right") * sx - x, h = r.bottom - pad("Bottom") * sy - y;
    const a = Math.max(0, l, x), b = Math.max(0, t, y);
    const c = Math.min(innerWidth, right, x + w), d = Math.min(innerHeight, bottom, y + h);
    return [a, b, c, d, (a-x)/w, (b-y)/h, (c-a)/w, (d-b)/h, innerWidth, innerHeight];
  }

  async function captureCanvasRegion(record) {
    const { img, layer, requestId } = record;
    const bounds = captureBounds(img);
    const [a, b, c, d, x, y, w, h, vw, vh] = bounds;
    const reject = (reason) => { record.captureError = reason; return null; };
    if (document.hidden || !img.isConnected || !(c-a >= 32 && d-b >= 32)) return reject("canvas_not_visible");
    record.capturingLayer = layer;
    layer?.style.setProperty("display", "none", "important");
    try {
      await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      const response = await send({ type: "CAPTURE_CANVAS_REGION" });
      if (!response?.ok || !response.dataUrl) return reject(response?.error || "capture_failed");
      const shot = new Image();
      shot.src = response.dataUrl;
      await shot.decode();
      if (document.hidden || captureBounds(img).some((v, i) => v !== bounds[i])) return reject("viewport_changed");
      const rx = shot.naturalWidth / vw, ry = shot.naturalHeight / vh;
      const out = document.createElement("canvas");
      out.width = Math.round((c-a)*rx);
      out.height = Math.round((d-b)*ry);
      const ctx = out.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(shot, a*rx, b*ry, (c-a)*rx, (d-b)*ry, 0, 0, out.width, out.height);
      // Trim paired full-height black bars only, retaining exact overlay offsets.
      const step = Math.max(1, Math.floor(out.height/48));
      const data = ctx.getImageData(0, 0, out.width, out.height).data;
      function black(col) {
        for (let row = 0; row < out.height; row += step) {
          const i = 4*(row*out.width + col);
          if (Math.max(data[i], data[i+1], data[i+2]) > 12) return false;
        }
        return true;
      }
      let trim = 0;
      while (trim < out.width*0.35 && black(trim) && black(out.width-1-trim)) trim++;
      if (trim < 8 || trim >= out.width*0.35) trim = 0;
      const offset = trim/out.width;
      if (trim) {
        const art = ctx.getImageData(trim, 0, out.width-2*trim, out.height);
        out.width = art.width;
        ctx.putImageData(art, 0, 0);
      }
      if (sampleCanvasSignature(out) === "BLANK") return reject("capture_blank");
      if (!img.isConnected || record.requestId !== requestId || record.layer !== layer) return reject("capture_superseded");
      record.segment = { x: x+w*offset, y, w: w*(1-2*offset), h };
      return encodeCanvas(out);
    } catch (error) {
      return reject("capture_decode_failed: " + error.message);
    } finally {
      if (record.capturingLayer === layer) record.capturingLayer = null;
      if (layer === record.layer) syncLayer(record);
    }
  }

  async function readUrlInPage(src) {
    if (!src) return null;
    if (src.startsWith("data:")) return src;
    try {
      const response = await fetch(src, { cache: "force-cache" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const blob = await response.blob();
      if (blob.type.startsWith("text/")) throw new Error("not an image");
      return await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(reader.error);
        reader.readAsDataURL(blob);
      });
    } catch {
      return null;
    }
  }

  async function readInPage(img, src) {
    const direct = await readUrlInPage(src);
    if (direct) return direct;
    try {
      const canvas = document.createElement("canvas");
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      canvas.getContext("2d").drawImage(img, 0, 0);
      return canvas.toDataURL("image/png");
    } catch {
      return null;
    }
  }

  async function show(record, result, startedAt, requestId, key) {
    const hotUrl = hot.get(key) === result ? result.url : null;
    if (!hotUrl && !result.image_base64) {
      fail(record, t("errNoImageReturned"));
      return;
    }
    const encoded = String(result.image_base64);
    const isDataUrl = /^data:/i.test(encoded);
    if (isDataUrl && !IMAGE_DATA_URL.test(encoded)) {
      fail(record, t("errRenderImage"));
      return;
    }
    const mime = IMAGE_MIMES.has(result.image_mime) ? result.image_mime : "image/webp";
    mergeGlossary(result.glossary_out);
    ensureLayer(record);
    const { overlay } = record;
    const decodeStart = performance.now();
    overlay.src = hotUrl || storeHot(key || requestId, result, mime);
    try {
      await overlay.decode();
    } catch {
      if (record.requestId === requestId) fail(record, t("errRenderImage"));
      return;
    }
    if (record.requestId !== requestId) return;
    if (record.isCanvas && record.canvasSig !== sampleCanvasSignature(record.img)) {
      record.waitManual = record.manual;
      checkCanvasRecord(record);
      return;
    }
    record.status = "done";
    record.contextOut = Array.isArray(result.context_out) ? result.context_out.slice(-CONTEXT_LIMIT) : [];
    rememberReceipt(targetKey(record), result);
    record.bubbles = Array.isArray(result.bubbles) ? result.bubbles : [];
    renderStudyBubbles(record);
    overlay.classList.add("everyweeb-ready");
    const visible = performance.now();
    const elapsedMs = visible - startedAt;
    record.end_to_end_ms = elapsedMs;
    publishTrace(record, result, decodeStart, visible, Boolean(hotUrl));
    const total = !result.cached && result.timings?.total_ms ? result.timings.total_ms : elapsedMs;
    const seconds = (total / 1000).toFixed(1);
    const warnCount =
      Number(result.render_warning_count) ||
      (Array.isArray(result.bubbles) ? result.bubbles.filter((b) => b?.render_warning).length : 0);
    if (warnCount > 0 || result.render_warning === true) {
      setBadge(record, "warn", t("badgeWarn", [warnCount || 1, seconds]));
    } else {
      setBadge(record, "done", t("badgeDone", [seconds]));
    }
    scheduleSync();
  }

  function fail(record, reason) {
    record.status = "error";
    record.requestId = null;
    ensureLayer(record);
    record.overlay.classList.remove("everyweeb-ready");
    setBadge(record, "error", t("badgeError"), reason);
  }

  function hostFor(img) {
    const style = getComputedStyle(img);
    if (style.position === "absolute" && img.offsetParent) return img.offsetParent;
    let parent = img.parentElement;
    while (parent && (parent.tagName === "PICTURE" || ["contents", "inline"].includes(getComputedStyle(parent).display))) {
      parent = parent.parentElement;
    }
    return parent;
  }

  function ensureLayer(record) {
    if (record.layer) return;
    const layer = document.createElement(LAYER_TAG);

    const overlay = document.createElement("img");
    overlay.className = OVERLAY_CLASS;
    overlay.alt = "";
    overlay.draggable = false;
    overlay.classList.toggle("everyweeb-hidden", showOriginal);

    const badge = document.createElement("span");
    badge.className = "everyweeb-badge";

    const studyLayer = document.createElement("div");
    studyLayer.className = "everyweeb-study-layer";

    layer.classList.toggle("everyweeb-study-on", Boolean(settings.studyMode || shiftHeld));
    layer.append(overlay, studyLayer, badge);
    record.layer = layer;
    record.overlay = overlay;
    record.studyLayer = studyLayer;
    record.badge = badge;

    if (!record.listenerController) {
      record.listenerController = new AbortController();
      const { signal } = record.listenerController;
      record.img.addEventListener("pointerenter", () => setHover(record, true), { signal });
      record.img.addEventListener("pointerleave", () => setHover(record, false), { signal });
    }
    badge.addEventListener("pointerenter", () => setHover(record, true));
    badge.addEventListener("pointerleave", () => setHover(record, false));
    syncLayer(record);
  }

  function setHover(record, hovering) {
    clearTimeout(record.hoverTimer);
    if (hovering) {
      record.layer?.classList.add("everyweeb-hover");
    } else {
      record.hoverTimer = setTimeout(() => record.layer?.classList.remove("everyweeb-hover"), 300);
    }
  }

  function removeLayer(record) {
    record.layer?.remove();
    record.layer = record.overlay = record.studyLayer = record.badge = null;
  }

  function updateStudyClass() {
    const active = Boolean((settings.studyMode || shiftHeld) && !showOriginal);
    for (const record of records.values()) {
      record.layer?.classList.toggle("everyweeb-study-on", active);
    }
  }

  function renderStudyBubbles(record) {
    const container = record.studyLayer;
    if (!container) return;
    container.replaceChildren();
    const list = Array.isArray(record.bubbles) ? record.bubbles : [];
    for (const bubble of list) {
      const rawSrc = typeof bubble?.src === "string" ? bubble.src.trim() : "";
      const box = Array.isArray(bubble?.box) && bubble.box.length === 4 ? bubble.box : null;
      if (!rawSrc || !box) continue;
      const [x0, y0, x1, y1] = box;
      const w = Math.max(0.02, Math.min(1, x1) - Math.max(0, x0));
      const h = Math.max(0.02, Math.min(1, y1) - Math.max(0, y0));
      const hotspot = document.createElement("div");
      hotspot.className = "everyweeb-study-box";
      if (y0 < 0.22) hotspot.classList.add("everyweeb-study-below");
      hotspot.style.left = `${(Math.max(0, x0) * 100).toFixed(3)}%`;
      hotspot.style.top = `${(Math.max(0, y0) * 100).toFixed(3)}%`;
      hotspot.style.width = `${(w * 100).toFixed(3)}%`;
      hotspot.style.height = `${(h * 100).toFixed(3)}%`;

      const card = document.createElement("div");
      card.className = "everyweeb-study-card";
      const head = document.createElement("div");
      head.className = "everyweeb-study-head";
      const title = document.createElement("span");
      title.textContent = t("studyOriginalLabel");
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "everyweeb-study-copy";
      copyBtn.textContent = t("btnCopy");
      copyBtn.addEventListener("click", (event) => {
        event.preventDefault();
        event.stopPropagation();
        navigator.clipboard?.writeText(rawSrc).catch(() => {});
        copyBtn.textContent = t("btnCopied");
        setTimeout(() => {
          copyBtn.textContent = t("btnCopy");
        }, 1200);
      });
      head.append(title, copyBtn);

      const srcText = document.createElement("p");
      srcText.className = "everyweeb-study-src";
      srcText.textContent = rawSrc;

      card.append(head, srcText);
      hotspot.append(card);
      container.append(hotspot);
    }
    updateStudyClass();
  }

  function setBadge(record, state, label, detail) {
    const { badge } = record;
    if (!badge) return;
    clearTimeout(record.flashTimer);
    badge.className = `everyweeb-badge everyweeb-badge-${state}`;
    const text = document.createElement("span");
    text.className = "everyweeb-badge-text";
    text.textContent = label;
    badge.replaceChildren(text);

    if (state === "done" || state === "warn") {
      badge.classList.add("everyweeb-flash");
      record.flashTimer = setTimeout(() => badge.classList.remove("everyweeb-flash"), BADGE_FLASH_MS);
    }
    if (state === "error") {
      const tip = document.createElement("span");
      tip.className = "everyweeb-tooltip";
      const message = document.createElement("span");
      message.textContent = detail;
      const retry = document.createElement("button");
      retry.type = "button";
      retry.className = "everyweeb-retry";
      retry.textContent = t("btnRetry");
      retry.addEventListener("click", (event) => {
        event.preventDefault();
        event.stopPropagation();
        request(record, "high", getMangaImages(), { manual: true });
      });
      tip.append(message, retry);
      badge.append(tip);
    }
  }

  function setStyle(element, property, value) {
    if (element.style.getPropertyValue(property) !== value) {
      element.style.setProperty(property, value, "important");
    }
  }

  function releaseHost(record) {
    const previous = record.observedHost;
    if (!previous) return;
    record.observedHost = null;
    const remaining = hostRefCount.get(previous) - 1;
    if (remaining > 0) {
      hostRefCount.set(previous, remaining);
    } else {
      hostRefCount.delete(previous);
      resizeObserver.unobserve(previous);
    }
  }

  function observeHost(record, container) {
    if (record.observedHost === container) return;
    releaseHost(record);
    record.observedHost = container;
    hostRefCount.set(container, (hostRefCount.get(container) || 0) + 1);
    resizeObserver.observe(container);
  }

  function transformShift(img, style) {
    if (!style.transform || style.transform === "none") return { x: 0, y: 0 };
    const matrix = new DOMMatrixReadOnly(style.transform);
    const [originX, originY] = style.transformOrigin.split(" ").map((value) => parseFloat(value) || 0);
    const corners = [0, img.offsetWidth].flatMap((x) =>
      [0, img.offsetHeight].map((y) => matrix.transformPoint({ x: x - originX, y: y - originY }))
    );
    return {
      x: originX + Math.min(...corners.map((point) => point.x)),
      y: originY + Math.min(...corners.map((point) => point.y)),
    };
  }

  function syncLayer(record) {
    const { img, layer, overlay } = record;
    if (!layer || !img.isConnected || layer === record.capturingLayer) return;
    const style = getComputedStyle(img);
    if (!img.offsetWidth || !isVisibleImage(img)) {
      setStyle(layer, "display", "none");
      return;
    }
    if (record.isCanvas && (record.segment || img.getRootNode() !== document)) {
      const [a, b, c, d, x, y, w, h] = captureBounds(img);
      if (!(w > 0 && h > 0)) { setStyle(layer, "display", "none"); return; }
      const seg = record.segment || { x: 0, y: 0, w: 1, h: 1 };
      const clip = [y-seg.y, seg.x+seg.w-x-w, seg.y+seg.h-y-h, x-seg.x]
        .map((n, i) => Math.max(0, n)*100/(i%2 ? seg.w : seg.h) + "%");
      setStyle(layer, "clip-path", "inset(" + clip.join(" ") + ")");
      const width = (c-a)/w, height = (d-b)/h;
      if (layer.parentNode !== document.body) document.body.appendChild(layer);
      for (const [key, value] of Object.entries({ display: "block", position: "fixed",
        left: (a+(seg.x-x)*width)+"px", top: (b+(seg.y-y)*height)+"px",
        width: seg.w*width+"px", height: seg.h*height+"px", "z-index": "2147483645" }))
        setStyle(layer, key, value);
      setStyle(overlay, "object-fit", record.segment ? "fill" : style.objectFit);
      return;
    }
    layer.style.removeProperty("clip-path");
    const container = hostFor(img);
    if (!container) return;
    const fixed = style.position === "fixed";

    if (!fixed && getComputedStyle(container).position === "static") {
      container.style.position = "relative";
    }
    if (layer.parentElement !== container) container.appendChild(layer);

    setStyle(layer, "display", "block");

    let left = img.offsetLeft;
    let top = img.offsetTop;
    if (fixed || img.offsetParent !== container) {
      const imgRect = pageRect(img);
      const shift = transformShift(img, style);
      left = imgRect.left - shift.x;
      top = imgRect.top - shift.y;
      if (!fixed) {
        const boxRect = container.getBoundingClientRect();
        left += container.scrollLeft - boxRect.left - container.clientLeft;
        top += container.scrollTop - boxRect.top - container.clientTop;
      }
    }

    const px = (value) => parseFloat(value) || 0;
    const insetLeft = px(style.borderLeftWidth) + px(style.paddingLeft);
    const insetTop = px(style.borderTopWidth) + px(style.paddingTop);
    const width = img.offsetWidth - insetLeft - px(style.borderRightWidth) - px(style.paddingRight);
    const height = img.offsetHeight - insetTop - px(style.borderBottomWidth) - px(style.paddingBottom);

    setStyle(layer, "position", fixed ? "fixed" : "absolute");
    setStyle(layer, "left", `${left + insetLeft}px`);
    setStyle(layer, "top", `${top + insetTop}px`);
    setStyle(layer, "width", `${width}px`);
    setStyle(layer, "height", `${height}px`);
    setStyle(layer, "z-index", String((parseInt(style.zIndex, 10) || 0) + 1));
    const transformed = Boolean(style.transform) && style.transform !== "none";
    setStyle(layer, "transform", transformed ? style.transform : "none");
    setStyle(layer, "transform-origin", transformed ? style.transformOrigin : "");
    setStyle(overlay, "object-fit", style.objectFit);
    setStyle(overlay, "object-position", style.objectPosition);
    setStyle(overlay, "border-radius", style.borderRadius);
    observeHost(record, container);
  }

  function scheduleSync() {
    if (syncFrame) return;
    syncFrame = requestAnimationFrame(() => {
      syncFrame = null;
      records.forEach(syncLayer);
    });
  }

  // ---------- Chapter pre-translate & URL discovery ----------

  const chapterPathKey = () => location.origin + location.pathname.replace(/\/page\/\d+\/?$/i, "").replace(/\/+$/, "");

  function normalizeHttpUrl(raw) {
    if (!raw || typeof raw !== "string") return "";
    const trimmed = raw.trim();
    if (!trimmed || /^data:image\/svg/i.test(trimmed) || /^javascript:/i.test(trimmed)) return "";
    try {
      const url = new URL(trimmed, location.href);
      return url.protocol === "http:" || url.protocol === "https:" ? url.href : "";
    } catch {
      return "";
    }
  }

  function queryBridgeChapterUrls() {
    return new Promise((resolve) => {
      const requestId = `everyweeb-bridge-${++bridgeSeq}`;
      let done = false;
      const finish = (data) => {
        if (done) return;
        done = true;
        window.removeEventListener("message", onMessage);
        clearTimeout(timer);
        resolve(data);
      };
      const onMessage = (event) => {
        if (event.source !== window || !event.data || event.data.type !== BRIDGE_RES_TYPE) return;
        if (event.data.requestId !== requestId) return;
        finish({
          source: typeof event.data.source === "string" ? event.data.source : "none",
          urls: Array.isArray(event.data.urls) ? event.data.urls.map(normalizeHttpUrl).filter(Boolean) : [],
          currentIndex: Number.isInteger(event.data.currentIndex) ? event.data.currentIndex : 0,
        });
      };
      const timer = setTimeout(() => finish({ source: "none", urls: [], currentIndex: 0 }), BRIDGE_TIMEOUT_MS);
      window.addEventListener("message", onMessage);
      window.postMessage({ type: BRIDGE_REQ_TYPE, requestId }, "*");
    });
  }

  let bridgePending = null;
  function refreshBridgeChapter(force = false) {
    const path = chapterPathKey();
    const fresh = bridgeChapter.path === path && bridgeChapter.urls.length > 0 && Date.now() - bridgeChapter.fetchedAt < 3000;
    if (!force && fresh) return Promise.resolve(bridgeChapter);
    if (bridgePending && !force) return bridgePending;
    bridgePending = queryBridgeChapterUrls().then((data) => {
      bridgePending = null;
      if (data.urls.length) {
        const hadUrls = bridgeChapter.path === path && bridgeChapter.urls.length > 0;
        bridgeChapter = {
          path,
          source: data.source,
          urls: data.urls,
          currentIndex: Math.max(0, Math.min(data.urls.length - 1, data.currentIndex || 0)),
          fetchedAt: Date.now(),
        };
        if (!hadUrls) pump();
      } else if (bridgeChapter.path !== path) {
        bridgeChapter = { path, source: "none", urls: [], currentIndex: 0, fetchedAt: Date.now() };
      }
      return bridgeChapter;
    });
    return bridgePending;
  }

  function currentBridgeIndex() {
    if (!bridgeChapter.urls.length) return 0;
    for (const img of getMangaImages()) {
      const src = normalizeHttpUrl(sourceOf(img));
      const idx = src ? bridgeChapter.urls.indexOf(src) : -1;
      if (idx >= 0) return idx;
    }
    const hashPage = parseInt(String(location.hash || "").replace(/^#/, ""), 10);
    if (Number.isFinite(hashPage) && hashPage >= 1 && hashPage <= bridgeChapter.urls.length) {
      return hashPage - 1;
    }
    return bridgeChapter.currentIndex || 0;
  }

  function isUrlDone(url) {
    if (isCanvas(url)) return ["warm", "done"].includes(records.get(url)?.status);
    if (urlRecords.get(url)?.status === "done") return true;
    for (const record of records.values()) {
      if (["done", "warm"].includes(record.status) && normalizeHttpUrl(record.src) === url) return true;
    }
    return false;
  }

  function isUrlPending(url) {
    if (isCanvas(url)) return records.get(url)?.status === "pending" || !!records.get(url)?.canvasSettleTimer;
    if (urlRecords.get(url)?.status === "pending") return true;
    for (const record of records.values()) {
      if (record.status === "pending" && normalizeHttpUrl(record.src) === url) return true;
    }
    return false;
  }

  function countPrefetchInFlight() {
    let count = 0;
    for (const record of records.values()) {
      if (record.status === "pending" && record.priority === "prefetch") count++;
    }
    for (const entry of urlRecords.values()) {
      if (entry.status === "pending") count++;
    }
    return count;
  }

  function findDomImageForUrl(url) {
    for (const img of document.images) {
      if (!img.classList.contains(OVERLAY_CLASS) && normalizeHttpUrl(sourceOf(img)) === url && isPreloadedMangaImage(img)) {
        return img;
      }
    }
    return null;
  }

  function collectUrlContext(url, orderedUrls) {
    const idx = orderedUrls.indexOf(url);
    if (idx <= 0) return [];
    const context = [];
    for (let i = idx - 1; i >= 0 && context.length < CONTEXT_LIMIT; i--) {
      const prevUrl = orderedUrls[i];
      const urec = urlRecords.get(prevUrl);
      if (urec?.status === "done" && urec.contextOut?.length) {
        context.unshift(...urec.contextOut);
        continue;
      }
      for (const rec of records.values()) {
        if (["done", "warm"].includes(rec.status) && targetKey(rec) === prevUrl && rec.contextOut?.length) {
          context.unshift(...rec.contextOut);
          break;
        }
      }
    }
    return context.slice(-CONTEXT_LIMIT);
  }

  async function precacheUrl(url, orderedUrls) {
    if (!url || isUrlDone(url) || isUrlPending(url)) return;
    if (isCanvas(url)) {
      request(track(url), "prefetch", getMangaImages());
      return;
    }
    const existing = urlRecords.get(url);
    if (existing && existing.status === "error" && Date.now() < existing.cooldownUntil) return;
    const domImg = findDomImageForUrl(url);
    if (domImg) {
      request(track(domImg), "prefetch", getMangaImages());
      return;
    }
    const requestId = `${generation}-${++requestSequence}`;
    const entry = { status: "pending", requestId, cooldownUntil: 0, contextOut: [] };
    urlRecords.set(url, entry);
    syncGlossaryKey();
    const message = {
      type: "TRANSLATE_IMAGE",
      glossary: { ...chapterGlossary },
      requestId,
      pageId: url,
      imageUrl: url,
      fallbackBase64: null,
      language: settings.language,
      targetLang: settings.targetLang || "en",
      model: settings.model || "auto",
      llmUrl: settings.llmUrl || "",
      llmModel: settings.llmModel || "",
      sfxMode: settings.sfxMode || "replace",
      priority: "prefetch",
      precacheOnly: true,
      context: collectUrlContext(url, orderedUrls),
      frameGeneration: generation,
    };
    let response = await send(message);
    if (urlRecords.get(url)?.requestId === requestId && response?.code === "IMAGE_FETCH_FAILED") {
      const fallbackBase64 = await readUrlInPage(url);
      if (fallbackBase64 && urlRecords.get(url)?.requestId === requestId) {
        response = await send({ ...message, imageUrl: "", fallbackBase64 });
      }
    }
    if (urlRecords.get(url)?.requestId !== requestId) return;
    if (response?.dropped) {
      urlRecords.delete(url);
      if (pretranslateActive) setTimeout(() => pretranslateStep(), 400);
      return;
    }
    if (!response?.ok) {
      entry.status = "error";
      entry.cooldownUntil = Date.now() + 8000;
    } else {
      rememberReceipt(url, response.result);
      entry.status = "done";
      entry.contextOut = Array.isArray(response.result?.context_out) ? response.result.context_out.slice(-CONTEXT_LIMIT) : [];
      mergeGlossary(response.result?.glossary_out);
    }
    pump();
  }

  // Sliding lookahead for single-page JS gallery readers that only mount 1-2 <img> elements.
  function prefetchBridgeUpcoming() {
    if (!autoEnabled || pretranslateActive || bridgeChapter.urls.length <= 1) return;
    const start = currentBridgeIndex();
    const maxStep = Math.min(bridgeChapter.urls.length - 1, start + PREFETCH_COUNT);
    for (let i = start + 1; i <= maxStep; i++) {
      const url = bridgeChapter.urls[i];
      if (!isUrlDone(url) && !isUrlPending(url)) {
        precacheUrl(url, bridgeChapter.urls);
      }
    }
  }

  // Collects unloaded lazy <img> URLs on long-strip scroll sites (loading="lazy" / data-src / data-original).
  function collectLazyImageUrls() {
    const out = [];
    const seen = new Set();
    const skipPattern = /(?:^|[/._-])(logo|icon|avatar|emoji|badge|spinner|loading|banner|ad|thumb)(?:[/._-]|$)/i;
    for (const img of document.images) {
      if (img.classList.contains(OVERLAY_CLASS) || img.closest(LAYER_TAG)) continue;
      if (img.complete && img.naturalWidth > 0 && (img.naturalWidth < MIN_NATURAL_WIDTH || img.naturalHeight < MIN_NATURAL_HEIGHT)) {
        continue;
      }
      if (img.offsetWidth > 0 && img.offsetWidth < 180 && img.offsetHeight > 0 && img.offsetHeight < 180) {
        continue;
      }
      const candidates = [
        img.currentSrc,
        img.getAttribute("data-original"),
        img.getAttribute("data-src"),
        img.getAttribute("data-lazy-src"),
        img.getAttribute("data-url"),
        img.getAttribute("src"),
      ];
      let chosen = "";
      for (const raw of candidates) {
        const abs = normalizeHttpUrl(raw);
        if (!abs) continue;
        if (!img.complete && skipPattern.test(new URL(abs).pathname)) continue;
        chosen = abs;
        break;
      }
      if (chosen && !seen.has(chosen)) {
        seen.add(chosen);
        out.push(chosen);
      }
    }
    return out;
  }

  function getPretranslateTargets() {
    const pages = getMangaImages();
    for (const canvas of readerCanvases()) {
      if (!pages.includes(canvas) && !canvas.closest(LAYER_TAG) && canvas.width >= MIN_NATURAL_WIDTH &&
          canvas.height >= MIN_NATURAL_HEIGHT && sampleCanvasSignature(canvas) !== "BLANK") pages.push(canvas);
    }
    const first = Math.max(0, pages.findIndex((img) => pageRect(img).bottom > 0));
    const ordered = pages.slice(first).concat(pages.slice(0, first));
    const sequence = getPrefetchSequence();
    const anchor = Math.max(0, sequence.indexOf(ordered[0]));
    const known = new Set(pages);
    const seen = new Set(pages.map(sourceOf));
    const hidden = [];
    for (const img of sequence.slice(anchor).concat(sequence.slice(0, anchor))) {
      const src = sourceOf(img);
      if (known.has(img) || seen.has(src)) continue;
      if (img.offsetWidth && img.offsetHeight && isVisibleImage(img) && !isMangaImage(img)) continue;
      seen.add(src);
      hidden.push(img);
    }
    return ordered.concat(hidden);
  }

  function buildPretranslateUrlQueue() {
    const seen = new Set();
    const ordered = [];
    const pushUrl = (raw) => {
      const abs = normalizeHttpUrl(raw);
      if (abs && !seen.has(abs)) {
        seen.add(abs);
        ordered.push(abs);
      }
    };
    if (bridgeChapter.path === chapterPathKey() && bridgeChapter.urls.length > 0) {
      const idx = currentBridgeIndex();
      for (const url of bridgeChapter.urls.slice(idx).concat(bridgeChapter.urls.slice(0, idx))) {
        pushUrl(url);
      }
    }
    for (const img of getPretranslateTargets()) {
      if (isCanvas(img)) {
        if (sampleCanvasSignature(img) !== "BLANK") ordered.push(img);
      } else pushUrl(sourceOf(img));
    }
    for (const url of collectLazyImageUrls()) pushUrl(url);
    return ordered;
  }

  function pretranslateProgress() {
    const queue = pretranslateQueue.length ? pretranslateQueue : buildPretranslateUrlQueue();
    let done = 0;
    let pending = 0;
    let errors = 0;
    let waiting = 0;
    for (const url of queue) {
      if (ready.has(url)) {
        done++;
      } else if (isUrlPending(url)) {
        pending++;
        waiting++;
      } else if ((isCanvas(url) ? records : urlRecords).get(url)?.status === "error") {
        errors++;
      } else {
        waiting++;
      }
    }
    return { total: queue.length, done, pending, errors, waiting };
  }

  function stopPretranslate() {
    pretranslateActive = false;
    pretranslatePath = "";
  }

  function pretranslateStep() {
    if (!pretranslateActive) return;
    if (chapterPathKey() !== pretranslatePath) {
      stopPretranslate();
      return;
    }
    if (!pretranslateQueue.length) pretranslateQueue = buildPretranslateUrlQueue();
    let inFlight = countPrefetchInFlight();
    let hasRemaining = false;
    for (const url of pretranslateQueue) {
      if (isUrlDone(url) || (isCanvas(url) && !url.isConnected)) continue;
      const urec = isCanvas(url) ? records.get(url) : urlRecords.get(url) || records.get(findDomImageForUrl(url));
      if (urec?.status === "error") continue;
      hasRemaining = true;
      if (isUrlPending(url)) continue;
      if (inFlight >= PRETRANSLATE_INFLIGHT) break;
      precacheUrl(url, pretranslateQueue);
      inFlight++;
    }
    if (!hasRemaining && inFlight === 0) {
      stopPretranslate();
      void verifyResidency();
    }
  }

  async function startPretranslate() {
    scan();
    await refreshBridgeChapter(true);
    for (const [url, entry] of Array.from(urlRecords.entries())) {
      if (entry.status === "error") urlRecords.delete(url);
    }
    pretranslateQueue = buildPretranslateUrlQueue();
    await verifyResidency();
    for (const target of pretranslateQueue) {
      if (ready.has(target)) continue;
      if (urlRecords.get(target)?.status !== "pending") urlRecords.delete(target);
      for (const rec of records.values()) {
        if (targetKey(rec) === target && ["warm", "done", "error"].includes(rec.status)) {
          rec.status = "idle";
          removeLayer(rec);
        }
      }
    }
    const progress = pretranslateProgress();
    const isDynamicViewer =
      readerCanvases().length === 1 && !pretranslateQueue.some(t => !isCanvas(t));
    if (!progress.waiting) {
      stopPretranslate();
      return {
        started: false,
        reason: isDynamicViewer ? "dynamic_viewer" : "all_done",
        total: progress.total,
        done: progress.done,
        remaining: 0,
      };
    }
    pretranslateActive = true;
    pretranslatePath = chapterPathKey();
    pretranslateStep();
    const after = pretranslateProgress();
    return {
      started: pretranslateActive,
      reason: "started",
      total: after.total,
      done: after.done,
      remaining: after.waiting,
    };
  }

  function setShowOriginal(value) {
    showOriginal = value;
    for (const record of records.values()) {
      record.overlay?.classList.toggle("everyweeb-hidden", value);
    }
    updateStudyClass();
  }

  function setAutoEnabled(value) {
    if (autoEnabled === value) return;
    autoEnabled = value;
    if (value) {
      for (const record of records.values()) {
        if (record.status === "error") {
          record.status = "idle";
          removeLayer(record);
        }
      }
      scan();
    } else {
      stopPretranslate();
      bumpGeneration();
    }
  }

  function translateVisibleNow() {
    scan();
    setShowOriginal(false);
    const pages = getMangaImages();
    const visible = [];
    pages.forEach((img, index) => {
      const rect = pageRect(img);
      const onScreen = rect.bottom > 0 && rect.top < innerHeight && rect.right > 0 && rect.left < innerWidth;
      if (onScreen && isVisibleImage(img)) {
        visible.push(index);
      }
    });
    visible.forEach((index) => request(track(pages[index]), "high", pages, { manual: true }));
    if (visible.length) prefetchAfter(visible[visible.length - 1], pages);
    return visible.length;
  }

  function getPageStats() {
    const pages = getMangaImages();
    const count = (status) => pages.filter((img) => records.get(img)?.status === status).length;
    const progress = pretranslateProgress();
    const bridgeCount = bridgeChapter.path === chapterPathKey() ? bridgeChapter.urls.length : 0;
    const chapterTotal = Math.max(pages.length, bridgeCount, progress.total);
    const chapterTranslated = progress.done;
    const pendingTotal = count("pending") + Array.from(urlRecords.values()).filter((e) => e.status === "pending").length;
    return {
      host,
      detected: pages.length,
      chapterTotal,
      chapterTranslated,
      dynamicCanvas: pages.filter(isCanvas).length === 1 && !bridgeCount && progress.total <= 1,
      end_to_end_ms: pages.map(img => records.get(img)?.end_to_end_ms).find(Number.isFinite),
      translated: count("done"),
      pending: pendingTotal,
      errors: count("error"),
      autoEnabled,
      showOriginal,
      pretranslateActive,
      pretranslateTotal: progress.total,
      pretranslateDone: progress.done,
      pretranslateRemaining: pretranslateActive ? progress.waiting : 0,
    };
  }

  chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    switch (message.type) {
      case "SET_AUTO_ENABLED":
        setAutoEnabled(Boolean(message.enabled));
        break;
      case "TRANSLATE_VISIBLE_NOW": {
        const requested = translateVisibleNow();
        sendResponse({ ok: true, requested, stats: getPageStats() });
        return false;
      }
      case "PRETRANSLATE_CHAPTER": {
        startPretranslate()
          .then((info) => sendResponse({ ok: true, ...info, stats: getPageStats() }))
          .catch(() => sendResponse({ ok: false, error: t("errPretranslateStart") }));
        return true;
      }
      case "STOP_PRETRANSLATE":
        stopPretranslate();
        break;
      case "TOGGLE_ORIGINAL":
        setShowOriginal(!showOriginal);
        break;
      case "CLEAR_GLOSSARY":
        resetGlossary();
        clearHot();
        receipts.clear();
        ready.clear();
        urlRecords.clear();
        bumpGeneration();
        Array.from(records.values()).forEach(untrack);
        break;
      case "GET_PAGE_STATS":
        verifyResidency().then(() => sendResponse({ ok: true, stats: getPageStats() }));
        return true;
      default:
        return false;
    }
    sendResponse({ ok: true, stats: getPageStats() });
    return false;
  });

  chrome.storage.onChanged.addListener((changes, area) => {
    if (area !== "local") return;
    for (const [key, change] of Object.entries(changes)) {
      if (key in settings) settings[key] = change.newValue;
    }
    if (changes.targetLang) {
      resetGlossary();
      loadGlossary();
    }
    if (changes.studyMode) {
      updateStudyClass();
    }
    if (
      changes.language ||
      changes.targetLang ||
      changes.model ||
      changes.llmUrl ||
      changes.llmModel ||
      changes.sfxMode ||
      changes.serverUrl
    ) {
      urlRecords.clear();
      clearHot();
      ready.clear();
      receipts.clear();
      pretranslateQueue = [];
      bumpGeneration();
      Array.from(records.values()).forEach(untrack);
      scan();
    }
    if (changes.autoEnabledByHost) setAutoEnabled(Boolean(settings.autoEnabledByHost?.[host]));
  });

  window.addEventListener(
    "keydown",
    (event) => {
      if (event.key === "Shift" && !shiftHeld) {
        shiftHeld = true;
        updateStudyClass();
      }
      if (!event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || event.code !== "KeyV") return;
      if (!Array.from(records.values()).some((record) => record.layer)) return;
      event.preventDefault();
      event.stopPropagation();
      if (!event.repeat) setShowOriginal(!showOriginal);
    },
    true
  );

  window.addEventListener(
    "keyup",
    (event) => {
      if (event.key === "Shift" && shiftHeld) {
        shiftHeld = false;
        updateStudyClass();
      }
    },
    true
  );

  window.addEventListener("blur", () => {
    if (shiftHeld) {
      shiftHeld = false;
      updateStudyClass();
    }
  });

  const isOwnNode = (node) => node.nodeType === 1 && Boolean(node.closest(LAYER_TAG));

  function startObserving() {
    new MutationObserver((mutations) => {
      const relevant = mutations.some((mutation) => {
        if (isOwnNode(mutation.target)) return false;
        if (mutation.type !== "childList") return true;
        const nodes = [...mutation.addedNodes, ...mutation.removedNodes];
        return nodes.some((node) => node.nodeName.toLowerCase() !== LAYER_TAG);
      });
      if (relevant) scheduleScan();
    }).observe(document.documentElement, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["src", "srcset", "data-src", "data-original", "class", "style", "hidden", "width", "height"],
    });

    window.addEventListener("popstate", scheduleScan);
    window.addEventListener("hashchange", scheduleScan);
    let lastHref = location.href;
    setInterval(() => {
      // Keep chapter pre-translation advancing even when the user switches to another tab.
      pretranslateStep();
      if (document.hidden) return;
      checkCanvasSignatures(); // Also drops stale overlays when auto mode is off.
      if (!autoEnabled) return;
      if (location.href !== lastHref) {
        lastHref = location.href;
        syncGlossaryKey();
        scan();
      } else if (
        getMangaImages().some((img) => {
          if (!isInViewport(img) || !isVisibleImage(img)) return false;
          const record = records.get(img);
          return !record || (record.status === "idle" && (!record.isCanvas || record.canvasSig !== null));
        })
      ) {
        scan();
      }
    }, HREF_WATCH_MS);

    document.addEventListener(
      "load",
      (event) => {
        const target = event.target;
        if (target instanceof HTMLImageElement && !target.classList.contains(OVERLAY_CLASS)) scheduleScan();
      },
      true
    );
    window.addEventListener("resize", () => {
      scheduleSync();
      scheduleScan();
    });
    document.addEventListener("scroll", scheduleSync, { capture: true, passive: true });
    const onEffectEnd = (event) => {
      if (isOwnNode(event.target)) return;
      scheduleSync();
      scheduleScan();
    };
    document.addEventListener("transitionend", onEffectEnd, true);
    document.addEventListener("animationend", onEffectEnd, true);
    document.addEventListener("touchend", scheduleCanvasCheck, { capture: true, passive: true });
    document.addEventListener("click", scheduleCanvasCheck, { capture: true, passive: true });
    window.addEventListener(
      "keydown",
      (event) => {
        if (!event.altKey && !event.ctrlKey && !event.metaKey && PAGE_TURN_KEYS.has(event.code)) scheduleCanvasCheck();
      },
      { capture: true, passive: true }
    );
    window.addEventListener("pagehide", () => { clearHot(); bumpGeneration(); });
    window.addEventListener("pageshow", (event) => {
      if (event.persisted) scan();
    });
  }

  chrome.storage.local.get(settings).then((stored) => {
    settings = { ...settings, ...stored };
    autoEnabled = Boolean(settings.autoEnabledByHost?.[host]);
    loadGlossary();
    startObserving();
    scan();
  });
})();
