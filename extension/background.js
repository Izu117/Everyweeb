// Everyweeb service worker: settings defaults, local server calls, and translation queue.

const DEFAULT_SETTINGS = {
  serverUrl: "http://127.0.0.1:8765",
  autoEnabledByHost: {},
  language: "auto",
  model: "auto",
  sfxMode: "replace",
  targetLang: "en",
  llmUrl: "",
  llmModel: "",
  studyMode: false,
};

const TARGET_LANGUAGES = new Set(["en", "vi", "es", "pt-BR", "id", "fr", "de", "ru"]);

const MAX_CONCURRENT = 2;
const MAX_QUEUE = 18;
const HEALTH_TIMEOUT_MS = 3000;
const CLEAR_TIMEOUT_MS = 10000;
const IMAGE_TIMEOUT_MS = 30000;
const TRANSLATE_TIMEOUT_MS = 180000;
const MAX_IMAGE_BYTES = 40 * 1024 * 1024;
const KEEPALIVE_MS = 20000;
const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost"]);

const queue = [];
const activeJobs = new Set();
const tabGeneration = new Map();
const tabSessions = new Map(); // tabId -> "tab-<tabId>-<random>", mirrored in chrome.storage.session
const translatedTabs = new Set(); // tabs that have pages cached on the server
const SESSION_STORAGE_KEY = "everyweebTabSessions";
let sessionStoreLoaded = null;

function loadTabSessions() {
  if (!sessionStoreLoaded) {
    sessionStoreLoaded = (chrome.storage.session?.get({ [SESSION_STORAGE_KEY]: {} }) || Promise.resolve({}))
      .then((stored) => {
        const map = stored?.[SESSION_STORAGE_KEY];
        if (map && typeof map === "object") {
          for (const [key, value] of Object.entries(map)) {
            const id = Number(key);
            if (Number.isInteger(id) && typeof value === "string" && value) {
              if (!tabSessions.has(id)) tabSessions.set(id, value);
              translatedTabs.add(id);
            }
          }
        }
      })
      .catch(() => {});
  }
  return sessionStoreLoaded;
}

function persistTabSessions() {
  if (!chrome.storage.session?.set) return;
  const serialized = {};
  for (const [id, sessionId] of tabSessions.entries()) {
    if (translatedTabs.has(id)) serialized[String(id)] = sessionId;
  }
  chrome.storage.session.set({ [SESSION_STORAGE_KEY]: serialized }).catch(() => {});
}
let activeCount = 0;
let sequence = 0;
let keepAliveTimer = null;
let nextRuleId = 10000;

function t(key, subs = [], fallback = "") {
  const value = chrome.i18n?.getMessage?.(key, Array.isArray(subs) ? subs.map(String) : [String(subs)]);
  return value || fallback || key;
}

chrome.runtime.onInstalled.addListener(async () => {
  const stored = await chrome.storage.local.get(Object.keys(DEFAULT_SETTINGS));
  const missing = {};
  for (const [key, value] of Object.entries(DEFAULT_SETTINGS)) {
    if (stored[key] === undefined) missing[key] = value;
  }
  if (Object.keys(missing).length) await chrome.storage.local.set(missing);
});

async function getServerUrl() {
  const { serverUrl } = await chrome.storage.local.get({ serverUrl: DEFAULT_SETTINGS.serverUrl });
  let url;
  try {
    url = new URL(serverUrl);
  } catch {
    throw new Error(t("errInvalidServerUrl"));
  }
  if (url.protocol !== "http:" || !LOOPBACK_HOSTS.has(url.hostname)) {
    throw new Error(t("errLoopbackOnly"));
  }
  return url.origin + url.pathname.replace(/\/+$/, "");
}

function combineSignals(signalA, timeoutMs) {
  if (!signalA) return AbortSignal.timeout(timeoutMs);
  if (AbortSignal.any) return AbortSignal.any([signalA, AbortSignal.timeout(timeoutMs)]);
  const controller = new AbortController();
  if (signalA.aborted) {
    controller.abort(signalA.reason);
    return controller.signal;
  }
  const onAbort = () => controller.abort(signalA.reason);
  const timer = setTimeout(() => controller.abort(new DOMException("Timed out", "TimeoutError")), timeoutMs);
  signalA.addEventListener("abort", onAbort, { once: true });
  controller.signal.addEventListener(
    "abort",
    () => {
      clearTimeout(timer);
      signalA.removeEventListener("abort", onAbort);
    },
    { once: true }
  );
  return controller.signal;
}

async function callServer(path, options, timeoutMs, signal, profile) {
  const base = await getServerUrl();
  const sent = performance.now();
  let response;
  try {
    response = await fetch(base + path, { ...options, redirect: "error", signal: combineSignals(signal, timeoutMs) });
  } catch (error) {
    if (error.name === "TimeoutError") throw new Error(t("errTimeout"));
    throw new Error(t("errServerUnreachable"));
  }
  const headersAt = performance.now();
  let body = null;
  try {
    body = await response.json();
  } catch {
    // Non-JSON bodies are reported through the status check below.
  }
  if (!response.ok) {
    const detail = body && (body.error || body.message || body.detail);
    const statusText = t("errServerStatus", [response.status], `Server error ${response.status}`);
    throw new Error(`${statusText}${detail ? `: ${detail}` : ""}`);
  }
  if (!body) throw new Error(t("errUnreadableResponse"));
  if (profile) {
    // Fetch exposes headers, not the last uploaded byte. Remove server residence from TTFB.
    profile.upload_ms = Math.max(0, headersAt - sent - (body.timings?.total_ms || 0));
    profile.download_ms = performance.now() - headersAt;
    body.client = profile;
  }
  return body;
}

function bytesToBase64(bytes) {
  const chunkSize = 0x8000;
  const chunks = [];
  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    chunks.push(String.fromCharCode.apply(null, bytes.subarray(offset, offset + chunkSize)));
  }
  return btoa(chunks.join(""));
}

function dataUrlToBytes(value) {
  let payload = value;
  if (value.startsWith("data:")) {
    const comma = value.indexOf(",");
    if (comma < 0) throw new Error(t("errImageFetchFailed"));
    payload = value.slice(comma + 1);
    if (!/;base64$/i.test(value.slice(0, comma))) {
      throw new Error(t("errImageFetchFailed"));
    }
  }
  const binary = atob(payload);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

function parseHttpUrl(value) {
  try {
    const url = new URL(value);
    return url.protocol === "http:" || url.protocol === "https:" ? url : null;
  } catch {
    return null;
  }
}

function isBlockedIPv4([a, b]) {
  return (
    a === 0 ||
    a === 10 ||
    a === 127 ||
    (a === 100 && b >= 64 && b <= 127) ||
    (a === 169 && b === 254) ||
    (a === 172 && b >= 16 && b <= 31) ||
    (a === 192 && b === 168)
  );
}

function expandIPv6(address) {
  let canonical;
  try {
    canonical = new URL(`http://[${address}]/`).hostname.slice(1, -1);
  } catch {
    return null;
  }
  const [head, tail] = canonical.split("::");
  const left = head ? head.split(":") : [];
  const right = tail ? tail.split(":") : [];
  const fill = tail === undefined ? [] : Array(8 - left.length - right.length).fill("0");
  return [...left, ...fill, ...right].map((group) => parseInt(group, 16));
}

function isBlockedImageHost(hostname) {
  const host = String(hostname || "")
    .toLowerCase()
    .replace(/\.+$/, "")
    .replace(/^\[(.*)\]$/, "$1")
    .replace(/\.+$/, "");
  if (!host || host === "localhost" || /\.(localhost|local|internal)$/.test(host)) return true;

  if (host.includes(":")) {
    const groups = expandIPv6(host);
    if (!groups) return true;
    const zeros = (count) => groups.slice(0, count).every((group) => group === 0);
    if (zeros(7) && groups[7] <= 1) return true;
    if ((groups[0] & 0xfe00) === 0xfc00 || (groups[0] & 0xffc0) === 0xfe80) return true;
    if (zeros(5) && groups[5] === 0xffff) {
      return isBlockedIPv4([groups[6] >> 8, groups[6] & 0xff, groups[7] >> 8, groups[7] & 0xff]);
    }
    return false;
  }

  const labels = host.split(".");
  if (!/^(\d+|0x[0-9a-f]*)$/.test(labels[labels.length - 1])) return false;
  const plain = labels.length === 4 && labels.every((l) => /^(0|[1-9]\d{0,2})$/.test(l) && Number(l) <= 255);
  return !plain || isBlockedIPv4(labels.map(Number));
}

async function fetchImageBytes(imageUrl, { credentials = "omit", cache = "force-cache", signal } = {}) {
  const parsedUrl = parseHttpUrl(imageUrl);
  if (!parsedUrl) throw new Error("unsupported image URL");
  if (isBlockedImageHost(parsedUrl.hostname)) throw new Error(`blocked image host ${parsedUrl.hostname}`);
  const response = await fetch(imageUrl, {
    credentials,
    cache,
    signal: signal || AbortSignal.timeout(IMAGE_TIMEOUT_MS),
  });
  const finalUrl = parseHttpUrl(response.url);
  if (!finalUrl || isBlockedImageHost(finalUrl.hostname)) throw new Error("blocked redirect target");
  if (!response.ok) {
    throw Object.assign(new Error(`HTTP ${response.status}`), { status: response.status });
  }
  const type = response.headers.get("content-type") || "";
  if (type.startsWith("text/")) {
    throw Object.assign(new Error(`unexpected content type ${type}`), { textResponse: true });
  }
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (!bytes.length) throw new Error("empty body");
  return bytes;
}

async function withReferer(imageUrl, referer, task) {
  const ruleId = nextRuleId++;
  const raw = imageUrl.href.split("#")[0];
  const special = raw.search(/[|*]/);
  const urlFilter = special >= 0 ? `|${raw.slice(0, special)}*` : `|${raw}|`;
  try {
    await chrome.declarativeNetRequest.updateSessionRules({
      removeRuleIds: [ruleId],
      addRules: [
        {
          id: ruleId,
          priority: 1,
          condition: {
            urlFilter,
            requestDomains: [imageUrl.hostname],
            resourceTypes: ["xmlhttprequest", "other", "image"],
            tabIds: [chrome.tabs.TAB_ID_NONE],
          },
          action: { type: "modifyHeaders", requestHeaders: [{ header: "Referer", operation: "set", value: referer }] },
        },
      ],
    });
    return await task();
  } finally {
    await chrome.declarativeNetRequest.updateSessionRules({ removeRuleIds: [ruleId] }).catch(() => {});
  }
}

function sleepWithSignal(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason || new DOMException("Aborted", "AbortError"));
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal.reason || new DOMException("Aborted", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

async function downloadImage(imageUrl, senderTabUrl, jobSignal) {
  const image = parseHttpUrl(imageUrl);
  const page = parseHttpUrl(senderTabUrl);
  const credentials = image && page && image.origin === page.origin ? "include" : "omit";
  const attempt = (options) =>
    fetchImageBytes(imageUrl, { ...options, signal: combineSignals(jobSignal, IMAGE_TIMEOUT_MS) });
  try {
    return await attempt({ credentials });
  } catch (error) {
    if (jobSignal.aborted) throw error;
    if (error.status === 429 || error.status === 503) {
      await sleepWithSignal(2500, jobSignal);
      return attempt({ credentials, cache: "reload" });
    }
    // Some image CDNs answer 404 instead of 403 when Referer is omitted.
    const refused = error.status === 401 || error.status === 403 || error.status === 404;
    if (!(refused || error.textResponse)) throw error;
    const retry = { credentials, cache: "reload" };
    if (page && chrome.declarativeNetRequest?.updateSessionRules) {
      return withReferer(image, `${page.origin}/`, () => attempt(retry));
    }
    throw error;
  }
}

async function loadImageBytes({ imageUrl, fallbackBase64 }, senderTabUrl, signal) {
  if (fallbackBase64) return dataUrlToBytes(fallbackBase64);
  if (/^https?:/i.test(imageUrl || "")) {
    try {
      return await downloadImage(imageUrl, senderTabUrl, signal);
    } catch (error) {
      if (signal.aborted) throw error;
      console.warn("[Everyweeb] image fetch failed:", error.message);
    }
  }
  const failure = new Error(t("errImageFetchFailed"));
  failure.code = "IMAGE_FETCH_FAILED";
  throw failure;
}

// One stable id per tab, persisted in chrome.storage.session across MV3 worker restarts.
async function getTabSessionId(tabId) {
  await loadTabSessions();
  let sessionId = tabSessions.get(tabId);
  if (!sessionId) {
    sessionId = `tab-${tabId}-${crypto.randomUUID().replace(/-/g, "").slice(0, 12)}`;
    tabSessions.set(tabId, sessionId);
  }
  return sessionId;
}

function sanitizeGlossary(value) {
  const out = {};
  if (!value || typeof value !== "object" || Array.isArray(value)) return out;
  let count = 0;
  for (const [rawKey, rawValue] of Object.entries(value)) {
    if (count >= 48) break;
    if (typeof rawKey !== "string" || typeof rawValue !== "string") continue;
    const key = rawKey.trim();
    const val = rawValue.trim();
    if (!key || !val || key.length > 32 || val.length > 48) continue;
    out[key] = val;
    count += 1;
  }
  return out;
}

async function translate(job) {
  const profile = { extension_queue_ms: performance.now() - job.queuedAt };
  const { signal } = job.controller;
  const bytes = await loadImageBytes(job.payload, job.senderTabUrl, signal);
  if (bytes.length > MAX_IMAGE_BYTES) throw new Error(t("errImageTooLarge"));
  const { language, model, context, sfxMode, targetLang, llmUrl, llmModel } = job.payload;
  const sessionId = await getTabSessionId(job.tabId);
  translatedTabs.add(job.tabId);
  persistTabSessions();
  const requestBody = {
    image_base64: bytesToBase64(bytes),
    language: language || "auto",
    target_lang: TARGET_LANGUAGES.has(targetLang) ? targetLang : DEFAULT_SETTINGS.targetLang,
    mode: "web_redraw",
    model: model || DEFAULT_SETTINGS.model,
    sfx_mode: ["replace", "note", "keep"].includes(sfxMode) ? sfxMode : "replace",
    page_id: job.payload.pageId,
    precache_only: Boolean(job.payload.precacheOnly),
    priority: job.priority,
    capture_geometry: job.payload.geometry,
    context: Array.isArray(context) ? context.slice(-10) : [],
    glossary: sanitizeGlossary(job.payload.glossary),
    session_id: sessionId,
  };
  if (typeof llmUrl === "string" && llmUrl.trim()) {
    requestBody.llm_url = llmUrl.trim();
    if (typeof llmModel === "string" && llmModel.trim()) {
      requestBody.llm_model = llmModel.trim();
    }
  }
  const result = await callServer(
    "/v1/translate-page",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(requestBody),
    },
    TRANSLATE_TIMEOUT_MS,
    signal,
    profile
  );
  if (result.status !== "ok") {
    throw new Error(result.error || result.message || t("errTranslateFailed"));
  }
  if (job.payload.precacheOnly) {
    return {
      status: result.status,
      body_sha: result.body_sha,
      cache_body_sha: result.cache_body_sha,
      context_hash: result.context_hash,
      glossary_revision: result.glossary_revision,
      cache_scope: result.cache_scope,
      cached: Boolean(result.cached),
      context_out: Array.isArray(result.context_out) ? result.context_out : [],
      glossary_out: result.glossary_out || {},
      timings: result.timings || {},
    };
  }
  return result;
}

function updateKeepAlive() {
  if (activeCount > 0 && !keepAliveTimer) {
    keepAliveTimer = setInterval(() => chrome.runtime.getPlatformInfo(() => {}), KEEPALIVE_MS);
  } else if (activeCount === 0 && keepAliveTimer) {
    clearInterval(keepAliveTimer);
    keepAliveTimer = null;
  }
}

function takeNextJob() {
  if (!queue.length) return null;
  let best = 0;
  for (let i = 1; i < queue.length; i++) {
    const better =
      (queue[i].priority === "high" && queue[best].priority !== "high") ||
      (queue[i].priority === queue[best].priority && queue[i].seq < queue[best].seq);
    if (better) best = i;
  }
  if (queue[best].priority !== "high" &&
      [...activeJobs].filter(job => job.priority !== "high").length >= Math.max(1, MAX_CONCURRENT - 1)) return null;
  return queue.splice(best, 1)[0];
}

function drain() {
  while (activeCount < MAX_CONCURRENT) {
    const job = takeNextJob();
    if (!job) break;
    activeCount++;
    activeJobs.add(job);
    translate(job)
      .then(
        (result) => job.respond({ ok: true, result }),
        (error) => job.respond({ ok: false, error: error.message, code: error.code })
      )
      .finally(() => {
        activeJobs.delete(job);
        activeCount--;
        updateKeepAlive();
        drain();
      });
  }
  updateKeepAlive();
}

function dropJobs(predicate) {
  for (let i = queue.length - 1; i >= 0; i--) {
    if (predicate(queue[i])) {
      const [job] = queue.splice(i, 1);
      job.respond({ ok: false, dropped: true });
    }
  }
  for (const job of activeJobs) {
    if (!job.controller.signal.aborted && predicate(job)) {
      job.respond({ ok: false, dropped: true });
      job.controller.abort();
    }
  }
}

function trimQueue() {
  while (queue.length > MAX_QUEUE) {
    let oldest = -1;
    for (let i = 0; i < queue.length; i++) {
      if (queue[i].priority === "prefetch" && (oldest < 0 || queue[i].seq < queue[oldest].seq)) {
        oldest = i;
      }
    }
    if (oldest < 0) return;
    const [job] = queue.splice(oldest, 1);
    job.respond({ ok: false, dropped: true });
  }
}

function enqueue(payload, tabId, senderTabUrl, sendResponse) {
  let responded = false;
  const respond = (value) => {
    if (responded) return;
    responded = true;
    sendResponse(value);
  };
  const generation = payload.frameGeneration;
  if (tabGeneration.get(tabId) > generation) return respond({ ok: false, dropped: true });
  if (tabGeneration.get(tabId) !== generation) {
    tabGeneration.set(tabId, generation);
    dropJobs((job) => job.tabId === tabId && job.generation !== generation);
  }
  queue.push({
    queuedAt: performance.now(),
    payload,
    tabId,
    senderTabUrl,
    controller: new AbortController(),
    generation,
    requestId: payload.requestId,
    priority: payload.priority === "prefetch" ? "prefetch" : "high",
    seq: ++sequence,
    respond,
  });
  drain();
  trimQueue();
}

chrome.tabs.onRemoved.addListener(async (tabId) => {
  tabGeneration.delete(tabId);
  dropJobs((job) => job.tabId === tabId);
  await loadTabSessions();
  const sessionId = tabSessions.get(tabId);
  tabSessions.delete(tabId);
  const hadCache = translatedTabs.delete(tabId);
  persistTabSessions();
  // Closing a reader tab frees its translated pages in the server's RAM cache.
  if (hadCache && sessionId) {
    callServer(
      "/v1/cache/clear",
      { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ session_id: sessionId }) },
      CLEAR_TIMEOUT_MS
    ).catch(() => {});
  }
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (!message || typeof message !== "object") return false;
  const tabId = sender.tab ? sender.tab.id : message.tabId;
  const reply = (promise) => {
    promise.then(
      (data) => sendResponse({ ok: true, data }),
      (error) => sendResponse({ ok: false, error: error.message })
    );
    return true;
  };
  const forbid = () => {
    sendResponse({ ok: false, error: "Forbidden" });
    return false;
  };

  switch (message.type) {
    case "CACHE_SCOPE":
      return reply(callServer("/cache/scope", { cache: "no-store" }, HEALTH_TIMEOUT_MS));
    case "HEALTH_CHECK":
      if (sender.tab) return forbid();
      return reply(callServer("/health", { cache: "no-store" }, HEALTH_TIMEOUT_MS));
    case "LIST_EXTERNAL_MODELS": {
      if (sender.tab) return forbid();
      const query = encodeURIComponent(String(message.url || "").trim());
      return reply(callServer(`/v1/external-models?url=${query}`, { cache: "no-store" }, CLEAR_TIMEOUT_MS));
    }
    case "CLEAR_CACHE":
      if (sender.tab) return forbid();
      return reply(
        callServer("/v1/cache/clear", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ include_disk: true }) }, CLEAR_TIMEOUT_MS).then(async (data) => {
          // Tell open pages to drop their per-chapter glossary too.
          try {
            const tabs = await chrome.tabs.query({});
            tabs.forEach((tab) => chrome.tabs.sendMessage(tab.id, { type: "CLEAR_GLOSSARY" }).catch(() => {}));
          } catch {
            // Best effort.
          }
          return data;
        })
      );
    case "CACHE_CHECK":
      return reply(callServer("/cache/check", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pages: message.pages, settings: message.settings }),
      }, CLEAR_TIMEOUT_MS));
    case "PROFILE":
      return reply(callServer("/v1/profiler/traces", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(message.trace),
      }, CLEAR_TIMEOUT_MS));
    case "TRANSLATE_IMAGE":
      enqueue(message, tabId, sender.tab?.url || "", sendResponse);
      return true;
    case "CAPTURE_CANVAS_REGION": {
      if (!sender.tab || sender.tab.windowId == null || !sender.tab.active) {
        sendResponse({ ok: false, error: t("errTabNotVisible") });
        return false;
      }
      const ownsTab = async () => {
        const tab = await chrome.tabs.get(tabId).catch(() => null);
        return tab?.active && tab.windowId === sender.tab.windowId && tab.url === sender.tab.url;
      };
      ownsTab().then((active) => {
        if (!active) throw new Error(t("errTabNotVisible"));
        return chrome.tabs.captureVisibleTab(sender.tab.windowId, { format: "png" });
      }).then(
        async (dataUrl) => {
          sendResponse(await ownsTab()
            ? { ok: true, dataUrl } : { ok: false, error: t("errTabNotVisible") });
        },
        (error) => sendResponse({ ok: false, error: error?.message || t("errTabCaptureFailed") })
      );
      return true;
    }
    case "SET_PRIORITY": {
      const job = queue.find((j) => j.tabId === tabId && j.requestId === message.requestId);
      if (job) job.priority = message.priority === "prefetch" ? "prefetch" : "high";
      drain();
      sendResponse({ ok: true });
      return false;
    }
    case "CANCEL_REQUESTS": {
      if (!Array.isArray(message.requestIds)) {
        sendResponse({ ok: false, error: "Invalid requestIds" });
        return false;
      }
      const ids = new Set(message.requestIds);
      dropJobs((job) => job.tabId === tabId && ids.has(job.requestId));
      sendResponse({ ok: true });
      return false;
    }
    case "CANCEL_STALE":
      if (tabGeneration.get(tabId) > message.frameGeneration) return false;
      tabGeneration.set(tabId, message.frameGeneration);
      dropJobs((job) => job.tabId === tabId && job.generation !== message.frameGeneration);
      sendResponse({ ok: true });
      return false;
    default:
      return false;
  }
});
