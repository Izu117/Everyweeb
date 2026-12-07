// Everyweeb popup: localized UI, server status, per-site switch, and controls.

const DEFAULT_SERVER_URL = "http://127.0.0.1:8765";
const DEFAULTS = {
  serverUrl: DEFAULT_SERVER_URL,
  autoEnabledByHost: {},
  language: "auto",
  model: "auto",
  sfxMode: "replace",
  targetLang: "en",
  llmUrl: "",
  llmModel: "",
  studyMode: false,
};
const HEALTH_INTERVAL_MS = 5000;
const STATS_INTERVAL_MS = 1000;

const $ = (id) => document.getElementById(id);
let tab = null;
let host = "";
let lastServerUrl = DEFAULT_SERVER_URL;
let lastLlmUrl = "";
let pretranslateActive = false;
const baseOptionLabels = new Map();

function t(key, subs = [], fallback = "") {
  const value = chrome.i18n?.getMessage?.(key, Array.isArray(subs) ? subs.map(String) : [String(subs)]);
  return value || fallback || key;
}

function localizeDocument() {
  document.documentElement.lang = chrome.i18n?.getUILanguage?.() || "en";
  for (const node of document.querySelectorAll("[data-i18n]")) {
    const translated = t(node.dataset.i18n, [], node.textContent);
    if (translated) node.textContent = translated;
  }
  for (const option of $("model").options) {
    baseOptionLabels.set(option.value, option.textContent);
  }
}

function setNotice(text, isError = false) {
  $("notice").textContent = text;
  $("notice").classList.toggle("bad", isError);
}

function setStatus(tone, text) {
  $("status-dot").className = `dot ${tone}`;
  $("status-text").textContent = text;
}

async function sendToBackground(message) {
  try {
    return await chrome.runtime.sendMessage(message);
  } catch {
    return { ok: false, error: t("errWorkerDisconnected") };
  }
}

async function sendToPage(message) {
  if (!tab || !host) return null;
  try {
    return await chrome.tabs.sendMessage(tab.id, message);
  } catch {
    return null;
  }
}

function annotateInstalledModels(health) {
  if (!Array.isArray(health.models_installed)) return;
  const installed = new Set(health.models_installed);
  const notInstalled = t("modelNotDownloaded", [], "not downloaded");
  for (const option of $("model").options) {
    const base = baseOptionLabels.get(option.value) || option.textContent;
    if (option.value === "auto") {
      option.textContent = health.default_model ? `${base} [${health.default_model}]` : base;
      continue;
    }
    option.textContent = installed.has(option.value) ? base : `${base} (${notInstalled})`;
  }
}

async function refreshHealth() {
  const response = await sendToBackground({ type: "HEALTH_CHECK" });
  if (!response?.ok) {
    const detail = response?.error || "";
    const serverError = /\b[45]\d\d\b/.test(detail);
    setStatus("bad", serverError ? detail : t("statusOffline"));
    $("status-text").title = detail;
    return;
  }
  const health = response.data;
  annotateInstalledModels(health);
  const titleParts = [];
  if (health.model) titleParts.push(`Model: ${health.model}`);
  if (health.profile) titleParts.push(`Profile: ${health.profile}`);
  if (health.backend) titleParts.push(`Backend: ${health.backend}`);
  $("status-text").title = titleParts.join(" · ");

  const parts = [health.ready ? t("statusConnected") : t("statusLoading")];
  if (Number.isFinite(health.vram_used_mb) && Number.isFinite(health.vram_total_mb) && health.vram_total_mb > 0) {
    const gb = (mb) => (mb / 1024).toFixed(1);
    parts.push(`${gb(health.vram_used_mb)} / ${gb(health.vram_total_mb)} GB VRAM`);
  }
  setStatus(health.ready ? "good" : "warn", parts.join(" · "));
}

async function refreshStats() {
  const response = await sendToPage({ type: "GET_PAGE_STATS" });
  const available = Boolean(response?.ok);
  $("translate-now").disabled = !available;
  $("toggle-original").disabled = !available;
  $("pretranslate-chapter").disabled = !available;
  pretranslateActive = available && Boolean(response.stats.pretranslateActive);
  const preDone = response?.stats?.pretranslateDone ?? 0;
  const preTotal = response?.stats?.pretranslateTotal ?? 0;
  $("pretranslate-chapter").textContent = pretranslateActive
    ? preTotal > 0
      ? t("btnStopPretranslateProgress", [preDone, preTotal])
      : t("btnStopPretranslateRemaining", [response.stats.pretranslateRemaining ?? 0])
    : t("btnPretranslateChapter");
  if (!host) {
    $("page-stats").textContent = t("statsUnsupported");
    return;
  }
  if (!available) {
    $("page-stats").textContent = t("statsReload");
    return;
  }
  const { detected, chapterTotal, chapterTranslated, translated, pending, errors } = response.stats;
  const totalPages = Math.max(detected || 0, chapterTotal || 0);
  const donePages = totalPages > detected ? Math.max(translated || 0, chapterTranslated || 0) : translated || 0;
  const parts = [t("statsDetected", [totalPages]), t("statsTranslated", [donePages])];
  if (pending) parts.push(t("statsPending", [pending]));
  if (errors) parts.push(t("statsErrors", [errors]));
  $("page-stats").textContent = parts.join(" · ");
}

function normalizeServerUrl(value) {
  const text = value.trim() || DEFAULT_SERVER_URL;
  try {
    const url = new URL(text);
    if (url.protocol !== "http:" || !["127.0.0.1", "localhost"].includes(url.hostname)) return null;
    return url.origin + url.pathname.replace(/\/+$/, "");
  } catch {
    return null;
  }
}

function normalizeLlmUrl(value) {
  const text = value.trim();
  if (!text) return "";
  try {
    const url = new URL(text);
    if (url.protocol !== "http:" || !["127.0.0.1", "localhost", "[::1]"].includes(url.hostname)) return null;
    return url.origin + url.pathname.replace(/\/+$/, "");
  } catch {
    return null;
  }
}

async function detectExternalModels(urlValue) {
  const normalized = normalizeLlmUrl(urlValue);
  if (!normalized) {
    setNotice(t("noticeLlmInvalid"), true);
    return;
  }
  const btn = $("detect-llm-models");
  btn.disabled = true;
  const response = await sendToBackground({ type: "LIST_EXTERNAL_MODELS", url: normalized });
  btn.disabled = false;
  if (!response?.ok) {
    setNotice(response?.error || t("noticeLlmInvalid"), true);
    return;
  }
  const models = Array.isArray(response.data?.models) ? response.data.models : [];
  const list = $("llm-model-list");
  list.replaceChildren(
    ...models.map((id) => {
      const option = document.createElement("option");
      option.value = id;
      return option;
    })
  );
  if (models.length) {
    if (!$("llm-model").value.trim()) {
      $("llm-model").value = models[0];
      await chrome.storage.local.set({ llmModel: models[0] });
    }
    setNotice(t("noticeLlmModelsFound", [models.length]));
  } else {
    setNotice(t("noticeLlmModelsEmpty"), true);
  }
}

async function init() {
  localizeDocument();
  const settings = await chrome.storage.local.get(DEFAULTS);
  $("language").value = settings.language;
  $("target-lang").value = settings.targetLang || DEFAULTS.targetLang;
  $("model").value = settings.model || DEFAULTS.model;
  $("sfx-mode").value = settings.sfxMode || "replace";
  $("study-toggle").checked = Boolean(settings.studyMode);
  $("llm-url").value = settings.llmUrl || "";
  $("llm-model").value = settings.llmModel || "";
  lastLlmUrl = settings.llmUrl || "";
  $("server-url").value = settings.serverUrl;
  lastServerUrl = settings.serverUrl;

  [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  try {
    const url = new URL(tab.url);
    if (url.protocol === "http:" || url.protocol === "https:") host = url.hostname;
  } catch {
    // Browser-internal pages expose no usable URL.
  }
  $("site-host").textContent = host || t("browserPage");
  $("auto-toggle").disabled = !host;
  $("auto-toggle").checked = Boolean(settings.autoEnabledByHost[host]);

  $("auto-toggle").addEventListener("change", async (event) => {
    const enabled = event.target.checked;
    const { autoEnabledByHost } = await chrome.storage.local.get({ autoEnabledByHost: {} });
    if (enabled) autoEnabledByHost[host] = true;
    else delete autoEnabledByHost[host];
    await chrome.storage.local.set({ autoEnabledByHost });
    await sendToPage({ type: "SET_AUTO_ENABLED", enabled });
    setNotice(enabled ? t("noticeAutoOn") : t("noticeAutoOff"));
    refreshStats();
  });

  for (const [id, key] of [
    ["language", "language"],
    ["target-lang", "targetLang"],
    ["model", "model"],
    ["sfx-mode", "sfxMode"],
  ]) {
    $(id).addEventListener("change", (event) => chrome.storage.local.set({ [key]: event.target.value }));
  }

  $("study-toggle").addEventListener("change", async (event) => {
    const enabled = event.target.checked;
    await chrome.storage.local.set({ studyMode: enabled });
    setNotice(enabled ? t("noticeStudyOn") : t("noticeStudyOff"));
  });

  const saveLlmPreset = async (urlValue, defaultModel = "") => {
    $("llm-url").value = urlValue;
    lastLlmUrl = urlValue;
    const update = { llmUrl: urlValue };
    if (!urlValue) {
      $("llm-model").value = "";
      update.llmModel = "";
    } else if (defaultModel && !$("llm-model").value.trim()) {
      $("llm-model").value = defaultModel;
      update.llmModel = defaultModel;
    }
    await chrome.storage.local.set(update);
    setNotice(t("noticeLlmSaved"));
    if (urlValue) detectExternalModels(urlValue);
  };

  $("llm-preset-ollama").addEventListener("click", () => saveLlmPreset("http://127.0.0.1:11434/v1", "qwen3:4b"));
  $("llm-preset-lmstudio").addEventListener("click", () => saveLlmPreset("http://127.0.0.1:1234/v1"));
  $("llm-preset-builtin").addEventListener("click", () => saveLlmPreset(""));

  $("llm-url").addEventListener("change", async (event) => {
    const normalized = normalizeLlmUrl(event.target.value);
    if (normalized === null) {
      event.target.value = lastLlmUrl;
      setNotice(t("noticeLlmInvalid"), true);
      return;
    }
    event.target.value = normalized;
    lastLlmUrl = normalized;
    await chrome.storage.local.set({ llmUrl: normalized });
    setNotice(t("noticeLlmSaved"));
  });

  $("llm-model").addEventListener("change", async (event) => {
    const modelName = event.target.value.trim();
    event.target.value = modelName;
    await chrome.storage.local.set({ llmModel: modelName });
    setNotice(t("noticeLlmSaved"));
  });

  $("detect-llm-models").addEventListener("click", () => detectExternalModels($("llm-url").value));

  $("server-url").addEventListener("change", async (event) => {
    const serverUrl = normalizeServerUrl(event.target.value);
    if (!serverUrl) {
      event.target.value = lastServerUrl;
      setNotice(t("noticeServerInvalid"), true);
      return;
    }
    event.target.value = serverUrl;
    await chrome.storage.local.set({ serverUrl });
    lastServerUrl = serverUrl;
    setNotice(t("noticeServerSaved"));
    refreshHealth();
  });

  $("translate-now").addEventListener("click", async () => {
    const response = await sendToPage({ type: "TRANSLATE_VISIBLE_NOW" });
    if (!response?.ok) setNotice(t("noticeNoPageContact"), true);
    else if (!response.requested) setNotice(t("noticeNoPagesVisible"), true);
    else if (!$("auto-toggle").checked) setNotice(t("noticeTranslatingAutoOff", [response.requested]));
    else setNotice(t("noticeTranslating", [response.requested]));
    refreshStats();
  });

  $("pretranslate-chapter").addEventListener("click", async () => {
    const stopping = pretranslateActive;
    const response = await sendToPage({ type: stopping ? "STOP_PRETRANSLATE" : "PRETRANSLATE_CHAPTER" });
    if (!response?.ok) setNotice(t("noticeNoPageContact"), true);
    else if (stopping) setNotice(t("noticePretranslateStopped"));
    else if (!response.started && response.reason === "dynamic_viewer") {
      setNotice(t("noticePretranslateDynamicViewer"));
    } else if (!response.started) {
      setNotice(t("noticePretranslateNone"), true);
    } else {
      setNotice(t("noticePretranslateStarted", [response.remaining, response.total]));
    }
    refreshStats();
  });

  $("toggle-original").addEventListener("click", async () => {
    const response = await sendToPage({ type: "TOGGLE_ORIGINAL" });
    if (response?.ok) {
      setNotice(response.stats.showOriginal ? t("noticeShowingOriginal") : t("noticeShowingTranslated"));
    }
  });

  $("clear-cache").addEventListener("click", async (event) => {
    const button = event.currentTarget;
    button.disabled = true;
    const response = await sendToBackground({ type: "CLEAR_CACHE" });
    button.disabled = false;
    if (response?.ok) setNotice(t("noticeCacheCleared", [response.data.cleared ?? 0]));
    else setNotice(response?.error || t("noticeCacheFailed"), true);
  });

  refreshStats();
  refreshHealth();
  setInterval(refreshStats, STATS_INTERVAL_MS);
  setInterval(refreshHealth, HEALTH_INTERVAL_MS);
}

init();
