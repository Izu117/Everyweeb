// Everyweeb content script: detects manga pages, requests local translation, and draws overlays.

(() => {
  const MIN_NATURAL_WIDTH = 350;
  const MIN_NATURAL_HEIGHT = 400;
  const MIN_RENDERED_SIZE = 200;
  const PREFETCH_COUNT = 2;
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

  const records = new Map();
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
  };
  let autoEnabled = false;
  let showOriginal = false;
  let generation = Date.now();
  let requestSequence = 0;
  let scanTimer = null;
  let syncFrame = null;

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

  const sourceOf = (img) => img.currentSrc || img.src;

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

  function isInViewport(img, margin = 200) {
    const rect = img.getBoundingClientRect();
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
    return Array.from(document.images)
      .filter(isMangaImage)
      .map((img) => ({ img, top: Math.round(img.getBoundingClientRect().top) }))
      .sort((a, b) => a.top - b.top)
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
      contextOut: [],
      layer: null,
      overlay: null,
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
    releaseHost(record);
    removeLayer(record);
    records.delete(record.img);
    record.requestId = null;
  }

  function scan() {
    const before = records.size;
    const cancelled = [];
    let removed = 0;
    for (const record of Array.from(records.values())) {
      const { img } = record;
      const changed = sourceOf(img) !== record.src || img.getAttribute("src") !== record.srcAttribute;
      if (!img.isConnected || changed) {
        if (record.status === "pending") cancelled.push(record.requestId);
        untrack(record);
        removed++;
        if (img.isConnected) scanOnLoad(img);
      }
    }
    if (cancelled.length) send({ type: "CANCEL_REQUESTS", requestIds: cancelled });
    if (before > 0 && removed === before) bumpGeneration();
    Array.from(document.images).filter(isLoadingPage).forEach(scanOnLoad);
    getMangaImages().forEach(track);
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
    send({ type: "CANCEL_STALE", frameGeneration: generation });
  }

  function pump() {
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
      if (record?.status === "done") context.unshift(...record.contextOut);
    }
    return context.slice(-CONTEXT_LIMIT);
  }

  function request(record, priority, pages, { manual = false } = {}) {
    if (record.status === "done") return;
    if (record.status === "error" && !manual) return;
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

  async function run(record, priority, context) {
    const requestId = `${generation}-${++requestSequence}`;
    const startedAt = performance.now();
    record.status = "pending";
    record.priority = priority;
    record.requestId = requestId;
    ensureLayer(record);
    setBadge(record, "pending", t("badgePending"));

    const isStale = () => record.requestId !== requestId || sourceOf(record.img) !== record.src;
    const src = record.src;
    const isInline = /^(blob|data):/i.test(src);
    const message = {
      type: "TRANSLATE_IMAGE",
      requestId,
      imageUrl: isInline ? "" : src,
      fallbackBase64: isInline ? await readInPage(record.img, src) : null,
      language: settings.language,
      targetLang: settings.targetLang || "en",
      model: settings.model || "auto",
      sfxMode: settings.sfxMode || "replace",
      priority,
      context,
      frameGeneration: generation,
    };
    if (isStale()) return;
    message.priority = record.priority;
    let response = await send(message);

    if (!isStale() && response?.code === "IMAGE_FETCH_FAILED" && !message.fallbackBase64) {
      const fallbackBase64 = await readInPage(record.img, src);
      if (fallbackBase64 && !isStale()) {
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
      await show(record, response.result, performance.now() - startedAt, requestId);
    }
    pump();
  }

  async function readInPage(img, src) {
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
  }

  async function show(record, result, elapsedMs, requestId) {
    if (!result.image_base64) {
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
    ensureLayer(record);
    const { overlay } = record;
    overlay.src = isDataUrl ? encoded : `data:${mime};base64,${encoded}`;
    try {
      await overlay.decode();
    } catch {
      if (record.requestId === requestId) fail(record, t("errRenderImage"));
      return;
    }
    if (record.requestId !== requestId) return;
    record.status = "done";
    record.contextOut = Array.isArray(result.context_out) ? result.context_out.slice(-CONTEXT_LIMIT) : [];
    overlay.classList.add("everyweeb-ready");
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

    layer.append(overlay, badge);
    record.layer = layer;
    record.overlay = overlay;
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
    record.layer = record.overlay = record.badge = null;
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
    if (!layer || !img.isConnected) return;
    const style = getComputedStyle(img);
    if (!img.offsetWidth || !isVisibleImage(img)) {
      setStyle(layer, "display", "none");
      return;
    }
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
      const imgRect = img.getBoundingClientRect();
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

  function setShowOriginal(value) {
    showOriginal = value;
    for (const record of records.values()) {
      record.overlay?.classList.toggle("everyweeb-hidden", value);
    }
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
      bumpGeneration();
    }
  }

  function translateVisibleNow() {
    scan();
    setShowOriginal(false);
    const pages = getMangaImages();
    const visible = [];
    pages.forEach((img, index) => {
      const rect = img.getBoundingClientRect();
      const onScreen = rect.bottom > 0 && rect.top < innerHeight && rect.right > 0 && rect.left < innerWidth;
      if (onScreen && isVisibleImage(img)) visible.push(index);
    });
    visible.forEach((index) => request(track(pages[index]), "high", pages, { manual: true }));
    if (visible.length) prefetchAfter(visible[visible.length - 1], pages);
    return visible.length;
  }

  function getPageStats() {
    const pages = getMangaImages();
    const count = (status) => pages.filter((img) => records.get(img)?.status === status).length;
    return {
      host,
      detected: pages.length,
      translated: count("done"),
      pending: count("pending"),
      errors: count("error"),
      autoEnabled,
      showOriginal,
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
      case "TOGGLE_ORIGINAL":
        setShowOriginal(!showOriginal);
        break;
      case "GET_PAGE_STATS":
        break;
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
    if (changes.language || changes.targetLang || changes.model || changes.sfxMode || changes.serverUrl) {
      bumpGeneration();
      Array.from(records.values()).forEach(untrack);
      scan();
    }
    if (changes.autoEnabledByHost) setAutoEnabled(Boolean(settings.autoEnabledByHost?.[host]));
  });

  window.addEventListener(
    "keydown",
    (event) => {
      if (!event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || event.code !== "KeyV") return;
      if (!Array.from(records.values()).some((record) => record.layer)) return;
      event.preventDefault();
      event.stopPropagation();
      if (!event.repeat) setShowOriginal(!showOriginal);
    },
    true
  );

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
      attributeFilter: ["src", "srcset", "data-src", "data-original", "class", "style", "hidden"],
    });

    window.addEventListener("popstate", scheduleScan);
    window.addEventListener("hashchange", scheduleScan);
    let lastHref = location.href;
    setInterval(() => {
      if (!autoEnabled || document.hidden) return;
      if (location.href !== lastHref) {
        lastHref = location.href;
        scan();
      } else if (
        getMangaImages().some(
          (img) => isInViewport(img) && isVisibleImage(img) && (!records.has(img) || records.get(img).status === "idle")
        )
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
    window.addEventListener("pagehide", () => bumpGeneration());
    window.addEventListener("pageshow", (event) => {
      if (event.persisted) scan();
    });
  }

  chrome.storage.local.get(settings).then((stored) => {
    settings = { ...settings, ...stored };
    autoEnabled = Boolean(settings.autoEnabledByHost?.[host]);
    startObserving();
    scan();
  });
})();
