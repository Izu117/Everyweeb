// MAIN-world helper: exposes full chapter image URLs from JS-driven
// single-page gallery readers to content.js without eval or extra permissions.

(() => {
  // Only signal paint activity, never expose canvas pixels to page scripts.
  if (window !== window.top) {
    try { void window.top.document; } catch { return; }
  }
  const dirty = new WeakSet();
  function watch(proto, names) {
    for (const name of names) {
      const draw = proto?.[name];
      if (typeof draw !== "function") continue;
      try {
        proto[name] = function (...args) {
          const result = Reflect.apply(draw, this, args);
          const canvas = this.canvas;
          if (canvas?.isConnected && canvas.width >= 200 && !dirty.has(canvas)) {
            dirty.add(canvas);
            requestAnimationFrame(() => {
              dirty.delete(canvas);
              canvas.dispatchEvent(new Event("everyweeb-paint"));
            });
          }
          return result;
        };
      } catch { /* Frozen prototype. Navigation signals still work. */ }
    }
  }
  watch(window.CanvasRenderingContext2D?.prototype, ["drawImage", "putImageData", "clearRect", "fillRect", "fillText"]);
  watch(window.ImageBitmapRenderingContext?.prototype, ["transferFromImageBitmap"]);
  for (const gl of [window.WebGLRenderingContext, window.WebGL2RenderingContext])
    watch(gl?.prototype, ["drawArrays", "drawElements"]);
  if (window !== window.top) return;

  const REQ_TYPE = "EVERYWEEB_CHAPTER_URLS_REQ";
  const RES_TYPE = "EVERYWEEB_CHAPTER_URLS_RES";

  function toAbsoluteHttp(raw) {
    if (!raw || typeof raw !== "string") return "";
    try {
      const url = new URL(raw, location.href);
      return url.protocol === "http:" || url.protocol === "https:" ? url.href : "";
    } catch {
      return "";
    }
  }

  function readGalleryReaderChapter() {
    const info = window.galleryinfo;
    const files =
      Array.isArray(window.our_galleryinfo) && window.our_galleryinfo.length
        ? window.our_galleryinfo
        : Array.isArray(info?.files)
          ? info.files
          : null;
    if (!info || !files || !files.length || typeof window.url_from_url_from_hash !== "function") {
      return null;
    }

    const activeImg = document.querySelector("#comicImages img");
    const activeSrc = toAbsoluteHttp(activeImg?.currentSrc || activeImg?.src || "");
    const activeUsesWebpOnly = /\.webp(?:[?#]|$)/i.test(activeSrc) && !/\.avif(?:[?#]|$)/i.test(activeSrc);
    const urls = [];
    for (const file of files) {
      if (!file || !file.hash) continue;
      let raw = "";
      try {
        const ext = file.hasavif && !activeUsesWebpOnly ? "avif" : "webp";
        raw = window.url_from_url_from_hash(info.id, file, ext);
      } catch {
        raw = "";
      }
      const abs = toAbsoluteHttp(raw);
      if (abs) urls.push(abs);
    }
    if (!urls.length) return null;

    let currentIndex = activeSrc ? urls.indexOf(activeSrc) : -1;
    if (currentIndex < 0) {
      const hashPage = parseInt(String(location.hash || "").replace(/^#/, ""), 10);
      currentIndex = Number.isFinite(hashPage) && hashPage >= 1 && hashPage <= urls.length ? hashPage - 1 : 0;
    }
    return { source: "js_gallery", urls, currentIndex };
  }

  window.addEventListener("message", (event) => {
    if (event.source !== window || !event.data || event.data.type !== REQ_TYPE) return;
    const requestId = event.data.requestId;
    let payload = { source: "none", urls: [], currentIndex: 0 };
    try {
      payload = readGalleryReaderChapter() || payload;
    } catch {
      // Reader globals not ready yet.
    }
    window.postMessage({ type: RES_TYPE, requestId, ...payload }, "*");
  });
})();
