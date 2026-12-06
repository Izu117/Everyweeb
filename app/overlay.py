"""Windows hotkey snipping and click-through manga translation overlay for Everyweeb."""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from functools import lru_cache
import io
import ipaddress
import queue
import sys
import threading
import tkinter as tk
from tkinter import font as tkfont
import unicodedata
from urllib.parse import urlparse

import httpx
from PIL import ImageGrab

from app.profiles import MODEL_IDS
from app.server import LANGUAGES, TARGET_LANGUAGES

HOTKEYS = {1: ("Q", "snip"), 2: ("R", "redo"), 3: ("X", "clear")}
CHROMA_KEY = "#FF00FF"
WS_EX_LAYERED = 0x80000
WS_EX_TRANSPARENT = 0x20
WS_EX_NOACTIVATE = 0x08000000
WM_HOTKEY, WM_QUIT = 0x0312, 0x0012


def enable_dpi_awareness(user32):
    modern = getattr(user32, "SetProcessDpiAwarenessContext", None)
    if modern is not None:
        modern.argtypes = (ctypes.c_void_p,)
        modern.restype = wintypes.BOOL
        if modern(-4):
            return
    user32.SetProcessDPIAware()


def virtual_screen_bbox(get_metric):
    x, y, width, height = (get_metric(metric) for metric in (76, 77, 78, 79))
    if width <= 0 or height <= 0:
        raise ValueError("Invalid virtual screen dimensions")
    return x, y, x + width, y + height


def selection_bbox(start, end, screen):
    left, top, right, bottom = screen
    x0, x1 = sorted((start[0], end[0]))
    y0, y1 = sorted((start[1], end[1]))
    return max(left, x0), max(top, y0), min(right, x1), min(bottom, y1)


def bubble_pixel_box(box, width, height):
    x0, y0, x1, y1 = box
    if max(box) <= 1.0001:
        x0, x1 = round(x0 * width), round(x1 * width)
        y0, y1 = round(y0 * height), round(y1 * height)
    return selection_bbox((x0, y0), (x1, y1), (0, 0, width, height))


def wrap_words(text, width, measure):
    lines = []
    for paragraph in text.splitlines():
        line = ""
        for word in paragraph.split():
            combined = f"{line} {word}" if line else word
            if measure(combined) <= width:
                line = combined
                continue
            if line:
                lines.append(line)
                line = ""
            for char in word:
                if measure(char) > width:
                    return []
                if line and measure(line + char) > width:
                    lines.append(line)
                    line = ""
                line += char
        if line:
            lines.append(line)
    return lines


def fit_text(text, width, height, measure, line_height, min_size=8, max_size=42):
    text = unicodedata.normalize("NFC", text)
    padding = max(2, min(6, min(width, height) // 12))
    width -= 2 * padding
    height -= 2 * padding
    for size in range(min(max_size, height), min_size - 1, -1):
        spacing = line_height(size)
        lines = wrap_words(text, width, lambda line: measure(line, size))
        if lines and spacing * len(lines) <= height:
            return size, lines, spacing
    return None


class Win32Windows:
    def __init__(self, user32):
        self.user32 = user32
        self.ancestor = user32.GetAncestor
        self.ancestor.argtypes = (wintypes.HWND, wintypes.UINT)
        self.ancestor.restype = wintypes.HWND
        self.get_style = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
        self.get_style.argtypes = (wintypes.HWND, ctypes.c_int)
        self.get_style.restype = ctypes.c_ssize_t
        self.set_style = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
        self.set_style.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t)
        self.set_style.restype = ctypes.c_ssize_t
        self.set_position = user32.SetWindowPos
        self.set_position.argtypes = (
            wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT
        )
        self.set_position.restype = wintypes.BOOL
        user32.GetSystemMetrics.argtypes = (ctypes.c_int,)
        user32.GetSystemMetrics.restype = ctypes.c_int

    def hwnd(self, window):
        handle = window.winfo_id()
        return self.ancestor(handle, 2) or handle

    def position(self, window, x, y, width, height):
        hwnd_topmost = wintypes.HWND(-1)
        if not self.set_position(self.hwnd(window), hwnd_topmost, x, y, width, height, 0x0210):
            raise ctypes.WinError()

    def click_through(self, window):
        hwnd = self.hwnd(window)
        index = -20
        style = self.get_style(hwnd, index)
        ctypes.set_last_error(0)
        if not self.set_style(hwnd, index, style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE):
            error = ctypes.get_last_error()
            if error:
                raise ctypes.WinError(error)
        if not self.set_position(hwnd, None, 0, 0, 0, 0, 0x0037):
            raise ctypes.WinError(ctypes.get_last_error())


class GlobalHotkeys:
    def __init__(self, user32, events):
        self.user32, self.events = user32, events
        message_args = (ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT)
        user32.PeekMessageW.argtypes = (*message_args, wintypes.UINT)
        user32.PeekMessageW.restype = wintypes.BOOL
        user32.GetMessageW.argtypes = message_args
        user32.GetMessageW.restype = wintypes.BOOL
        user32.RegisterHotKey.argtypes = (wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT)
        user32.RegisterHotKey.restype = wintypes.BOOL
        user32.UnregisterHotKey.argtypes = (wintypes.HWND, ctypes.c_int)
        user32.UnregisterHotKey.restype = wintypes.BOOL
        user32.PostThreadMessageW.argtypes = (wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        user32.PostThreadMessageW.restype = wintypes.BOOL
        self.current_thread_id = ctypes.windll.kernel32.GetCurrentThreadId
        self.current_thread_id.argtypes = ()
        self.current_thread_id.restype = wintypes.DWORD
        self.thread = threading.Thread(target=self.run, name="everyweeb-hotkeys", daemon=True)
        self.thread_id = None
        self.ready = threading.Event()

    def run(self):
        registered = []
        message = wintypes.MSG()
        user32 = self.user32
        try:
            user32.PeekMessageW(ctypes.byref(message), None, 0, 0, 0)
            self.thread_id = self.current_thread_id()
            for identity, (key, _) in HOTKEYS.items():
                if user32.RegisterHotKey(None, identity, 0x4006, ord(key)):
                    registered.append(identity)
                else:
                    print(f"Could not register Ctrl+Shift+{key}", file=sys.stderr)
            self.ready.set()
            while user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
                if message.message == WM_HOTKEY and message.wParam in HOTKEYS:
                    self.events.put(("hotkey", HOTKEYS[message.wParam][1]))
        finally:
            for identity in registered:
                user32.UnregisterHotKey(None, identity)
            self.ready.set()

    def close(self):
        self.ready.wait(timeout=1)
        if self.thread.is_alive() and self.thread_id is not None:
            self.user32.PostThreadMessageW(wintypes.DWORD(self.thread_id), WM_QUIT, 0, 0)
            self.thread.join(timeout=1)


class ScreenOverlay:
    def __init__(self, root, windows, server, language, target_lang, model):
        self.root, self.windows = root, windows
        self.server, self.language, self.target_lang, self.model = server.rstrip("/"), language, target_lang, model
        self.events = queue.SimpleQueue()
        self.hotkeys = GlobalHotkeys(windows.user32, self.events)
        self.selector = self.overlay = self.last_bbox = None
        self.capture_id = 0
        self.busy = False

        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.configure(bg="#171b23", padx=7, pady=6)
        root.geometry("+24+24")
        root.protocol("WM_DELETE_WINDOW", self.quit)
        self.status = tk.Canvas(root, width=16, height=19, bg="#171b23", highlightthickness=0)
        self.dot = self.status.create_oval(4, 6, 12, 14, fill="#d77672", width=0)
        self.status.pack(side="left")
        handle = tk.Label(root, text="Everyweeb", bg="#171b23", fg="#edf1f7", padx=5, cursor="fleur")
        handle.pack(side="left")
        for widget in (self.status, handle):
            widget.bind("<ButtonPress-1>", self.drag_start)
            widget.bind("<B1-Motion>", self.drag_move)
        self.lang_button = self.button(self.language_label(), self.toggle_language)
        self.target_button = self.button(self.target_lang.upper(), self.toggle_target)
        self.button("Snip  Ctrl+Shift+Q", self.snip)
        self.button("Redo  Ctrl+Shift+R", self.redo)
        self.button("Clear  Ctrl+Shift+X", self.clear)
        self.button("Quit", self.quit)
        self.hotkeys.thread.start()
        self.root.after(25, self.poll_events)
        self.root.after(0, self.check_health)

    def button(self, text, action):
        button = tk.Button(
            self.root, text=text, command=action, bg="#282e39", fg="#edf1f7", padx=5,
            activebackground="#3b4657", activeforeground="white", relief="flat", bd=0,
        )
        button.pack(side="left", padx=2)
        return button

    def drag_start(self, event):
        self.drag_offset = event.x_root - self.root.winfo_rootx(), event.y_root - self.root.winfo_rooty()

    def drag_move(self, event):
        dx, dy = self.drag_offset
        self.windows.position(self.root, event.x_root - dx, event.y_root - dy, self.root.winfo_width(), self.root.winfo_height())

    def language_label(self):
        return {"auto": "Auto", "ja": "JA", "zh-Hans": "ZH"}[self.language]

    def toggle_language(self):
        self.language = LANGUAGES[(LANGUAGES.index(self.language) + 1) % len(LANGUAGES)]
        self.lang_button.configure(text=self.language_label())

    def toggle_target(self):
        self.target_lang = TARGET_LANGUAGES[(TARGET_LANGUAGES.index(self.target_lang) + 1) % len(TARGET_LANGUAGES)]
        self.target_button.configure(text=self.target_lang.upper())

    def check_health(self):
        def read_health():
            try:
                reply = httpx.get(self.server + "/health", timeout=2, trust_env=False, follow_redirects=False)
                healthy = reply.is_success and reply.json().get("ready") is True
            except (httpx.HTTPError, ValueError, OSError):
                healthy = False
            self.events.put(("health", healthy))

        threading.Thread(target=read_health, name="everyweeb-health", daemon=True).start()

    def poll_events(self):
        while True:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "hotkey":
                getattr(self, value)()
            elif kind == "health":
                self.set_status("#70d9a2" if value else "#d77672")
                self.root.after(2000, self.check_health)
            else:
                identity, bbox, bubbles = value
                if identity == self.capture_id:
                    self.busy = False
                    if bubbles is None:
                        self.set_status("#d77672")
                    else:
                        self.set_status("#70d9a2")
                        self.show_overlay(bbox, bubbles)
        self.root.after(25, self.poll_events)

    def set_status(self, color):
        self.status.itemconfigure(self.dot, fill="#edbd68" if self.busy else color)

    def snip(self):
        if self.selector is not None:
            return
        left, top, right, bottom = virtual_screen_bbox(self.windows.user32.GetSystemMetrics)
        width, height = right - left, bottom - top
        screen = left, top, right, bottom
        self.capture_id += 1
        self.busy = False
        self.root.withdraw()
        if self.overlay is not None:
            self.overlay.withdraw()
        window = self.selector = tk.Toplevel(self.root)
        window.withdraw()
        window.overrideredirect(True)
        window.attributes("-topmost", True, "-alpha", 0.35)
        canvas = tk.Canvas(window, bg="#141a24", cursor="crosshair", highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        window.geometry(f"{width}x{height}{left:+d}{top:+d}")
        window.update_idletasks()
        self.windows.position(window, left, top, width, height)
        window.deiconify()
        self.windows.position(window, left, top, width, height)
        window.focus_force()
        anchor = outline = None

        def start(event):
            nonlocal anchor, outline
            anchor = event.x, event.y
            outline = canvas.create_rectangle(*anchor, *anchor, fill="#b1d2ff", outline="white", width=2)

        def move(event):
            if anchor is not None:
                canvas.coords(outline, *anchor, event.x, event.y)

        def finish(event):
            if anchor is None:
                self.cancel_snip()
                return
            bbox = selection_bbox((left + anchor[0], top + anchor[1]), (left + event.x, top + event.y), screen)
            if bbox[2] - bbox[0] < 3 or bbox[3] - bbox[1] < 3:
                self.cancel_snip()
                return
            self.capture(bbox)

        window.bind("<Escape>", lambda event: self.cancel_snip())
        canvas.bind("<ButtonPress-1>", start)
        canvas.bind("<B1-Motion>", move)
        canvas.bind("<ButtonRelease-1>", finish)

    def dismiss_selector(self):
        if self.selector is not None:
            self.selector.destroy()
            self.selector = None

    def cancel_snip(self):
        self.dismiss_selector()
        self.root.deiconify()
        if self.overlay is not None:
            self.overlay.deiconify()

    def destroy_overlay(self):
        if self.overlay is not None:
            fonts = getattr(self.overlay, "lettering_fonts", None)
            if callable(getattr(fonts, "cache_clear", None)):
                fonts.cache_clear()
                self.overlay.lettering_fonts = None
            self.overlay.destroy()
            self.overlay = None

    def clear(self):
        self.capture_id += 1
        self.busy = False
        self.dismiss_selector()
        self.destroy_overlay()
        self.root.deiconify()

    def redo(self):
        if self.last_bbox is not None:
            self.capture(self.last_bbox)

    def capture(self, bbox):
        self.dismiss_selector()
        self.destroy_overlay()
        self.root.withdraw()
        self.last_bbox = bbox
        self.capture_id += 1
        identity, language, target_lang = self.capture_id, self.language, self.target_lang
        self.busy = True
        self.set_status("#edbd68")

        def grab():
            if identity != self.capture_id:
                return
            try:
                image = ImageGrab.grab(bbox=bbox, all_screens=True)
            except OSError as error:
                print(f"Screen capture failed: {error}", file=sys.stderr)
                self.events.put(("translation", (identity, bbox, None)))
            else:
                threading.Thread(
                    target=self.translate,
                    args=(identity, bbox, language, target_lang, image),
                    name="everyweeb-translation",
                    daemon=True,
                ).start()
            finally:
                self.root.deiconify()

        self.root.after(50, grab)

    def translate(self, identity, bbox, language, target_lang, image):
        bubbles = None
        try:
            output = io.BytesIO()
            image.save(output, format="PNG")
            response = httpx.post(
                self.server + "/v1/translate-page",
                files={"image": ("screen.png", output.getvalue(), "image/png")},
                data={
                    "mode": "fast_overlay",
                    "priority": "high",
                    "language": language,
                    "target_lang": target_lang,
                    "model": self.model,
                },
                timeout=180,
                trust_env=False,
                follow_redirects=False,
            )
            response.raise_for_status()
            bubbles = response.json()["bubbles"]
        except (httpx.HTTPError, ValueError, KeyError, OSError) as error:
            print(f"Overlay translation failed: {error}", file=sys.stderr)
        self.events.put(("translation", (identity, bbox, bubbles)))

    def show_overlay(self, bbox, bubbles):
        self.destroy_overlay()
        if not any(not bubble["is_sfx"] and (bubble.get("text") or bubble.get("vi")) for bubble in bubbles):
            return
        left, top, right, bottom = bbox
        width, height = right - left, bottom - top
        window = self.overlay = tk.Toplevel(self.root)
        window.withdraw()
        window.overrideredirect(True)
        window.attributes("-topmost", True, "-disabled", True, "-transparentcolor", CHROMA_KEY)
        canvas = tk.Canvas(window, bg=CHROMA_KEY, highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        window.geometry(f"{width}x{height}{left:+d}{top:+d}")
        window.update_idletasks()
        self.windows.click_through(window)
        self.windows.position(window, left, top, width, height)
        window.deiconify()
        self.windows.position(window, left, top, width, height)

        @lru_cache(maxsize=42)
        def font(size):
            return tkfont.Font(root=window, family="Segoe UI", size=-size, weight="bold")

        window.lettering_fonts = font
        for bubble in bubbles:
            text = bubble.get("text") or bubble.get("vi") or ""
            if bubble["is_sfx"] or not text:
                continue
            x0, y0, x1, y1 = bubble_pixel_box(bubble["box"], width, height)
            layout = fit_text(
                text,
                x1 - x0,
                y1 - y0,
                lambda line, size: font(size).measure(line),
                lambda size: font(size).metrics("linespace"),
            )
            if layout is None:
                continue
            size, lines, spacing = layout
            r, g, b = bubble["bg_color"]
            background = "#%02x%02x%02x" % (r, g, b)
            if background.upper() == CHROMA_KEY:
                background = "#fe00ff"
            ink = "#111111" if 0.299 * r + 0.587 * g + 0.114 * b >= 145 else "#ffffff"
            canvas.create_rectangle(x0, y0, x1, y1, fill=background, width=0)
            first_y = (y0 + y1 - (len(lines) - 1) * spacing) / 2
            for index, line in enumerate(lines):
                canvas.create_text((x0 + x1) / 2, first_y + spacing * index, text=line, font=font(size), fill=ink)
        self.root.lift()

    def quit(self):
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8765")
    parser.add_argument("--language", choices=LANGUAGES, default="auto")
    parser.add_argument("--target-lang", choices=TARGET_LANGUAGES, default="en")
    parser.add_argument("--model", choices=MODEL_IDS, default="auto")
    args = parser.parse_args()
    try:
        url = urlparse(args.server)
        host = url.hostname or ""
        port = url.port
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback or url.scheme != "http":
        parser.error("--server must be an HTTP URL on a loopback host")
    authority = f"[{host}]" if ":" in host else host
    if port is not None:
        authority = f"{authority}:{port}"
    server = url._replace(netloc=authority).geturl()
    if sys.platform != "win32":
        parser.error("Screen overlay requires Windows")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    enable_dpi_awareness(user32)
    root = tk.Tk()
    overlay = ScreenOverlay(root, Win32Windows(user32), server, args.language, args.target_lang, args.model)
    try:
        root.mainloop()
    finally:
        overlay.hotkeys.close()


if __name__ == "__main__":
    main()
