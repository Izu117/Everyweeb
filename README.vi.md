<p align="center">
  <img src="docs/logo.png" alt="Logo Everyweeb" width="96" height="96">
</p>

<h1 align="center">Everyweeb (Hướng dẫn Tiếng Việt)</h1>

<p align="center">
  <a href="https://github.com/Izu117/Everyweeb/actions/workflows/ci.yml"><img src="https://github.com/Izu117/Everyweeb/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/Izu117/Everyweeb/releases/latest"><img src="https://img.shields.io/github/v/release/Izu117/Everyweeb?color=38bdf8" alt="Release"></a>
</p>

**Công cụ dịch truyện tranh trực tiếp 100% cục bộ cho GPU NVIDIA GTX & RTX** — dịch manga Nhật và Trung ngay trên trình duyệt Chrome/Edge/Brave hoặc dịch nhanh cả thư mục truyện tại máy, không gửi ảnh lên máy chủ ngoài.

[English](README.md) · [Tiếng Việt](README.vi.md) · [Tải bản phát hành (Release)](https://github.com/Izu117/Everyweeb/releases/latest) · [Giấy phép bên thứ ba](THIRD_PARTY_LICENSES.md)

![Everyweeb dịch lời thoại trong truyện Pepper&Carrot](docs/everyweeb-demo.gif)

*Minh họa trích từ [Pepper&Carrot](https://www.peppercarrot.com/) của David Revoy ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Lời thoại do Everyweeb dịch.*

![Minh họa trước và sau khi dịch thật bằng Everyweeb](docs/demo-before-after.png)

![Minh họa đa ngôn ngữ Everyweeb](docs/demo-multilang.png)

---

## Tính năng chính

- **Cài 1-Click KHÔNG CẦN tự cài Python + Chạy ngầm khay hệ thống (`EveryweebTray.exe`)**:
  - `Install.bat` tự tải bản `uv` portable có kiểm **SHA-256** và tạo môi trường riêng bên trong thư mục app — người dùng không cần đụng tới Python.
  - Nhấp đúp **`EveryweebTray.exe`** (~27 KB, không cửa sổ CMD đen, tự dọn sạch tiến trình khi thoát) và dùng **Web Dashboard + Bàn thử kéo-thả Before/After** tích hợp sẵn tại `http://127.0.0.1:8765/`.
- **100% Cục bộ & Miễn phí mãi mãi**: Toàn bộ nhận diện bóng thoại, OCR, xóa chữ và dịch bằng LLM chạy hoàn toàn trên `127.0.0.1`, không tải ảnh lên máy chủ ngoài, không tốn tiền API.
- **8 Ngôn ngữ đích tích hợp sẵn**: Dịch manga Nhật (`JA`) và Trung (`ZH`) sang **Tiếng Anh (`en`)**, **Tiếng Việt (`vi`)**, **Tây Ban Nha (`es`)**, **Bồ Đào Nha (`pt-BR`)**, **Indonesia (`id`)**, **Pháp (`fr`)**, **Đức (`de`)** và **Nga (`ru`)**.
- **Dùng `llama-server` tích hợp HOẶC nối thẳng Ollama / LM Studio sẵn có**: Có sẵn Ollama (`http://127.0.0.1:11434/v1`) hoặc LM Studio (`http://127.0.0.1:1234/v1`)? Chọn ngay trong popup extension (khóa chặt loopback cục bộ, khỏi tải trùng thêm 5 GB GGUF).
- **Chế độ học — Hover X-Ray (Soi nguyên văn)**: Bật **Chế độ học** (hoặc giữ **`Shift`**) rồi rê chuột vào từng bóng thoại đã dịch để xem/bôi đen chữ gốc Nhật/Trung (tương thích trực tiếp với Yomitan) + nút **Chép** 1 bấm.
- **Tự chọn cấu hình cho cả GTX lẫn RTX**: Tự nhận diện VRAM (`4–24+ GB`), kiến trúc GPU (`GTX 1060/1650/1660` cho tới `RTX 20/30/40/50`), tự chọn wheel PyTorch (`cu124` giữ hỗ trợ Pascal `sm_61`, `cu128` cho RTX 50xx `sm_120`), tự tắt FlashAttention trên Pascal/Vulkan và tự động dự phòng sang **Vulkan** nếu driver CUDA cũ.
- **Dual-OCR + Redraw siêu nhanh** (*đo thật trên RTX 5070 Ti: OCR ~70 ms, xóa bóng trắng ~17 ms, trọn trang 2.0–3.1 giây*):
  - **RT-DETR-v2** + **CTD** gộp cột thoại trong bóng chính xác.
  - **Hayai OCR v2.7** cho thoại Nhật/SFX kết hợp **`ocr_ar_48px`** cho thoại Trung phồn/giản thể.
  - Xóa nhanh lòng bóng trắng (không gọi LaMa, giữ sắc nét viền đen) và chỉ vá LaMa cục bộ cho nền họa tiết/screentone.
- **Tiện ích trình duyệt đa ngôn ngữ tự động**: Mặc định tiếng Anh và **tự động chuyển sang tiếng Việt** nếu trình duyệt đặt tiếng Việt. Hỗ trợ bật riêng theo từng trang web, tải trước 5 trang kế tiếp, **Dịch trước cả bộ (Nền)** (hỗ trợ ảnh lazy-load & trình đọc JS gallery), **Auto Chapter Glossary**, tự động xóa RAM cache khi đóng tab, hỗ trợ trình đọc **`<canvas>`** và phím tắt **`Alt+V`** đối chiếu bản gốc/bản dịch.
- **CLI dịch thư mục gọn**: Dùng chung nhân Live để dịch nguyên chương truyện trên ổ cứng.

---

## Cài đặt nhanh 1-Click (Windows)

1. Yêu cầu: Windows 10/11 64-bit và GPU NVIDIA (driver cũ tự chuyển Vulkan) — **KHÔNG cần cài sẵn Python hay `uv`**, bộ cài tự tải bản portable sạch có kiểm SHA-256.
2. Tải **`Everyweeb-v1.3.0-Windows.zip`** tại mục [Releases (Bản phát hành mới nhất)](https://github.com/Izu117/Everyweeb/releases/latest), giải nén ra một thư mục bất kỳ (ví dụ `C:\Everyweeb`), rồi nhấp đúp **`Install.bat`** hoặc chạy PowerShell:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

Script sẽ tự kiểm tra GPU, cài đúng PyTorch, tải `llama.cpp` (`cuda-12.4`, `cuda-13.5` hoặc `vulkan`), tải bộ font Google Fonts (OFL) và tải model Vision + LLM phù hợp VRAM có kiểm tra **SHA-256**.

### Dùng trên trình duyệt (Không cửa sổ CMD đen)
1. Nhấp đúp **`EveryweebTray.exe`** *(hoặc `Start-Live-Server.bat`)* → app chạy gọn dưới khay hệ thống và mở **Web Dashboard** tại `http://127.0.0.1:8765/` (có thể kéo-thả 1 ảnh truyện thử dịch & kéo thanh trượt so sánh ngay).
2. Mở `chrome://extensions` (hoặc `edge://extensions`, `brave://extensions`) → bật **Developer mode** → chọn **Load unpacked** → trỏ tới thư mục `extension/`.
3. Mở trang truyện, bấm biểu tượng **Everyweeb**, bật **Tự động dịch trang này** (hoặc bấm **Dịch trang đang xem**). Bấm **`Alt+V`** để ẩn/hiện bản dịch, hoặc giữ **`Shift`** để soi nguyên văn Nhật/Trung.

### Dịch cả thư mục truyện (CLI)
```powershell
# Dịch sang Tiếng Việt
.\Translate-Folder.ps1 "C:\DuongDan\Chuong01" -TargetLang vi

# Dịch sang Tiếng Anh kèm bảng thuật ngữ riêng
.\Translate-Folder.ps1 "C:\DuongDan\Chuong01" -TargetLang en -Glossary .\rules\glossary.example.json -Resume
```

### Tùy chỉnh Glossary & Font cá nhân
- Sao chép `rules/glossary.example.json` thành `rules/glossary.json` để khóa tên nhân vật/thuật ngữ.
- Mặc định dùng font mở SIL OFL (`PatrickHand-Regular.ttf`, `BeVietnamPro-Medium.ttf`, `Bangers.ttf` — đủ dấu tiếng Việt). Nếu muốn dùng font truyện riêng trên máy, chỉ cần đặt file tại `fonts/custom-dialogue.ttf`.
