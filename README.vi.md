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
- RT-DETR-v2 và Comic Text Detector xác định bóng thoại và thứ tự đọc. Lượt OCR thứ hai kiểm tra các cột chữ bị bỏ sót trong bóng thoại trắng rộng.
- Hayai OCR v2.7 Supernova đọc lời thoại và hiệu ứng âm thanh tiếng Nhật. `ocr_ar_48px` đọc chữ Trung giản thể và phồn thể.
- Everyweeb xóa chữ trực tiếp trong bóng thoại nền trắng và chỉ dùng LaMa để vá vùng ảnh có họa tiết hoặc tram.
- Tiện ích mặc định dùng tiếng Anh và tự chuyển sang tiếng Việt theo ngôn ngữ trình duyệt. Bạn có thể bật dịch theo từng trang web, tải trước 5 trang, dịch cả chương trong nền và tự tạo bảng thuật ngữ cho chương. Tiện ích hỗ trợ truyện cuộn dài tải ảnh dần, thư viện ảnh dùng JavaScript và trình đọc `<canvas>`. Nhấn `Alt+V` để đối chiếu bản gốc và bản dịch.
- Khi đóng tab, trình duyệt và máy chủ xóa cache của tab đó khỏi RAM. Cache trên đĩa được giữ qua các phiên, mặc định dùng tối đa 1 GB trong `cache/`. Đặt `LIVE_DISK_CACHE_ENABLED=0` để tắt. Chọn **Xóa cache** trong Dashboard hoặc tiện ích để xóa dữ liệu đã lưu.
- **CLI dịch thư mục gọn**: Dùng chung nhân Live để dịch nguyên chương truyện trên ổ cứng.

Trong lần đo trực tiếp với v1.4.0 trên RTX 5070 Ti (16 GB), mỗi trang chưa có trong cache mất khoảng 2,43 giây sau khi mô hình chạy ổn định. Đọc lại từ RAM mất khoảng 10 ms/trang. Khi đã nạp các mô hình, mức dùng VRAM vào khoảng 10,3–12,2 GB.

---

## Cài đặt nhanh 1-Click (Windows)

1. Yêu cầu: Windows 10/11 64-bit và GPU NVIDIA (driver cũ tự chuyển Vulkan) — **KHÔNG cần cài sẵn Python hay `uv`**, bộ cài tự tải bản portable sạch có kiểm SHA-256.
2. Tải **`Everyweeb-v1.4.0-Windows.zip`** tại mục [Releases (Bản phát hành mới nhất)](https://github.com/Izu117/Everyweeb/releases/latest), giải nén ra một thư mục bất kỳ (ví dụ `C:\Everyweeb`), rồi nhấp đúp **`Install.bat`** hoặc chạy PowerShell:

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

## Lộ trình

Bản v1.4.0 bổ sung mặt nạ cho từng bề mặt trên trang CG, hỗ trợ vẽ lại và dàn chữ trên nhiều lớp. Lượt OCR thứ hai tìm lại chữ bị bỏ sót. Cache có ba tầng gồm tab trình duyệt, RAM máy chủ và ổ đĩa cục bộ (đặt `LIVE_DISK_CACHE_ENABLED=0` để tắt cache trên đĩa). Tiện ích tạm dừng kiểm tra `<canvas>` định kỳ khi tắt tự động dịch. Có thể xem thời gian xử lý từng bước từ đầu đến cuối tại `/v1/profiler/traces`.

Các mục sau chưa có lịch phát hành.

- Manhwa Hàn Quốc (thử nghiệm). Thử OCR chữ Hangul và chia ảnh cuộn dài thành từng đoạn để xử lý.
- AMD Radeon (thử nghiệm). Tùy chọn `-Backend vulkan` đã có sẵn. LLM chạy qua Vulkan, còn các mô hình xử lý ảnh chạy trên CPU. Nhóm chưa thử trên GPU Radeon thực tế. Nếu bạn thử, vui lòng gửi tên GPU và nhật ký từ `/v1/profiler/traces`.
- Hướng dẫn chọn mô hình cho máy cấu hình thấp. Kiểm tra khả năng tương thích với mẫu hội thoại của TranslateGemma và viết hướng dẫn về các mô hình lượng tử hóa nhỏ hơn cùng cách dùng máy chủ trong mạng LAN. Everyweeb vẫn chạy 100% cục bộ, không dùng API dịch trên đám mây.
- Cài đặt trên Linux. Nhóm chưa có máy Linux để kiểm thử. Rất mong nhận được PR cho `install.sh` hoặc phần đóng gói.
