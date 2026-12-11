# ChessVision — Hệ thống nhận diện & phân tích bàn cờ vua thật

**ChessVision** là đồ án thị giác máy tính kết hợp trí tuệ nhân tạo cho phép theo dõi ván cờ vua chơi trên bàn cờ thật qua camera hoặc video:
1. **Nắn phẳng bàn cờ (Homography Warp)** từ 4 góc cố định và cắt thành 64 ô `64×64`.
2. **Phân loại 64 ô bằng CNN (`SquareNet`)** thành 3 lớp: `Trống (0)`, `Quân Trắng (1)`, `Quân Đen (2)`.
3. **Giải mã nước đi hợp lệ (`MoveDecoder` + `BoardTracker`)**: lọc khung bị tay che (`hand`), chờ bàn cờ ổn định (`settle_frames`), sau đó thử mọi nước đi hợp lệ theo luật cờ vua (`python-chess`) để suy ra nước vừa đi.
4. **Phân tích ván đấu bằng Stockfish**: thanh đánh giá (eval bar), gợi ý MultiPV, phân loại nước yếu (`inaccuracy` / `mistake` / `blunder`), lưu biên bản PGN.
5. **Ứng dụng Desktop (Tkinter + bộ quân Merida)** tích hợp **Chatbot phân tích** (mặc định dùng câu mẫu chính xác theo số liệu engine; tùy chọn Ollama cục bộ có chốt chống bịa).

---

## Mục lục
1. [Cấu trúc thư mục](#1-cấu-trúc-thư-mục)
2. [Yêu cầu hệ thống & Cài đặt môi trường](#2-yêu-cầu-hệ-thống--cài-đặt-môi-trường)
3. [Chuẩn bị Dataset bên ngoài dự án (Bắt buộc trước khi train)](#3-chuẩn-bị-dataset-bên-ngoài-dự-án-bắt-buộc-trước-khi-train)
4. [Huấn luyện 6 mô hình & Bảng kết quả Benchmark](#4-huấn-luyện-6-mô-hình--bảng-kết-quả-benchmark)
5. [Chạy ứng dụng trực tiếp (`chessvision.app`)](#5-chạy-ứng-dụng-trực-tiếp-chessvisionapp)
6. [Đánh giá & Kiểm thử trên Video (`eval_video.py`, `diag_start.py`)](#6-đánh-giá--kiểm-thử-trên-video-eval_videopy-diag_startpy)
7. [Fine-tuning cho bộ cờ thật của bạn (Xử lý Domain Shift)](#7-fine-tuning-cho-bộ-cờ-thật-của-bạn-xử-lý-domain-shift)
8. [Chạy bộ kiểm thử tự động (`pytest`)](#8-chạy-bộ-kiểm-thử-tự-động-pytest)
9. [Giới hạn thực tế & Xử lý lỗi thường gặp](#9-giới-hạn-thực-tế--xử-lý-lỗi-thường-gặp)

---

## 1. Cấu trúc thư mục

```text
0003-chessvision/
├── chessvision/            # Mã nguồn chính của hệ thống
│   ├── board_warp.py       # Hiệu chuẩn 4 góc (calibration.json) và nắn phẳng bàn cờ
│   ├── squares.py          # Cắt bàn cờ đã nắn thành 64 ô 64x64 (hỗ trợ margin & extra_top)
│   ├── model.py            # Kiến trúc SquareNet (small_cnn, mobilenet_v3_small, resnet18)
│   ├── train.py            # Pipeline huấn luyện từ YAML, AMP fp16, lưu checkpoint & metrics.json
│   ├── decoder.py          # Bộ giải mã nước đi hợp lệ (single-ply & multi-ply)
│   ├── tracker.py          # Phát hiện tay che (hand), đợi ổn định (settle_frames)
│   ├── live.py             # LivePipeline ghép toàn bộ luồng suy luận thời gian thực
│   ├── analysis.py         # Tích hợp Stockfish (eval, MultiPV, phân tích PGN)
│   ├── move_facts.py       # Trích xuất sự kiện chiến thuật từ kết quả Stockfish
│   ├── chatbot.py          # Chatbot trả lời dựa trên dữ liệu Stockfish (chống bịa)
│   ├── llm_ollama.py       # Kết nối tùy chọn tới Ollama cục bộ
│   ├── board_view.py       # Vẽ bàn cờ Tkinter với bộ quân Merida
│   ├── app_state.py        # Quản lý trạng thái ứng dụng & lịch sử nước đi
│   └── app.py              # Điểm vào giao diện Desktop Tkinter
├── tools/                  # Công cụ dòng lệnh (CLI)
│   ├── adapters.py         # Bộ đọc dữ liệu chuẩn hóa cho ChessReD2K và dữ liệu tự chụp (own)
│   ├── make_squares.py     # Cắt ảnh bàn cờ thành tập memmap (.npy) 64x64 để train nhanh
│   ├── preview_warp.py     # Xuất ảnh kiểm tra nắn phẳng & lưới 64 ô
│   ├── capture_game.py     # Chụp dữ liệu bàn cờ thật từ webcam kèm FEN để fine-tune
│   └── eval_video.py       # Chạy đánh giá pipeline trên video không cần GUI
├── configs/                # Cấu hình YAML cho 6 thí nghiệm + fine-tune + Stockfish
│   ├── default.yaml        # Baseline: small_cnn + ReLU (extra_top=0.0)
│   ├── extra_top_04.yaml   # Thử nghiệm cắt rộng đỉnh ô: small_cnn + ReLU (extra_top=0.4)
│   ├── member_a.yaml       # MobileNetV3-Small (pretrained) + GELU + Focal Loss [TỐT NHẤT]
│   ├── member_b.yaml       # MobileNetV3-Small (pretrained) + SiLU (freeze all_but_head)
│   ├── member_c.yaml       # small_cnn + LeakyReLU + Weighted CE
│   ├── member_d.yaml       # ResNet-18 (pretrained) + Mish + Focal Loss
│   ├── finetune_own.yaml   # Cấu hình fine-tune trên bộ cờ tự chụp
│   └── analysis.yaml       # Tham số Stockfish & ngưỡng phát hiện nước yếu
├── scripts/
│   └── run_train.sh        # Script chạy huấn luyện có kiểm tra CUDA & biến môi trường
├── experiments/
│   └── run_experiment.py   # Chạy nhiều config YAML liên tiếp hoặc chỉ đánh giá (--eval-only)
├── runs/                   # Thư mục lưu model.pt và metrics.json sau khi train
├── assets/pieces/          # 12 ảnh PNG quân cờ chuẩn Merida
├── docs/README.md          # Hướng dẫn chi tiết quy trình thử nghiệm trên video YouTube
├── tests/                  # Bộ kiểm thử tự động (chạy trên CPU, không cần dataset thật)
├── diag_start.py           # Script kiểm tra nhanh độ chính xác 64 ô ở khung hình đầu video
└── requirement.txt         # Danh sách thư viện Python
```

> **Lưu ý:** Dữ liệu huấn luyện (ChessReD2K, các file `.npy` memmap, video thử nghiệm) có dung lượng lớn nên được **lưu hoàn toàn bên ngoài thư mục git** và trỏ vào qua biến môi trường.

---

## 2. Yêu cầu hệ thống & Cài đặt môi trường

### Phần mềm cần có
- **Python**: `3.10+` (khuyến nghị `3.11`–`3.14` kèm `tkinter`).
- **GPU NVIDIA + CUDA**: khuyến nghị khi huấn luyện (chạy app / inference dùng CPU vẫn mượt).
- **Stockfish** *(tùy chọn, cần cho tính năng phân tích & gợi ý nước đi)*:
  - Ubuntu/Debian: `sudo apt install stockfish`
  - Arch Linux: `sudo pacman -S stockfish`
  - macOS: `brew install stockfish`
  - Windows: tải từ [stockfishchess.org](https://stockfishchess.org/download/) rồi truyền đường dẫn qua `--stockfish`.
- **FFmpeg & yt-dlp** *(chỉ cần nếu muốn tải/cắt video YouTube để test)*.

### Tạo môi trường ảo và cài thư viện

```bash
git clone <url-repo-cua-nhom>
cd 0003-chessvision

python3 -m venv .venv
source .venv/bin/activate        # Trên Windows PowerShell: .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirement.txt
```

> **Lưu ý về PyTorch CUDA:** Lệnh `pip install -r requirement.txt` cài bản `torch`/`torchvision` mặc định từ PyPI. Nếu máy bạn cần bản CUDA cụ thể (ví dụ `cu124` trên Windows/Linux), hãy cài theo hướng dẫn tại [pytorch.org](https://pytorch.org/get-started/locally/) rồi kiểm tra lại:
> ```bash
> python -c "import torch, torchvision, cv2, chess; print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available())"
> ```

---

## 3. Chuẩn bị Dataset bên ngoài dự án (Bắt buộc trước khi train)

Nếu bạn **chỉ muốn chạy ứng dụng** và đã có sẵn file checkpoint `runs/member_a/model.pt`, bạn có thể bỏ qua Mục 3 và Mục 4, đi thẳng tới [Mục 5](#5-chạy-ứng-dụng-trực-tiếp-chessvisionapp).

Nếu bạn muốn **tự tái lập quá trình huấn luyện 6 mô hình** hoặc **fine-tune**, hãy làm theo các bước sau:

### Bước 3.1: Tải tập dữ liệu ChessReD2K
1. Tải bộ dữ liệu **ChessReD2K** (từ nguồn chính thức ChessReD — bao gồm `annotations.json` có tọa độ 4 góc bàn cờ và thư mục `images/`).
2. Đặt ở bất kỳ thư mục nào **ngoài repo**, ví dụ:
   ```text
   /path/to/Datasets/
   ├── chessred2k/                <-- CHESSRED_DIR
   │   ├── annotations.json
   │   └── images/
   │       └── ...
   └── chess_squares/             <-- CHESS_SQUARES_DIR (sẽ được sinh ở Bước 3.3)
       ├── et0/                   # Dữ liệu cắt ô với extra_top = 0.0
       ├── et04/                  # Dữ liệu cắt ô với extra_top = 0.4
       └── own/                   # (Tùy chọn) Dữ liệu tự chụp bộ cờ riêng
   ```

### Bước 3.2: Khai báo 2 biến môi trường
Chạy trên terminal hiện tại (hoặc thêm vào `~/.bashrc` / `~/.zshrc` để không phải gõ lại):

```bash
export CHESSRED_DIR="/path/to/Datasets/chessred2k"
export CHESS_SQUARES_DIR="/path/to/Datasets/chess_squares"
```

*(Trên Windows PowerShell: `$env:CHESSRED_DIR="D:\Datasets\chessred2k"` và `$env:CHESS_SQUARES_DIR="D:\Datasets\chess_squares"`.)*

### Bước 3.3: Sinh tập ô cờ memmap `.npy` (`et0` và `et04`)
Thay vì đọc hàng nghìn ảnh JPEG lặp đi lặp lại mỗi epoch, dự án cắt sẵn toàn bộ bàn cờ thành mảng nhị phân `uint8` NHWC (`64×64×3`) để tốc độ train tăng gấp nhiều lần (~12 giây/epoch trên GTX 1660 Super).

Cần sinh **2 bộ dữ liệu** tương ứng với 2 mức cắt đỉnh ô (`extra_top=0.0` và `extra_top=0.4`):

```bash
# 1. Bộ mặc định (extra_top = 0.0) -> dùng cho default, member_a, member_b, member_c, member_d
python -m tools.make_squares \
  --source chessred \
  --root "$CHESSRED_DIR" \
  --output-dir "$CHESS_SQUARES_DIR/et0" \
  --margin 0.2 \
  --extra-top 0.0

# 2. Bộ nới đỉnh ô (extra_top = 0.4) -> dùng cho thí nghiệm extra_top_04
python -m tools.make_squares \
  --source chessred \
  --root "$CHESSRED_DIR" \
  --output-dir "$CHESS_SQUARES_DIR/et04" \
  --margin 0.2 \
  --extra-top 0.4
```

Sau khi chạy xong, trong mỗi thư mục `et0/` và `et04/` sẽ có các file `train_images.npy`, `train_labels.npy`, `val_images.npy`, `val_labels.npy`, `test_images.npy`, `test_labels.npy` và `meta.json`.

*(Tùy chọn)* Kiểm tra trực quan xem bước cắt ô có chuẩn không:
```bash
python -m tools.preview_warp --root "$CHESSRED_DIR" --output-dir previews
```

---

## 4. Huấn luyện 6 mô hình & Bảng kết quả Benchmark

Dự án thiết kế **6 cấu hình YAML** trong `configs/` để so sánh kiến trúc mạng, hàm kích hoạt, chiến lược đóng băng (freeze), hàm mất mát (loss) và cách cắt ô (`extra_top`).

### Bảng kết quả thực nghiệm trên ChessReD2K

| Thư mục (`runs/`) | Config | Backbone | Pretrained | Activation | Freeze | Loss | `extra_top` | Tổng tham số | Tham số train | Độ chính xác từng ô (Val) | Move Accuracy (Val) | Tốc độ (ms/ô) |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- | :---: | ---: | ---: | :---: | :---: | ---: |
| `default` | `default.yaml` | `small_cnn` | Không | `relu` | `none` | `ce` | `0.0` | 23,891 | 23,891 | 98.69% | 100.0% | 0.1324 |
| `extra_top_04` | `extra_top_04.yaml` | `small_cnn` | Không | `relu` | `none` | `ce` | `0.4` | 23,891 | 23,891 | 98.69% | 100.0% | 0.1365 |
| **`member_a`** ⭐ | `member_a.yaml` | **`mobilenet_v3_small`** | **Có** | **`gelu`** | `first_n_blocks` | **`focal`** | `0.0` | **928,739** | 927,531 | **99.75%** | **100.0%** | **0.0691** |
| `member_b` | `member_b.yaml` | `mobilenet_v3_small` | Có | `silu` | `all_but_head` | `ce` | `0.0` | 928,739 | 1,731 | 89.80% | 90.1% | 0.0620 |
| `member_c` | `member_c.yaml` | `small_cnn` | Không | `leaky_relu` | `none` | `weighted_ce` | `0.0` | 23,891 | 23,891 | 99.02% | 100.0% | 0.0476 |
| `member_d` | `member_d.yaml` | `resnet18` | Có | `mish` | `first_n_blocks` | `focal` | `0.0` | 11,178,051 | 11,168,515 | 99.93% | 100.0% | 0.2943 |

> **Tại sao chọn `member_a` để chạy ứng dụng chính?**
> `member_a` đạt **99.75%** độ chính xác từng ô và **100%** độ chính xác theo nước đi (161/161 cặp chuyển trạng thái hợp lệ), gần sát `member_d` (ResNet-18, 99.93%) nhưng **nhẹ hơn 12 lần** về số tham số và **nhanh hơn >4 lần** (`0.069 ms/ô` so với `0.294 ms/ô`). `member_b` chỉ đạt 89.80% vì đóng băng toàn bộ backbone (`all_but_head`, chỉ train 1,731 tham số lớp cuối).

### Lệnh huấn luyện lại cả 6 mô hình

Đảm bảo đã kích hoạt `.venv` và đã `export CHESS_SQUARES_DIR` ở Mục 3.2.

**Cách 1 — Chạy từng mô hình bằng script chuẩn (khuyến nghị trên Linux có GPU):**
```bash
bash scripts/run_train.sh configs/default.yaml
bash scripts/run_train.sh configs/extra_top_04.yaml
bash scripts/run_train.sh configs/member_a.yaml
bash scripts/run_train.sh configs/member_b.yaml
bash scripts/run_train.sh configs/member_c.yaml
bash scripts/run_train.sh configs/member_d.yaml
```

**Cách 2 — Chạy trực tiếp bằng Python (chạy được trên mọi hệ điều hành, cả Windows/macOS):**
```bash
python -m chessvision.train --config configs/member_a.yaml
```

**Cách 3 — Chạy hàng loạt nhiều config và tự tổng hợp kết quả:**
```bash
python -m experiments.run_experiment --config \
  configs/default.yaml \
  configs/extra_top_04.yaml \
  configs/member_a.yaml \
  configs/member_b.yaml \
  configs/member_c.yaml \
  configs/member_d.yaml
```

*(Nếu đã có sẵn `runs/<name>/model.pt` và chỉ muốn chạy lại bước đánh giá cập nhật `metrics.json`, thêm cờ `--eval-only`.)*

Kết quả mỗi lần chạy được lưu tại `runs/<tên_config>/` gồm:
- `model.pt`: checkpoint tốt nhất theo `val_loss` (kèm cấu hình `model_config` và tham số cắt ô).
- `metrics.json`: đầy đủ độ chính xác từng lớp, confusion matrix, per-square error, tốc độ `ms_per_square`, `sequence_move_accuracy`.

---

## 5. Chạy ứng dụng trực tiếp (`chessvision.app`)

### Chạy với Webcam thật
```bash
# Trên Linux Wayland (Hyprland/GNOME/KDE), thêm QT_QPA_PLATFORM=xcb để cửa sổ OpenCV ổn định
QT_QPA_PLATFORM=xcb python -m chessvision.app \
  --checkpoint runs/member_a/model.pt \
  --camera 0 \
  --calibration calibration.json \
  --margin-threshold 2.0
```

### Chạy với file Video có sẵn
```bash
QT_QPA_PLATFORM=xcb python -m chessvision.app \
  --checkpoint runs/member_a/model.pt \
  --camera /path/to/video.mp4 \
  --calibration calib_video.json \
  --margin-threshold 2.0
```

### Các tham số CLI hỗ trợ
| Tham số | Mặc định | Ý nghĩa |
| :--- | :--- | :--- |
| `--checkpoint` *(bắt buộc)* | — | Đường dẫn tới `model.pt` (khuyến nghị `runs/member_a/model.pt`). |
| `--camera` | `0` | Chỉ số webcam (`0`, `1`...) hoặc đường dẫn tới file `.mp4`. |
| `--calibration` | `calibration.json` | File tọa độ 4 góc bàn cờ. |
| `--stockfish` | tự dò PATH | Đường dẫn tới file thực thi `stockfish`. |
| `--fen` | thế xuất phát | Chuỗi FEN nếu bắt đầu theo dõi từ giữa ván. |
| `--margin-threshold` | `1.0` | Ngưỡng tự tin log-prob của `MoveDecoder` (khuyến nghị `2.0` khi chạy video/camera thật để giảm báo nước giả). |
| `--games-dir` | `games` | Thư mục lưu file `.pgn` khi bấm **Lưu PGN**. |
| `--pieces-dir` | `assets/pieces` | Thư mục chứa 12 ảnh PNG quân cờ. |

### Hướng dẫn hiệu chuẩn 4 góc (Rất quan trọng)
Bấm nút **Chọn 4 góc** trên giao diện (hoặc khi chạy `eval_video.py` lần đầu chưa có file calibration). Click đúng **4 góc mép ngoài của vùng 64 ô** (không click vào đỉnh quân Xe hay viền gỗ có chữ số) theo đúng thứ tự:

1. `top_left` → góc ngoài ô **a8** (góc trên-trái phía quân Đen)
2. `top_right` → góc ngoài ô **h8** (góc trên-phải phía quân Đen)
3. `bottom_right` → góc ngoài ô **h1** (góc dưới-phải phía quân Trắng)
4. `bottom_left` → góc ngoài ô **a1** (góc dưới-trái phía quân Trắng)

> **Kiểm tra:** Sau khi nắn thẳng, quân Trắng phải nằm ở 2 hàng dưới, quân Đen ở 2 hàng trên; Hậu trắng trên ô trắng, Hậu đen trên ô đen. Nếu bàn quay ngang trong video, luôn chọn đúng theo ký hiệu `a8 → h8 → h1 → a1` của bàn cờ. Bấm `ESC` để hủy chọn lại.

### Các nút chức năng trên giao diện
- **Chọn 4 góc**: hiệu chuẩn lại 4 góc trực tiếp bằng chuột trên khung hình hiện tại.
- **Hoàn tác**: lùi lại 1 nước nếu hệ thống lỡ nhận nhầm.
- **Lật bàn**: xoay góc nhìn bàn cờ 2D trên giao diện.
- **Ván mới / Lưu PGN**: reset về thế xuất phát hoặc lưu biên bản PGN vào `games/`.
- **Phân tích / Tổng kết ván**: gọi Stockfish đánh giá thế cờ hiện tại hoặc chấm điểm cả ván đấu.
- **Chatbot phân tích**: nhập câu hỏi bằng tiếng Việt (hoặc nhập nước đi dạng `e2e4`, `Nf3`) để hỏi đánh giá. Mặc định chạy chế độ câu mẫu (không cần LLM); nếu muốn bật Ollama cục bộ, đặt biến môi trường `CHESSVISION_USE_OLLAMA=1`.

---

## 6. Đánh giá & Kiểm thử trên Video (`eval_video.py`, `diag_start.py`)

### Kiểm tra nhanh độ chính xác 64 ô ở khung đầu (10 giây)
Trước khi chạy cả video dài, hãy kiểm tra xem góc hiệu chuẩn và mô hình có khớp bàn cờ đó không:

```bash
mkdir -p diag
python diag_start.py /path/to/video.mp4 calib_video.json 0
```
- Lệnh in ra `đúng X/64` và xuất ảnh bàn đã nắn thẳng ra `diag/warp_van2.jpg`.
- **`≥ 60/64`**: góc chuẩn và model hợp bộ cờ này → chạy app mượt.
- **`50–59/64`**: mở `diag/warp_van2.jpg` kiểm tra xem 4 góc có lệch không rồi chọn lại.
- **`< 50/64`** dù lưới 8×8 đã khít: bị **Domain Shift** → cần fine-tune theo [Mục 7](#7-fine-tuning-cho-bộ-cờ-thật-của-bạn-xử-lý-domain-shift).

### Đánh giá hàng loạt không cần giao diện
```bash
python -m tools.eval_video \
  --video /path/to/video.mp4 \
  --checkpoint runs/member_a/model.pt \
  --calibration calib_video.json \
  --stride 3 \
  --margin-threshold 2.0 \
  --out eval_report.json
```
Nếu có file PGN chuẩn của ván đấu, thêm `--pgn /path/to/ref.pgn` để đo `first_divergence_ply` và `resync_accuracy`.

> Xem thêm hướng dẫn từng bước tải video YouTube, cắt clip bằng `ffmpeg` và chạy thử tại [docs/README.md](docs/README.md).

---

## 7. Fine-tuning cho bộ cờ thật của bạn (Xử lý Domain Shift)

### Vì sao cần fine-tune?
Các checkpoint trong `runs/` được huấn luyện trên **ChessReD2K** (1 loại bàn nhựa + góc quay đặc trưng). Khi đưa sang bộ cờ gỗ, bàn vinyl cuộn, ánh sáng vàng hoặc góc quay nghiêng thấp khác hoàn toàn (ví dụ video YouTube), mô hình chưa từng thấy phân phối ảnh đó nên chỉ đạt khoảng `35–49/64` ô (**Domain Shift**).

Giải pháp rất gọn: **chỉ cần chụp 20–30 tấm ảnh từ chính bộ cờ và đúng góc camera bạn sẽ demo**, rồi fine-tune tiếp từ `runs/member_a/model.pt` trong 1–2 phút.

### Quy trình 3 bước

**Bước 1 — Chụp 20–30 thế cờ khác nhau trên bộ cờ thật:**
```bash
QT_QPA_PLATFORM=xcb python -m tools.capture_game \
  --calibration calibration.json \
  --output-dir /path/to/Datasets/own_board \
  --camera 0
```
*(Xếp đa dạng khai cuộc, trung cuộc, tàn cuộc để có đủ quân Trắng, quân Đen và ô trống ở mọi vùng bàn cờ. Mỗi lần chụp 30 tấm sẽ cho `30 × 64 = 1.920` mẫu ô cờ.)*

**Bước 2 — Cắt bộ ảnh tự chụp thành memmap `${CHESS_SQUARES_DIR}/own`:**
```bash
python -m tools.make_squares \
  --source own \
  --root /path/to/Datasets/own_board \
  --output-dir "$CHESS_SQUARES_DIR/own" \
  --margin 0.2 \
  --extra-top 0.0
```

**Bước 3 — Chạy fine-tune từ `member_a`:**
Mở `configs/finetune_own.yaml`, đảm bảo `model.backbone: mobilenet_v3_small` và `model.activation: gelu` khớp với checkpoint gốc (hoặc giữ `small_cnn` nếu fine-tune từ `default`), sau đó chạy:

```bash
export BASE_CKPT="runs/member_a/model.pt"
python -m chessvision.train --config configs/finetune_own.yaml
```

Checkpoint sau khi tinh chỉnh sẽ nằm ở `runs/finetune_own/model.pt`. Dùng nó thay cho `runs/member_a/model.pt` khi chạy `chessvision.app`.



###Tôi đang chuẩn bị bộ lệnh tinh chỉnh cho bàn cờ thật và vừa đọc xong mã. Tôi gửi kèm một config và một prompt để đo kết quả.

Quy trình tinh chỉnh trên bàn cờ thật gồm bốn bước. Tôi đọc mã trong repomix mới, chưa chạy thử trên máy bạn.

**Hai lỗi cần biết trước khi làm**
1. **Config tinh chỉnh có sẵn (`configs/finetune_own.yaml`) dùng `small_cnn`.** Model bạn chọn là `member_a` (MobileNetV3, gelu). Nạp `model.pt` của `member_a` vào `small_cnn` sẽ lỗi. Tôi đã viết `finetune_member_a.yaml` có kiến trúc giống hệt `member_a`. Bạn chép nó vào `configs/`.
2. **`capture_game.py` ghi đè `annotations.json` mỗi lần chạy.** Chụp ván thứ hai vào cùng thư mục sẽ mất danh sách ván đầu. Hãy chụp mỗi ván vào một thư mục riêng, rồi gộp bằng lệnh ở bước 3.

**Bước 1: Hiệu chuẩn camera**
Dùng môi trường của dự án (`source .venv/bin/activate`, không dùng venv `AI` vì thiếu torchvision), camera cố định nhìn từ trên xuống, đèn đều:
```bash
QT_QPA_PLATFORM=xcb python -m chessvision.live --checkpoint runs/member_a/model.pt --source 0
```
Bấm `c`, click 4 góc của vùng 64 ô theo thứ tự trên-trái, trên-phải, dưới-phải, dưới-trái, với quân trắng ở cạnh dưới. Phím `q` để thoát. Kết quả là `calibration.json`.

**Bước 2: Chụp 4 ván, mỗi ván một thư mục**
```bash
mkdir -p /KINGSTON/Datasets/own_raw
QT_QPA_PLATFORM=xcb python -m tools.capture_game --calibration calibration.json \
  --output-dir /KINGSTON/Datasets/own_raw/g1 --game-id 1 --split train
# tương tự g2 (train), g3 (--split val), g4 (--split test), đổi --game-id 2, 3, 4
```
Thứ tự thao tác cho mỗi nước đi rất quan trọng, vì nhãn FEN lấy từ bàn cờ trong chương trình:
1. Bấm Space ngay ở thế xuất phát (chưa đi nước nào).
2. Đi một nước thật, rồi bấm `n` và gõ nước đó (ví dụ `e2e4` hoặc `Nf3`).
3. Chờ dòng trạng thái báo `Stable: True` (tay đã rút khỏi bàn), rồi bấm Space.
4. Lặp lại cho mỗi nước. Bấm `q` khi hết ván.

Mỗi ván khoảng 30 nước (khoảng 2.000 ô), và nên có cả bắt quân và nhập thành. Nếu bấm Space trước khi gõ nước, nhãn sẽ sai một nước, và điều đó làm hỏng dữ liệu.

**Bước 3: Gộp 4 ván và tạo dữ liệu ô**
```bash
mkdir -p /KINGSTON/Datasets/own_games/images
python - /KINGSTON/Datasets/own_raw/g1 /KINGSTON/Datasets/own_raw/g2 /KINGSTON/Datasets/own_raw/g3 /KINGSTON/Datasets/own_raw/g4 <<'EOF'
import json, shutil, sys
from pathlib import Path
out = Path("/KINGSTON/Datasets/own_games"); allv = []; n = 0
for d in map(Path, sys.argv[1:]):
    for s in json.loads((d / "annotations.json").read_text()):
        n += 1; s["image_id"] = n
        shutil.copy2(d / s["path"], out / s["path"]); allv.append(s)
(out / "annotations.json").write_text(json.dumps(allv, indent=2))
print("tổng", len(allv), "ảnh")
EOF
python -m tools.make_squares --source own --root /KINGSTON/Datasets/own_games \
  --out_dir $CHESS_SQUARES_DIR/own --extra-top 0.0 --margin 0.2
```

**Bước 4: Tinh chỉnh**
Đóng agent và Antigravity trước, rồi:
```bash
export BASE_CKPT=runs/member_a/model.pt
bash scripts/run_train.sh configs/finetune_member_a.yaml
```
Kết quả là `runs/finetune_member_a/model.pt`. Sau đó mở ứng dụng với checkpoint mới:
```bash
QT_QPA_PLATFORM=xcb python -m chessvision.app --checkpoint runs/finetune_member_a/model.pt --camera 0
```

**Đo trước và sau (quan trọng cho báo cáo)**
Số `val` trong `metrics.json` của lần tinh chỉnh trộn cả ô công khai lẫn ô của bạn, nên chưa đủ để thấy mô hình có tốt hơn trên bàn của bạn hay không. Tôi đã viết prompt giai đoạn 9: công cụ `experiments/eval_checkpoint.py` đo bất kỳ checkpoint nào trên đúng thư mục ô `own`. Sau khi agent xong:
```bash
python -m experiments.eval_checkpoint --checkpoint runs/member_a/model.pt --squares_dir $CHESS_SQUARES_DIR/own --split test
python -m experiments.eval_checkpoint --checkpoint runs/finetune_member_a/model.pt --squares_dir $CHESS_SQUARES_DIR/own --split test
```
Hai con số đó, trước và sau, là kết quả chính của báo cáo.

**Lưu ý trung thực**
- Với ít ván (4 ván, khoảng 8.000 ô), ô của bạn chỉ chiếm khoảng 8% dữ liệu tinh chỉnh. Nếu kết quả trên bàn của bạn vẫn kém, hãy nói tôi biết, cách tiếp theo là cho ô của bạn lặp nhiều lần, cần sửa `train.py`.
- Chỉ có một ván test (g4), nên con số sẽ có dao động lớn. Hãy ghi rõ số ô test trong báo cáo.

Gửi tôi kết quả hoặc đoạn lỗi sau mỗi bước.
---

## 8. Chạy bộ kiểm thử tự động (`pytest`)

Toàn bộ unit test và integration test chạy hoàn toàn trên **CPU**, không cần GPU, không cần tải ChessReD2K và không cần kết nối mạng:

```bash
source .venv/bin/activate
pytest -q
```

Trạng thái chuẩn của repo: toàn bộ kiểm thử đều xanh (`309 passed, 1 skipped` — 1 test bỏ qua khi không chạy CUDA).

---

## 9. Giới hạn thực tế & Xử lý lỗi thường gặp

### Giới hạn của hệ thống
- **Camera phải cố định**: không rung, không zoom, không đổi góc giữa ván đấu. Nếu bàn bị xô lệch, bấm **Chọn 4 góc** để hiệu chuẩn lại.
- **Tốc độ ván đấu phù hợp**: chạy tốt cho **cờ chậm, cờ nhanh (Rapid 10+0)** và **Blitz đánh điềm đạm (5+0)**. **Không phù hợp cho cờ Bullet (1+0) ngoài đời** vì `tracker.py` cần khoảng ~1 giây đứng yên (`settle_frames=30`) sau khi rút tay để chốt nước đi, còn đánh bullet tay liên tục che bàn và dễ làm xô quân.

### Xử lý lỗi thường gặp
| Lỗi gặp phải | Nguyên nhân & Cách sửa |
| :--- | :--- |
| `ModuleNotFoundError: No module named 'torchvision'` | Bạn đang kích hoạt nhầm virtualenv khác. Chạy `source .venv/bin/activate` đúng trong thư mục `0003-chessvision`. |
| `qt.qpa.plugin: Could not find the Qt platform plugin "wayland"` | OpenCV Qt trên Linux Wayland thiếu plugin. Thêm tiền tố `QT_QPA_PLATFORM=xcb` trước lệnh `python`. |
| `CHESS_SQUARES_DIR: Hãy export CHESS_SQUARES_DIR trước` | Chưa khai báo đường dẫn thư mục memmap. Chạy `export CHESS_SQUARES_DIR="/path/to/chess_squares"`. |
| Chạy video bị kẹt `moves=0` và `hand` chiếm >80% khung | Khung hình đầu tiên bị che tay hoặc camera thay đổi góc/zoom so với lúc hiệu chuẩn. Cắt clip bắt đầu từ lúc bàn cờ đứng yên sạch sẽ rồi chọn lại 4 góc. |
| `diag_start.py` chỉ đúng 35–49/64 dù lưới 8×8 đã thẳng | Domain shift do bộ cờ/ánh sáng khác ChessReD2K. Thực hiện fine-tune theo [Mục 7](#7-fine-tuning-cho-bộ-cờ-thật-của-bạn-xử-lý-domain-shift). |
| App không hiện đánh giá Stockfish | Chưa cài `stockfish` hoặc chưa nằm trong `PATH`. Cài Stockfish và truyền `--stockfish /path/to/stockfish`. |
