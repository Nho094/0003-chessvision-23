# ChessVision — Hệ thống nhận diện & phân tích bàn cờ vua thật

**ChessVision** là ứng dụng Desktop theo dõi ván cờ vua chơi trên **bàn cờ thật ngoài đời qua Camera**:
1. **Tự động nhận diện 4 góc bàn cờ bằng OpenCV (`auto_detect_board`)**: tự tìm 4 góc ngoài của lưới 64 ô và nắn phẳng bàn cờ (`512×512`) mà không cần bấm chọn thủ công (vẫn có nút chọn tay dự phòng).
2. **Phân loại 64 ô bằng CNN (`SquareNet`)** thành 3 lớp: `Trống (0)`, `Quân Trắng (1)`, `Quân Đen (2)`.
3. **Học bộ cờ mới ngay trên Giao diện (`Học bộ cờ`)**: thao tác 100% bằng chuột để tinh chỉnh (fine-tune) cho bất kỳ bộ quân cờ mới hay màu bàn lạ nào chỉ trong ~30 giây và tự động nạp nóng vào ứng dụng.
4. **Giải mã nước đi hợp lệ (`MoveDecoder` + `BoardTracker`)**: lọc khung bị tay che (`hand`), chờ bàn cờ ổn định (`settle_frames`), thử mọi nước hợp lệ theo luật cờ vua (`python-chess`).
5. **Phân tích bằng Stockfish & Chatbot**: tự động kết nối Stockfish (thanh Eval, Top 3 gợi ý + mũi tên trên bàn cờ, tô đỏ nước sai) và cung cấp Chatbot nhận xét/trả lời câu hỏi tiếng Việt dựa trên số liệu Stockfish (có chốt chống bịa số liệu).
6. **File chạy Linux Native (`./ChessVision`)**: biên dịch bằng **Meson + GCC**, bấm đúp chuột hoặc mở từ menu ứng dụng trên Linux (Gentoo / Arch / Ubuntu / Hyprland...) là chạy ngay.

---

## Mục lục
1. [Cấu trúc thư mục](#1-cấu-trúc-thư-mục)
2. [Cài đặt môi trường & Chạy ngay trên Linux](#2-cài-đặt-môi-trường--chạy-ngay-trên-linux)
3. [Hướng dẫn sử dụng Giao diện (100% thao tác chuột & tự động)](#3-hướng-dẫn-sử-dụng-giao-diện-100-thao-tác-chuột--tự-động)
4. [Chuẩn bị Dataset bên ngoài dự án (Dành cho người muốn tự train lại từ đầu)](#4-chuẩn-bị-dataset-bên-ngoài-dự-án-dành-cho-người-muốn-tự-train-lại-từ-đầu)
5. [Huấn luyện 6 mô hình & Bảng kết quả Benchmark](#5-huấn-luyện-6-mô-hình--bảng-kết-quả-benchmark)
6. [Chạy bộ kiểm thử tự động (`pytest`)](#6-chạy-bộ-kiểm-thử-tự-động-pytest)
7. [Giới hạn thực tế & Xử lý lỗi thường gặp](#7-giới-hạn-thực-tế--xử-lý-lỗi-thường-gặp)

---

## 1. Cấu trúc thư mục

```text
0003-chessvision/
├── ChessVision             # File thực thi Linux native (ELF binary) — bấm vào là chạy
├── ChessVision.desktop     # Shortcut chuẩn FreeDesktop cho menu ứng dụng Linux
├── meson.build             # Cấu hình Meson để biên dịch file chạy Linux
├── packaging/linux/
│   └── launcher.c          # Mã nguồn C launcher tự kích hoạt .venv + Wayland/XCB + App
├── chessvision/            # Mã nguồn chính của hệ thống
│   ├── board_warp.py       # OpenCV tự động tìm 4 góc (auto_detect_board) & nắn phẳng bàn cờ
│   ├── squares.py          # Cắt bàn cờ đã nắn thành 64 ô 64x64 (margin & extra_top)
│   ├── model.py            # Kiến trúc SquareNet (small_cnn, mobilenet_v3_small, resnet18)
│   ├── train.py            # Pipeline huấn luyện từ YAML, AMP fp16, lưu checkpoint & metrics.json
│   ├── gui_finetune.py     # Cửa sổ & pipeline Học bộ cờ mới (Fine-tune) 100% bằng chuột trên GUI
│   ├── decoder.py          # Bộ giải mã nước đi hợp lệ (single-ply & multi-ply)
│   ├── tracker.py          # Phát hiện tay che (hand), đợi ổn định (settle_frames)
│   ├── live.py             # LivePipeline ghép toàn bộ luồng suy luận camera thời gian thực
│   ├── analysis.py         # Tích hợp Stockfish (eval, MultiPV, phân tích PGN)
│   ├── move_facts.py       # Trích xuất sự kiện chiến thuật từ kết quả Stockfish
│   ├── chatbot.py          # Chatbot trả lời dựa trên dữ liệu Stockfish (chống bịa)
│   ├── board_view.py       # Vẽ bàn cờ Tkinter với bộ quân Merida
│   ├── app_state.py        # Quản lý trạng thái ứng dụng & luồng nền Stockfish
│   └── app.py              # Điểm vào giao diện Desktop Tkinter
├── tools/                  # Công cụ dòng lệnh phục vụ chuẩn bị dataset huấn luyện
│   ├── adapters.py         # Bộ đọc dữ liệu cho ChessReD2K và dữ liệu tự chụp (own)
│   ├── make_squares.py     # Cắt ảnh bàn cờ thành tập memmap (.npy) 64x64 để train nhanh
│   ├── preview_warp.py     # Xuất ảnh kiểm tra nắn phẳng & lưới 64 ô
│   └── capture_game.py     # Công cụ CLI chụp ván cờ thành dataset (tùy chọn)
├── configs/                # Cấu hình YAML cho 6 mô hình thực nghiệm + fine-tune + Stockfish
├── scripts/
│   ├── build_linux.sh      # Biên dịch file chạy ./ChessVision và cài icon vào menu Linux
│   └── run_train.sh        # Script huấn luyện có kiểm tra CUDA & biến môi trường
├── experiments/            # Chạy thực nghiệm hàng loạt và đánh giá checkpoint (eval_checkpoint.py)
├── runs/                   # Thư mục lưu model.pt và metrics.json
├── assets/pieces/          # 12 ảnh PNG quân cờ chuẩn Merida
├── tests/                  # Bộ kiểm thử tự động (CPU-only)
└── requirement.txt         # Danh sách thư viện Python
```

---

## 2. Cài đặt môi trường & Chạy ngay trên Linux

### Phần mềm cần có
- **Python**: `3.10+` (kèm `tkinter` — trên Gentoo đảm bảo Python bật USE flag `tk`; Ubuntu: `sudo apt install python3-tk`).
- **Stockfish** *(tự động nhận diện từ `/usr/bin/stockfish`)*:
  - Gentoo: `sudo emerge games-chess/stockfish`
  - Arch: `sudo pacman -S stockfish`
  - Ubuntu/Debian: `sudo apt install stockfish`
- **Meson + Ninja + GCC** *(để biên dịch file chạy native Linux `./ChessVision`; trên Gentoo đã có sẵn)*.

### Bước 1: Tạo `.venv` và cài thư viện Python
```bash
git clone <url-repo-cua-nhom>
cd 0003-chessvision

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirement.txt
```

### Bước 2: Biên dịch file chạy Linux `./ChessVision` & cài vào Menu ứng dụng
```bash
bash scripts/build_linux.sh
```
Lệnh trên dùng **Meson + Ninja + GCC** tạo ra:
1. File thực thi native **`./ChessVision`** ngay trong thư mục gốc dự án.
2. Shortcut **`~/.local/share/applications/chessvision.desktop`** (có icon quân Vua).

### Bước 3: Mở ứng dụng
- **Cách 1 (Không cần terminal)**: Mở menu ứng dụng trên máy (Rofi / Wofi / Fuzzel / Application Menu) gõ **`ChessVision`** rồi Enter, hoặc mở trình quản lý file **bấm đúp vào file `ChessVision`**.
- **Cách 2 (Từ terminal)**:
  ```bash
  ./ChessVision
  ```
  *(Nếu dùng camera rời số 1 thay vì webcam mặc định số 0: `./ChessVision --camera 1`.)*

Khi khởi chạy, ứng dụng **tự động**:
- Chọn checkpoint tốt nhất hiện có (`runs/custom_board/model.pt` → `runs/finetune_member_a/model.pt` → `runs/member_a/model.pt`).
- Tự động kết nối `/usr/bin/stockfish`.
- Tự động dùng OpenCV nhận diện 4 góc bàn cờ ngay khi thấy bàn cờ trước camera.

---

## 3. Hướng dẫn sử dụng Giao diện (100% thao tác chuột & tự động)

### Tự động tìm 4 góc bàn cờ (OpenCV)
- Khi mới mở app (hoặc khi bạn lỡ tay làm xê dịch bàn cờ), hệ thống tự động gọi OpenCV dò lưới ô cờ và xoay hướng để **quân Trắng nằm ở dưới, quân Đen nằm ở trên**.
- Bất cứ lúc nào đổi vị trí camera/bàn cờ, bạn chỉ cần bấm nút **`Tự tìm góc`** trên giao diện (chạy mất ~1.5 giây). *(Nút `Chọn 4 góc` bằng chuột vẫn được giữ lại làm phương án dự phòng khi phòng quá tối.)*

### Học bộ cờ mới trực tiếp trên Giao diện (`Học bộ cờ` — Fine-tuning)
Khi bạn mượn hoặc mua một **bộ cờ mới có màu sắc, chất liệu hoặc hình dáng quân lạ**:
1. Bấm nút **`Học bộ cờ`** trên góc phải giao diện.
2. Kiểm tra khung **Camera đã nắn phẳng (Lưới 8×8)** bên trái đã khít ô cờ chưa (nếu lệch bấm `Tự tìm 4 góc (OpenCV)`).
3. Dạy máy bằng chuột (không cần gõ bất kỳ ký hiệu cờ nào):
   - Xếp 32 quân ở vị trí đầu ván → bấm **`Thế xuất phát`** → rút tay ra → bấm **`Chụp mẫu này`**.
   - Đi một nước trên bàn cờ thật, đồng thời **click chuột vào ô quân đi → ô đích** ngay trên **Bàn cờ mẫu** bên phải (nếu bấm nhầm có nút **`Lùi 1 nước`**, hoặc bấm **`Bàn trống`** để chụp 1 tấm mặt bàn không quân) → bấm **`Chụp mẫu này`**.
   - Lặp lại khoảng **10–20 thế cờ khác nhau**.
4. Bấm **`Bắt đầu Học bộ cờ (Fine-tune)`**: thanh tiến trình chạy ngay trên cửa sổ (~10–30 giây trên GPU), tự lưu vào `runs/custom_board/model.pt` và **tự động nạp ngay vào ứng dụng** để chơi luôn!

### Phân tích ván đấu với Stockfish & Chatbot
- **Trong khi chơi**: Thanh Eval Bar bên trái và khung **Gợi ý (Suggestions)** tự động cập nhật Top 3 nước đi tốt nhất + vẽ mũi tên gợi ý trên bàn cờ sau mỗi nước đi.
- **Sau khi chơi xong (hoặc giữa ván)**:
  - Bấm **`Tổng kết ván`** (kể cả chưa bấm `Phân tích` trước): ứng dụng tự chạy Stockfish chấm điểm từng nước ở luồng nền, **tô đỏ các nước sai** (`inaccuracy` / `mistake` / `blunder`), rồi tạo bản nhận xét tổng kết bằng tiếng Việt dựa trên số liệu Stockfish (camera vẫn chạy mượt không bị đơ).
  - Gõ câu hỏi vào ô **Chatbot phân tích**:
    - *"Phân tích ván cờ"*
    - *"Nước tệ nhất là nước nào?"*
    - *"Tại sao nước 5 sai?"*
    - *"Nước 5 nên đi gì tốt hơn?"*
    - *"Độ chính xác của hai bên là bao nhiêu?"*

---

## 4. Chuẩn bị Dataset bên ngoài dự án (Dành cho người muốn tự train lại từ đầu)

Dữ liệu huấn luyện gốc (**ChessReD2K**) có dung lượng lớn nên được để ngoài repo và trỏ qua 2 biến môi trường:

```bash
export CHESSRED_DIR="/path/to/Datasets/chessred2k"
export CHESS_SQUARES_DIR="/path/to/Datasets/chess_squares"
```

Cắt ảnh bàn cờ ChessReD2K thành tập memmap `.npy` (`64×64×3` uint8) cho 2 cấu hình `et0` (`extra_top=0.0`) và `et04` (`extra_top=0.4`):

```bash
source .venv/bin/activate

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

---

## 5. Huấn luyện 6 mô hình & Bảng kết quả Benchmark

Dự án gồm **1 bản gốc (`default`)** và **4 phiên bản cải tiến độc lập của các thành viên (`member_a` → `member_d`)** cùng thử nghiệm phụ `extra_top_04`, mỗi phiên bản kết hợp đầy đủ `backbone + freeze + activation + loss` khác nhau trên cùng tập `ChessReD2K`:

| Thư mục (`runs/`) | Config | Backbone | Pretrained | Activation | Freeze | Loss | `extra_top` | Tổng tham số | Tham số train | Độ chính xác từng ô (Val) | Move Accuracy (Val) | Tốc độ (ms/ô) |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- | :---: | ---: | ---: | :---: | :---: | ---: |
| `default` | `default.yaml` | `small_cnn` | Không | `relu` | `none` | `ce` | `0.0` | 23,891 | 23,891 | 98.69% | 100.0% | 0.1324 |
| `extra_top_04` | `extra_top_04.yaml` | `small_cnn` | Không | `relu` | `none` | `ce` | `0.4` | 23,891 | 23,891 | 98.69% | 100.0% | 0.1365 |
| **`member_a`** ⭐ | `member_a.yaml` | **`mobilenet_v3_small`** | **Có** | **`gelu`** | `first_n_blocks` (2) | **`focal`** | `0.0` | **928,739** | 927,531 | **99.75%** | **100.0%** | **0.0691** |
| `member_b` | `member_b.yaml` | `mobilenet_v3_small` | Có | `silu` | `all_but_head` | `ce` | `0.0` | 928,739 | 1,731 | 89.80% | 90.1% | 0.0620 |
| `member_c` | `member_c.yaml` | `small_cnn` | Không | `leaky_relu` | `none` | `weighted_ce` | `0.0` | 23,891 | 23,891 | 99.02% | 100.0% | 0.0476 |
| `member_d` | `member_d.yaml` | `resnet18` | Có | `mish` | `first_n_blocks` (2) | `focal` | `0.0` | 11,178,051 | 11,168,515 | 99.93% | 100.0% | 0.2943 |

### Kết quả Fine-tune trên bàn cờ thật ngoài đời (`finetune_member_a`)
Đánh giá trên tập kiểm thử độc lập (`4.288` ô cờ từ ván đấu thật chưa từng thấy lúc train):
- **Trước fine-tune (`member_a`)**: Overall Acc = `77.22%`, Move Acc = `86.36%`.
- **Sau fine-tune (`finetune_member_a`)**: Overall Acc = **`98.48%`** (Quân Trắng `100%`, Quân Đen `100%`), Move Acc = **`100.00%` (66/66 nước đi liên tiếp)**.

### Lệnh huấn luyện lại 6 mô hình
```bash
export CHESS_SQUARES_DIR="/path/to/Datasets/chess_squares"

python -m experiments.run_experiment --config \
  configs/default.yaml \
  configs/extra_top_04.yaml \
  configs/member_a.yaml \
  configs/member_b.yaml \
  configs/member_c.yaml \
  configs/member_d.yaml
```
Hoặc chạy lẻ từng cấu hình:
```bash
python -m chessvision.train --config configs/member_a.yaml
```

---

## 6. Chạy bộ kiểm thử tự động (`pytest`)

Toàn bộ unit test chạy hoàn toàn trên **CPU**, không cần GPU, không cần dataset ngoài hay mạng:

```bash
source .venv/bin/activate
python -m pytest -q
```

---

## 7. Giới hạn thực tế & Xử lý lỗi thường gặp

- **Camera & Bàn cờ**: nên đặt camera cố định, đủ ánh sáng; phù hợp nhất cho **cờ chậm, cờ nhanh (Rapid 10+0)** và **Blitz điềm đạm (5+0)** (không dùng cho cờ Bullet 1+0 ngoài đời vì tay che liên tục không đủ nhịp dừng ổn định).
- **Nếu đổi góc camera hoặc làm xê dịch bàn**: bấm nút **`Tự tìm góc`** trên giao diện (hoặc chờ ~1 giây ứng dụng tự căn lại).
- **Nếu đổi sang bộ cờ có màu quân lạ**: bấm nút **`Học bộ cờ`**, chụp ~10–20 mẫu bằng chuột rồi bấm **`Bắt đầu Học bộ cờ`** là nhận diện chuẩn ngay.

## 11. Đồng bộ lại thế cờ (resync) khi nhận sai nhiều nước
- Lỗi cần sửa: CNN chỉ biết màu ô nên khi đi nhanh nhiều nước liên tiếp (vd Bxh6 gxh6 Qxh6) board bị nhận sai vài ply; lịch sử lệch xa hơn cửa sổ sửa cũ (lùi 3, tiến 3) nên kẹt mãi.
- File mới `chessvision/resync.py` chứa hàm thuần `resync_search(board, probs, *, max_back=8, max_forward=4, beam_width=24, margin_threshold=1.0, time_budget_s=0.25) -> ResyncResult | None`. `ResyncResult` là dataclass frozen: back_steps:int, moves:tuple[chess.Move,...], score:float, margin:float. Không sửa board đầu vào (làm việc trên bản sao).
- Thuật toán: với k = 0..min(max_back, len(move_stack)) lùi k nước trên bản sao; từ mỗi cơ sở chạy beam search tới max_forward ply. Điểm = tổng log P[ô, trạng_thái] trên 64 ô (P shape (64,3)). Gộp ứng viên theo trạng thái 64 ô; phong cấp chỉ xét hậu mặc định như decoder. margin = điểm tốt nhất trừ điểm tốt nhất của trạng thái khác. Cắt tỉa: nếu số ô lệch giữa trạng thái hiện tại và trạng thái quan sát lớn hơn 4 x số ply còn lại thì bỏ nhánh. Hòa điểm thì ưu tiên ít lùi, ít ply (phạt 0.15 mỗi bước).
- Tính trạng thái 64 ô bằng bitboard (board.occupied_co[WHITE/BLACK] -> numpy), KHÔNG gọi piece_at 64 lần. Trả None nếu phương án tốt nhất không hơn thế hiện tại ít nhất max(2.0, 1.5*margin_threshold) điểm log, hoặc margin < margin_threshold.
- Hiệu năng: trường hợp xấu nhất giữa ván dưới 300 ms trên CPU; không chạy mỗi khung hình.
- Tích hợp trong live.py: `_try_auto_rollback_or_amend` gọi `resync_search` khi _mismatch_streak >= 3 và cách lần chạy trước >= 0.5 s; giữ nguyên chữ ký và hành vi hiện có. Thêm `LivePipeline.force_resync(frame_bgr) -> bool` (bỏ qua điều kiện streak, trả True nếu board đổi). Các test cũ trong tests/test_auto_rollback.py và tests/test_promotion_disambiguation.py vẫn phải pass.
- Test bắt buộc (CPU, ảnh tổng hợp bằng cv2, không đọc dữ liệu ngoài workspace): (1) lịch sử sai lệch 5-6 ply được khôi phục đúng; (2) ca Bxh6 gxh6 Qxh6 đi liên tiếp, từ một thế cờ có Be3 + Qd2 trắng, tốt đen g7 và h6 (tự dựng FEN và kiểm tra hợp lệ bằng chess.Board); (3) thế đã đúng thì resync_search trả None và lịch sử không đổi; (4) xác suất gần đều thì không đổi board.