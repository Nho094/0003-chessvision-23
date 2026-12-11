# Hướng dẫn sử dụng ChessVision

## Đánh giá pipeline trên video (`tools/eval_video.py`)

### Mục đích
`tools/eval_video.py` chạy `LivePipeline` trên một file video có sẵn (không cần giao diện Tkinter) để kiểm tra khả năng nhận diện nước đi, đo tốc độ xử lý và xuất báo cáo JSON kèm một dòng tóm tắt trên terminal.

### Cách chạy và các tham số CLI chính
```bash
python tools/eval_video.py \
  --video path/to/game.mp4 \
  --checkpoint runs/<exp>/model.pt \
  --calibration calibration.json \
  --pgn path/to/reference.pgn \
  --stride 3 \
  --out eval_video.json
```

Các tham số chính:
- `--video` *(bắt buộc)*: đường dẫn file video đầu vào.
- `--checkpoint` *(bắt buộc)*: đường dẫn checkpoint `SquareNet` (`model.pt`).
- `--calibration` *(mặc định: `calibration.json`)*: file hiệu chuẩn 4 góc bàn cờ. Nếu file chưa tồn tại, công cụ sẽ mở khung đầu tiên để chọn 4 góc tương tác rồi tự lưu lại.
- `--pgn` *(tùy chọn)*: file PGN chuẩn của ván đấu để đối chiếu nước đi.
- `--stride` *(mặc định: `3`)*: xử lý mỗi khung thứ `N` (tăng lên để chạy nhanh hơn, giảm xuống nếu ván đánh nhanh).
- `--start_sec`, `--end_sec` *(tùy chọn)*: chỉ đánh giá đoạn video trong khoảng thời gian (giây) chỉ định.
- `--out` *(mặc định: `eval_video.json`)*: đường dẫn file JSON lưu báo cáo.

### Các chỉ số đầu ra (JSON & tóm tắt)
- `frames_processed`: tổng số khung hình đã xử lý.
- `moves`: danh sách nước đi nhận diện được (`ply`, `timestamp_sec`, `uci`, `san`, `margin`, `status`).
- `predicted_pgn`: biên bản PGN suy ra từ chuỗi nước nhận diện.
- `uncertain_count`: số khung có kết quả giải mã ở trạng thái `uncertain`.
- `hand_occluded_frames`: số khung phát hiện tay che bàn cờ.
- `total_processing_time_sec`, `avg_ms_per_frame`: tổng thời gian và thời gian xử lý trung bình mỗi khung (ms).
- Khi có `--pgn`:
  - `reference_moves_count`: tổng số nước (ply) trong PGN chuẩn.
  - `first_divergence_ply`: số ply khớp liên tiếp từ đầu ván trước lần sai hoặc thiếu đầu tiên.
  - `resync_accuracy`: tỉ lệ nước nhận đúng khi đồng bộ lại trạng thái bàn cờ theo PGN chuẩn sau mỗi bước thay đổi ổn định (tránh lỗi lan truyền).

### Tiêu chí chọn video kiểm thử phù hợp
- **Camera cố định**: không di chuyển, zoom hoặc đổi góc quay trong suốt ván đấu để phép biến đổi homography trong `calibration.json` luôn chính xác.
- **Thấy trọn bàn cờ**: toàn bộ 4 góc và 64 ô cờ nằm rõ trong khung hình, không bị cắt mép hay che khuất cố định.
- **Có PGN chuẩn**: có biên bản ván đấu khớp với video để đo được `first_divergence_ply` và `resync_accuracy`.

> **Lưu ý về phân phối dữ liệu (Domain Shift):**
> Khi đánh giá trên các video quay ngoài tập huấn luyện (khác bộ quân, mặt bàn, ánh sáng hoặc góc camera so với dữ liệu huấn luyện như ChessReD), kết quả phản ánh bài kiểm tra **domain-shift** (khả năng tổng quát hóa sang môi trường mới), không phải độ chính xác **in-domain** của mô hình. Nếu cần độ chính xác cao trên góc máy/bộ cờ cố định của riêng bạn, hãy tinh chỉnh (fine-tune) thêm trên dữ liệu tự chụp.

---

## Quy trình chạy thử video YouTube (`1o1Xrj5-n1A`)

Link video: `http://www.youtube.com/watch?v=1o1Xrj5-n1A`

### Bước 1: Vào đúng thư mục dự án và kích hoạt `.venv`
*(Không dùng venv `my_Agent/AI` vì thiếu `torchvision`)*

```bash
cd /KINGSTON/Github/AI_Agent/projects/0003-chessvision
source .venv/bin/activate
```

### Bước 2: Tải video về máy bằng `yt-dlp`

```bash
mkdir -p /KINGSTON/Datasets/videos
yt-dlp -f "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best" \
  --merge-output-format mp4 \
  -o "/KINGSTON/Datasets/videos/van4.mp4" \
  "http://www.youtube.com/watch?v=1o1Xrj5-n1A"
```

### Bước 3: Chọn mốc giây bắt đầu (`T`) và cắt clip (tùy chọn)
Mở `/KINGSTON/Datasets/videos/van4.mp4` xem trước, tìm mốc giây `T` mà:
- Bàn cờ ở **thế xuất phát** (đủ 32 quân, chưa đi nước nào) và **không có tay che 4 góc**.
- Camera đứng yên (không zoom/chuyển cảnh).

Nếu video mở đầu có intro dài hoặc muốn chạy app Tkinter bắt đầu đúng từ giây `T`, cắt thành clip sạch (ví dụ từ giây `10` lấy `180` giây):

```bash
T=10
ffmpeg -y -ss $T -i /KINGSTON/Datasets/videos/van4.mp4 -t 180 -c copy /KINGSTON/Datasets/videos/van4_clip.mp4
```

*(Nếu dùng clip đã cắt `van4_clip.mp4`, đặt `VIDEO=/KINGSTON/Datasets/videos/van4_clip.mp4` và `START=0`. Nếu dùng video gốc, đặt `VIDEO=/KINGSTON/Datasets/videos/van4.mp4` và `START=$T`.)*

### Bước 4: Hiệu chuẩn 4 góc bàn cờ (`calib_van4.json`)
Dùng `QT_QPA_PLATFORM=xcb` trên Linux/Wayland để cửa sổ OpenCV hiển thị ổn định:

```bash
VIDEO=/KINGSTON/Datasets/videos/van4_clip.mp4
START=0
rm -f calib_van4.json

QT_QPA_PLATFORM=xcb python -m tools.eval_video \
  --video "$VIDEO" \
  --checkpoint runs/member_a/model.pt \
  --calibration calib_van4.json \
  --start_sec $START \
  --end_sec $((START + 2)) \
  --out /tmp/calib_check.json
```

**Thứ tự click 4 góc (chọn đúng mép ngoài của vùng 64 ô, KHÔNG click vào đỉnh quân xe hay viền gỗ có chữ số):**
1. `top_left` → góc ngoài ô **a8** (góc trên-trái phía quân Đen)
2. `top_right` → góc ngoài ô **h8** (góc trên-phải phía quân Đen)
3. `bottom_right` → góc ngoài ô **h1** (góc dưới-phải phía quân Trắng)
4. `bottom_left` → góc ngoài ô **a1** (góc dưới-trái phía quân Trắng)

*(Mẹo: nếu bàn quay ngang/lật ngược trong video, luôn chọn đúng 4 góc `a8 → h8 → h1 → a1` theo ký hiệu bàn cờ sao cho sau khi nắn thẳng, quân Trắng nằm ở 2 hàng dưới và quân Đen ở 2 hàng trên. Bấm `ESC` để chọn lại nếu click lệch.)*

### Bước 5: Kiểm tra nhanh độ chính xác 64 ô ở khung đầu (10 giây)

```bash
mkdir -p diag
python diag_start.py "$VIDEO" calib_van4.json $START
```

Đọc kết quả in ra (và mở ảnh `diag/warp_van2.jpg` để xem bàn đã nắn thẳng có khớp 8×8 không):
- **Đúng `≥ 60/64` ô**: góc bấm chuẩn và mô hình hợp bàn cờ này → chạy tiếp Bước 6.
- **Đúng `50–59/64` ô**: kiểm tra lại ảnh `diag/warp_van2.jpg` xem 4 góc có bị lệch vào trong/ra ngoài không, xóa `calib_van4.json` và làm lại Bước 4.
- **Đúng `< 50/64` ô** dù ảnh nắn thẳng đã khít 8×8: bị **domain shift** (khác chất liệu/màu quân cờ so với ChessReD) → cần chụp thêm dữ liệu hoặc fine-tune theo `configs/finetune_own.yaml`.

### Bước 6: Chạy ứng dụng giao diện trực tiếp (`chessvision.app`)

```bash
QT_QPA_PLATFORM=xcb python -m chessvision.app \
  --checkpoint runs/member_a/model.pt \
  --camera "$VIDEO" \
  --calibration calib_van4.json \
  --margin-threshold 2.0
```

Mẹo khi dùng app:
- Nếu video bắt đầu từ giữa ván, thêm `--fen "<chuỗi FEN>"`.
- Bấm nút **Chọn 4 góc** trên giao diện nếu muốn hiệu chuẩn lại trực tiếp bằng chuột.
- Tăng `--margin-threshold` (ví dụ `2.0` → `2.5`) nếu thấy báo nước đi giả khi tay vừa rút ra.

### Bước 7: Đánh giá hàng loạt không cần giao diện (`tools.eval_video`)

```bash
python -m tools.eval_video \
  --video "$VIDEO" \
  --checkpoint runs/member_a/model.pt \
  --calibration calib_van4.json \
  --stride 3 \
  --margin-threshold 2.0 \
  --out van4_eval.json
```

*(Nếu có file biên bản ván đấu chuẩn, thêm `--pgn path/to/van4.pgn` để đo `first_divergence_ply` và `resync_accuracy`.)*
