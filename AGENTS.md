# AGENTS.md — chessvision (nhận nước cờ vua từ camera, thời gian thực)

Quy tắc chung cho MỌI task. Đọc kỹ trước khi viết code.

## 0. Luật cứng về token và tài nguyên (ưu tiên cao nhất)
- Agent CHỈ viết code và test. KHÔNG bao giờ: huấn luyện, tải dữ liệu, cài thư viện, chạy GPU, chạy vòng lặp dài, in log dài.
- Huấn luyện do con người chạy bằng `scripts/run_train.sh` khi agent đã dừng. Không viết code tự gọi `agy`, `main.py` hay công cụ agent khác.
- Mỗi task nhỏ: 1–2 file. Không sửa file ngoài `outputs` của task. Không thêm tính năng không được yêu cầu.
- Test chạy CPU, mỗi test dưới vài giây, không đọc dữ liệu ngoài workspace.

## 1. Mục tiêu
Camera cố định nhìn xuống bàn cờ thật. Mỗi ô chỉ phân loại 3 lớp: 0 = trống, 1 = quân trắng, 2 = quân đen. KHÔNG nhận diện loại quân.
Loại quân suy ra từ `chess.Board` (python-chess) bắt đầu ở thế xuất phát và cập nhật theo từng nước hợp lệ.
Nước đi được chọn bằng cách thử MỌI nước hợp lệ và lấy nước khớp nhất với xác suất CNN (không argmax từng ô rồi ghép tay).
Tốc độ: warp + cắt 64 ô + suy luận < 30 ms/khung trên CPU; chỉ phân loại lại các ô có thay đổi điểm ảnh so với khung ổn định trước, ô không đổi dùng lại xác suất cũ.
Phải dùng được cho ván 1 phút: nước đi liên tiếp 1–2 giây, tay che bàn, nhập thành, bắt tốt qua đường, phong cấp (mặc định hậu).

## 2. Dữ liệu
- Nguồn chính: ChessReD (ảnh thật chụp bằng điện thoại, góc nhìn người chơi, một FEN cho mỗi ảnh). Nhãn 4 góc bàn chỉ có ở tập con ChessReD2K (20 ván), nên chỉ dùng tập con đó để cắt ô.
- Biến môi trường (KHÔNG dùng đường dẫn tuyệt đối trong code): `CHESSRED_DIR` = thư mục dataset gốc; `CHESS_SQUARES_DIR` = nơi ghi ô đã cắt (mặc định `data/squares`, đã nằm trong .gitignore).
- `docs/chessred_format.md` là NGUỒN SỰ THẬT về định dạng annotation; `sample_data/annotations_sample.json` và `sample_data/images/` là 3 ảnh mẫu cùng cấu trúc thật. Chỉ dùng khóa có trong tài liệu đó. Thiếu thông tin thì báo lỗi rõ ràng (liệt kê thứ còn thiếu), KHÔNG đoán.
- Chia tập theo VÁN (game), không chia theo ảnh hay ô, để tránh rò rỉ. Dùng chia tập chính thức nếu `chessred_format.md` có; nếu không thì chia theo mã ván cố định bằng seed.
- Ô cắt lưu dạng mảng `uint8` (N,64,64,3) bằng `numpy.lib.format.open_memmap`: `x_{split}.npy`, `y_{split}.npy` (0/1/2), `meta_{split}.json` (mã ảnh, mã ván, chỉ số ô). Không ghi hàng trăm nghìn file PNG.
- Nhãn 3 lớp từ FEN: chữ hoa = trắng (1), chữ thường = đen (2), chữ số = ô trống (0). Thứ tự ô theo `chess.SQUARES` (a1=0 … h8=63).
- Hướng bàn: tham số cấu hình `corner_order` và `white_side`. Phải có `tools/preview_warp.py` lưu lưới ảnh bàn đã warp kèm FEN để con người kiểm tra hướng trước khi cắt hàng loạt. Lệch hướng làm đảo màu quân, nên đây là bước bắt buộc.
- Cắt ô có tham số `margin` (mặc định 0.2) và `extra_top` (thêm chiều cao phía trên ô, mặc định 0.0; dùng > 0 cho ảnh chụp nghiêng khi quân cao che ô kề).

## 3. Cấu trúc thư mục
```
chessvision/__init__.py
chessvision/board_warp.py     # 4 góc -> homography -> ảnh 512x512 (mỗi ô 64x64); lưu/đọc calibration.json
chessvision/squares.py        # cắt 64 ô, trả (64,3,64,64) float32; tham số margin, extra_top
chessvision/decoder.py        # MoveDecoder: Board + P(64,3) -> nước tốt nhất, điểm, biên độ, hoặc "uncertain"
chessvision/tracker.py        # phát hiện khung ổn định, loại khung có tay che
chessvision/model.py          # SquareNet cấu hình được (activation, loss, freeze)
chessvision/train.py          # CLI: python -m chessvision.train --config configs/x.yaml
chessvision/live.py           # vòng lặp camera + cửa sổ OpenCV
chessvision/analysis.py       # Stockfish chấm từng nước, đánh dấu nước sai, xuất json
tools/adapters.py             # đọc từng nguồn dữ liệu (chessred, own) -> (ảnh, FEN, 4 góc, mã ván)
tools/make_squares.py         # adapters + warp + cắt ô -> CHESS_SQUARES_DIR
tools/preview_warp.py         # lưu previews/*.png để kiểm tra hướng bàn bằng mắt
tools/capture_game.py         # chụp khung theo từng nước của ván PGN đã biết (gán nhãn tự động)
experiments/run_experiment.py # chạy một cấu hình, in bảng kết quả
experiments/compare.py        # gộp runs/*/metrics.json thành bảng markdown
configs/*.yaml
scripts/run_train.sh          # do con người cung cấp; agent không sửa
docs/chessred_format.md       # do con người cung cấp
tests/test_*.py, conftest.py
```

## 4. Hợp đồng giữa các module (đừng đổi tên/kiểu)
- `P`: `numpy.ndarray` shape (64,3), dòng cộng bằng 1, cột 0/1/2 = trống/trắng/đen. Chỉ số ô theo `chess.SQUARES`; `squares.py` phải đổi thứ tự cho khớp và có test.
- `MoveDecoder.decode(board, P) -> DecodeResult(move, score, margin, status)`, `status` in {"ok","uncertain","no_change"}.
  - Điểm một nước = tổng log P[ô, trạng_thái_kỳ_vọng] trên cả 64 ô của thế cờ sau nước đó. Có thêm ứng viên "không có nước".
  - Phong cấp mặc định hậu, cho phép tham số ghi đè. `uncertain` khi biên độ so với ứng viên thứ hai dưới ngưỡng cấu hình.
- Trạng thái ván luôn nằm trong `chess.Board`. Người chơi phải sửa được khi máy nhận sai (hoàn tác, nhập nước UCI tay, lật bàn).

## 5. Mô hình và huấn luyện
- `SquareNet`: đầu vào 3x64x64, 3 lớp ra. Cấu hình: `activation` in {relu, gelu, silu, leaky_relu, mish}; `loss` in {ce, label_smoothing, focal, weighted_ce}; `backbone` in {small_cnn, mobilenet_v3_small, resnet18}; `freeze` in {none, all_but_head, first_n_blocks} + `freeze_n`.
- Mọi lựa chọn đọc từ yaml; không viết cứng. Hỗ trợ `init_from` (nạp trọng số) và danh sách nguồn dữ liệu để tinh chỉnh trên ảnh tự chụp với learning rate nhỏ.
- Augmentation: độ sáng, tương phản, nhiễu, xoay/dịch nhẹ. KHÔNG lật ngang.
- `metrics.json` phải có: accuracy từng lớp, ma trận nhầm lẫn, per-square error, ms mỗi ô, số tham số, tên cấu hình, seed. Đặt seed cố định.
- Nếu dữ liệu có mã ván và thứ tự nước, `run_experiment.py` thêm chỉ số trên chuỗi khung: tỉ lệ nước đi đúng khi giải mã từ thế trước (đáp án lấy từ chênh lệch FEN liên tiếp). Thiếu thông tin thì bỏ qua chỉ số này và nói rõ.

## 6. Quy tắc code
- Python 3.10+. Thư viện cho phép: numpy, opencv-python, python-chess, torch, torchvision, pyyaml, pytest. Không thêm thư viện khác.
- Hàm thuần, có type hint, module ngắn. Code/tên biến tiếng Anh, chú thích tiếng Việt ngắn.
- Không tạo `Cargo.toml` hay file Rust. Không dùng framework web.

## 7. Kiểm thử
- `conftest.py` đặt `os.environ["CUDA_VISIBLE_DEVICES"] = ""` trước khi import torch.
- Dùng ảnh tổng hợp vẽ bằng `cv2` cho warp, cắt ô, tracker; dùng `sample_data/` cho adapter.
- `decoder` phải có test: nước thường, bắt quân, nhập thành hai bên, bắt tốt qua đường, phong cấp, khung không đổi, nhiễu vừa vẫn đúng nước, nhiễu lớn ra `uncertain`.

## 8. Hiển thị trực tiếp (live.py)
- Cửa sổ OpenCV: ảnh camera, bàn đã warp, FEN, nước vừa nhận, FPS, trạng thái (ok/uncertain/hand).
- Phím: `c` chọn 4 góc, `u` hoàn tác, `m` nhập nước UCI tay, `f` lật bàn, `r` ván mới, `s` lưu PGN, `q` thoát. Khóa phơi sáng/lấy nét nếu camera hỗ trợ, nếu không thì cảnh báo.

## 9. Phân tích (analysis.py)
- Đọc PGN, chạy Stockfish qua `chess.engine` (đường dẫn trong `STOCKFISH_PATH`). Mỗi nước tính centipawn loss và phân loại: tốt, không chính xác, sai lầm, sai lầm nặng theo ngưỡng cấu hình.
- Xuất json: FEN trước, nước đi, nước tốt nhất của engine, điểm trước/sau, loại. Chatbot sau này chỉ giải thích dựa trên các số này.

## 10. Bổ sung (thêm vào cuối AGENTS.md, các mục cũ vẫn giữ nguyên)
- Các module đang dùng: board_warp, squares, model, decoder, tracker, train, live, analysis, move_facts, chatbot, board_view, app_state, app. Không tồn tại game.py, pipeline.py, vision.py, tools/data_and_train.py, experiments/runner.py; không tạo lại.
- Thư viện cho phép thêm: tkinter (thư viện chuẩn) cho chessvision/app.py. Không dùng framework dựng trang, không gọi mạng trong code hay test.
- KHÔNG tìm hoặc cài skill mới. KHÔNG tạo thư mục reports/ hay file báo cáo, audit, README ngoài danh sách task.
- Chỉ ghi các file nêu trong task. Dữ liệu ô cờ nằm ngoài workspace (biến CHESS_SQUARES_DIR), test không được đọc dữ liệu thật.
- Quy ước checkpoint: model.pt là dict {state_dict, model_config}; live.py và app.py chỉ cần --checkpoint.
- Chatbot chỉ nói điều có trong số liệu engine hoặc suy ra bằng python-chess; không bịa lý do chiến thuật.
- Đánh giá chính của dự án là sequence_move_accuracy (độ chính xác theo nước đi), không chỉ độ chính xác từng ô.