# Hồ sơ hiểu code — `0003-chessvision`

## 1. Tổng quan project
- **Tên project**: `0003-chessvision`
- **Số file Python**: `64` (kèm `0` file `.js`/`.rs`/`.html`)
- **Tổng số dòng mã (LOC Python)**: `19998`
- **Entry point**: `chessvision/analysis.py`, `chessvision/app.py`, `chessvision/live.py`, `chessvision/train.py`, `experiments/compare.py`, `experiments/eval_checkpoint.py`, `experiments/run_experiment.py`, `run_app.py`, `tools/capture_game.py`, `tools/make_squares.py`, `tools/preview_warp.py`

## 2. Thứ tự đọc khuyến nghị
1. `chessvision/analysis.py` — Phân tích ván cờ PGN bằng Stockfish và xuất kết quả JSON theo từng nước.
2. `chessvision/app.py` — Ứng dụng desktop Tkinter cho ChessVision.
3. `chessvision/live.py` — Vòng lặp suy luận thời gian thực từ camera và quản lý trạng thái ván cờ.
4. `chessvision/train.py` — Huấn luyện và đánh giá SquareNet từ tập ô cờ memmap uint8 (NHWC hoặc NCHW).
5. `experiments/compare.py` — Gộp các file metrics.json, kiểm tra điều kiện đánh giá nhất quán và xuất báo cáo Markdown.
6. `experiments/eval_checkpoint.py` — Đánh giá độc lập một checkpoint SquareNet trên tập val hoặc test.
7. `experiments/run_experiment.py` — Trình chạy thí nghiệm từ cấu hình YAML, kiểm tra điều kiện nhất quán và xuất metrics.json.
8. `run_app.py` — Điểm vào khởi chạy ứng dụng ChessVision (chạy trực tiếp hoặc đóng gói PyInstaller).
9. `tools/capture_game.py` — Công cụ chụp khung hình ván cờ thật theo từng nước đi và xuất annotations.json.
10. `tools/make_squares.py` — Tạo tập dữ liệu ô cờ dạng numpy memmap (uint8 NHWC) từ ChessReD2K hoặc nguồn tự chụp.
11. `tools/preview_warp.py` — Tạo ảnh xem trước bàn cờ đã warp kèm lưới 8x8, nhãn a1/h8 và đánh dấu quân P/p theo FEN.
12. `chessvision/paths.py` — Định vị thư mục gốc và các đường dẫn mặc định cho ChessVision (chạy nguồn hoặc đóng gói).
13. `chessvision/app_state.py` — Quản lý trạng thái ứng dụng độc lập Tkinter cho ChessVision.
14. `chessvision/board_view.py` — Vẽ bàn cờ và thanh đánh giá bằng OpenCV/NumPy.
15. `chessvision/board_warp.py` — Chưa có docstring.
16. `chessvision/camera_utils.py` — Tiện ích phát hiện camera và lưu cấu hình nguồn camera cho ChessVision.
17. `chessvision/chatbot.py` — Chatbot huấn luyện viên cờ vua chỉ trả lời dựa trên số liệu engine và move_facts.
18. `chessvision/decoder.py` — Chưa có docstring.
19. `chessvision/gui_finetune.py` — Hộp thoại và pipeline Fine-tune bộ cờ mới hoàn toàn trên giao diện Tkinter.
20. `chessvision/model.py` — Mô hình SquareNet cấu hình được cho phân loại 3 lớp ô cờ (0=trống, 1=trắng, 2=đen).
21. `chessvision/resync.py` — Chưa có docstring.
22. `chessvision/squares.py` — Chưa có docstring.
23. `chessvision/tracker.py` — Chưa có docstring.
24. `experiments/sequence_eval.py` — Đánh giá độ chính xác giải mã nước đi trên chuỗi khung hình theo từng ván.
25. `tools/adapters.py` — Bộ đọc dữ liệu ChessReD và chuyển đổi FEN sang nhãn 3 lớp.
26. `chessvision/move_facts.py` — Trích xuất sự kiện kiểm chứng được bằng python-chess cho một nước đi.
27. `chessvision/__init__.py` — Chưa có docstring.
28. `tests/conftest.py` — Chưa có docstring.
29. `tests/test_adapters.py` — Kiểm thử bộ đọc ChessReD và ánh xạ FEN -> nhãn 64 ô trong tools/adapters.py.
30. `tests/test_analysis.py` — Kiểm thử phân tích ván cờ PGN bằng mock Stockfish.
31. `tests/test_analysis_position.py` — Kiểm thử win_percent, analyze_position (MultiPV) và summarize_weak_moves bằng mock engine.
32. `tests/test_app_smoke.py` — Smoke test headless/mocked cho chessvision.app không cần màn hình, camera hay mạng.
33. `tests/test_app_state.py` — Chưa có docstring.
34. `tests/test_auto_board_and_gui_finetune.py` — Kiểm thử CPU-only cho OpenCV auto_detect_board và pipeline Fine-tune GUI.
35. `tests/test_auto_rollback.py` — Kiểm thử tự động hoàn tác & đính chính khi ảnh bàn cờ ổn định không khớp nước vừa chốt.
36. `tests/test_board_view.py` — Kiểm thử nhanh trên CPU cho chessvision.board_view.
37. `tests/test_board_warp.py` — Chưa có docstring.
38. `tests/test_camera_utils.py` — Kiểm thử đơn vị cho chessvision.camera_utils (không dùng camera thật).
39. `tests/test_capture_game.py` — Kiểm thử CPU nhanh cho tools/capture_game.py bằng khung hình tổng hợp.
40. `tests/test_chatbot.py` — Unit tests cho chessvision.chatbot (CPU-only, không gọi mạng hay dữ liệu ngoài).
41. `tests/test_compare.py` — Kiểm thử so sánh thí nghiệm và báo cáo Markdown trong experiments/compare.py.
42. `tests/test_decoder_and_tracker.py` — Chưa có docstring.
43. `tests/test_decoder_sequence.py` — Chưa có docstring.
44. `tests/test_eval_checkpoint.py` — Unit tests CPU cho experiments/eval_checkpoint.py.
45. `tests/test_experiments.py` — Kiểm thử CPU-only cho experiments/run_experiment.py và experiments/compare.py.
46. `tests/test_live.py` — Chưa có docstring.
47. `tests/test_make_squares.py` — Kiểm thử tools/make_squares.py với sample_data và ảnh tổng hợp.
48. `tests/test_model.py` — Kiểm thử nhanh trên CPU cho SquareNet trong chessvision/model.py.
49. `tests/test_model_and_train.py` — CPU-only unit and smoke tests for SquareNet and chessvision.train.
50. `tests/test_move_facts.py` — Kiểm thử đơn vị cho chessvision/move_facts.py (chỉ CPU, python-chess).
51. `tests/test_package_api.py` — Kiểm thử API công khai của gói chessvision và đảm bảo các module cũ đã bị xóa.
52. `tests/test_paths.py` — Unit tests cho chessvision.paths.
53. `tests/test_preview_warp.py` — Kiểm thử CPU nhanh cho tools/preview_warp.py bằng ảnh và annotation tổng hợp.
54. `tests/test_promotion_disambiguation.py` — Kiểm thử giải mã đa giả thuyết phong cấp (Hậu/Mã/Xe/Tượng) và nút đổi nhanh 1-click.
55. `tests/test_resync.py` — Kiểm thử resync_search theo hợp đồng mục 11 (CPU, không dùng dữ liệu ngoài).
56. `tests/test_resync_regression.py` — Kiểm thử hồi quy resync với ảnh bàn cờ tổng hợp OpenCV (cv2).
57. `tests/test_run_experiment.py` — Kiểm thử trình chạy thí nghiệm YAML trong experiments/run_experiment.py (CPU, nhanh).
58. `tests/test_sequence_eval.py` — Kiểm thử đánh giá chuỗi nước đi trong experiments/sequence_eval.py (CPU, nhanh).
59. `tests/test_squares.py` — Chưa có docstring.
60. `tests/test_tracker_recovery.py` — Chưa có docstring.
61. `tests/test_train.py` — Chưa có docstring.
62. `tests/test_train_augment.py` — Kiểm thử tăng cường dữ liệu batch (color jitter theo kênh) trên CPU.
63. `tests/test_train_nan.py` — Unit tests CPU-only cho focal loss float32, xử lý NaN và grad_clip trong train.py.
64. `tests/test_train_scheduler.py` — Kiểm thử nhanh CPU cho LR scheduler (none/cosine), warmup tuyến tính và weight_decay mặc định.

## 3. Luồng chạy từ entry point
- **`chessvision/analysis.py`**
  - `chessvision/analysis.py::main`
    - `chessvision/analysis.py::analyze_pgn`
      - `chessvision/analysis.py::load_analysis_config`
        - `chessvision/analysis.py::AnalysisConfig.__init__`
        - `chessvision/analysis.py::EngineConfig.__init__`
        - `chessvision/analysis.py::AnalysisThresholds.__init__`
      - `chessvision/analysis.py::load_pgn_game`
      - `chessvision/analysis.py::open_engine`
        - `chessvision/analysis.py::resolve_stockfish_path`
        - `chessvision/analysis.py::configure_engine_options`
      - `chessvision/analysis.py::analyze_game`
        - `chessvision/analysis.py::AnalysisConfig.__init__`
        - `chessvision/analysis.py::_analyse_position`
        - `chessvision/analysis.py::score_to_cp`
        - `chessvision/analysis.py::MoveAnalysis.__init__`
  - `chessvision/analysis.py::analyze_game`
    - `chessvision/analysis.py::AnalysisConfig.__init__`
    - `chessvision/analysis.py::_analyse_position`
    - `chessvision/analysis.py::score_to_cp`
    - `chessvision/analysis.py::MoveAnalysis.__init__`
    - `chessvision/analysis.py::classify_cpl`
  - `chessvision/analysis.py::analyze_move`
    - `chessvision/analysis.py::AnalysisThresholds.__init__`
    - `chessvision/analysis.py::_analyse_position`
    - `chessvision/analysis.py::score_to_cp`
    - `chessvision/analysis.py::_pv_to_san`
    - `chessvision/analysis.py::classify_cpl`
  - `chessvision/analysis.py::analyze_pgn`
    - `chessvision/analysis.py::load_analysis_config`
      - `chessvision/analysis.py::AnalysisConfig.__init__`
      - `chessvision/analysis.py::EngineConfig.__init__`
      - `chessvision/analysis.py::AnalysisThresholds.__init__`
    - `chessvision/analysis.py::load_pgn_game`
    - `chessvision/analysis.py::open_engine`
      - `chessvision/analysis.py::resolve_stockfish_path`
        - `chessvision/analysis.py::EngineNotFoundError.__init__`
        - `chessvision/paths.py::find_stockfish`
      - `chessvision/analysis.py::configure_engine_options`
    - `chessvision/analysis.py::analyze_game`
      - `chessvision/analysis.py::AnalysisConfig.__init__`
      - `chessvision/analysis.py::_analyse_position`
      - `chessvision/analysis.py::score_to_cp`
      - `chessvision/analysis.py::MoveAnalysis.__init__`
      - `chessvision/analysis.py::classify_cpl`
  - `chessvision/analysis.py::analyze_position`
    - `chessvision/analysis.py::win_percent`
    - `chessvision/analysis.py::score_to_cp`
    - `chessvision/analysis.py::_pv_to_san`
- **`chessvision/app.py`**
  - `chessvision/app.py::main`
    - `chessvision/app.py::parse_args`
      - `chessvision/paths.py::calibration_path`
        - `chessvision/paths.py::get_app_root`
      - `chessvision/paths.py::games_dir`
        - `chessvision/paths.py::get_app_root`
      - `chessvision/paths.py::assets_pieces_dir`
        - `chessvision/paths.py::get_app_root`
    - `chessvision/camera_utils.py::list_cameras`
      - `chessvision/camera_utils.py::_default_backend`
      - `chessvision/camera_utils.py::_read_camera_name`
      - `chessvision/camera_utils.py::CameraInfo.__init__`
    - `chessvision/camera_utils.py::camera_label`
    - `chessvision/app.py::resolve_default_checkpoint`
      - `chessvision/paths.py::find_checkpoint`
        - `chessvision/paths.py::get_app_root`
      - `chessvision/paths.py::finetune_model_dir`
        - `chessvision/paths.py::get_app_root`
    - `chessvision/live.py::load_model_checkpoint`
      - `chessvision/live.py::CheckpointError.__init__`
      - `chessvision/model.py::ModelConfig.__init__`
      - `chessvision/model.py::build_model`
        - `chessvision/model.py::ModelConfig.__init__`
        - `chessvision/model.py::SquareNet.__init__`
    - `chessvision/board_warp.py::load_calibration`
      - `chessvision/board_warp.py::BoardCalibration.from_dict`
    - `chessvision/decoder.py::MoveDecoder.__init__`
    - `chessvision/live.py::LivePipeline.__init__`
      - `chessvision/decoder.py::MoveDecoder.__init__`
      - `chessvision/tracker.py::FrameTracker.__init__`
        - `chessvision/board_warp.py::validate_corner_order`
      - `chessvision/live.py::make_square_classifier`
  - `chessvision/app.py::ChessVisionApp.__init__`
    - `chessvision/paths.py::calibration_path`
      - `chessvision/paths.py::get_app_root`
    - `chessvision/paths.py::assets_pieces_dir`
      - `chessvision/paths.py::get_app_root`
    - `chessvision/board_view.py::load_piece_images`
      - `chessvision/board_view.py::_to_bgra`
    - `chessvision/app.py::build_coach`
      - `chessvision/chatbot.py::ChessCoach.__init__`
        - `chessvision/chatbot.py::_normalize_row`
    - `chessvision/app.py::ChessVisionApp._build_ui`
      - `chessvision/app.py::ChessVisionApp._populate_camera_options`
        - `chessvision/camera_utils.py::camera_label`
      - `chessvision/app.py::ChessVisionApp.on_select_promotion`
        - `chessvision/app.py::ChessVisionApp.refresh_display`
      - `chessvision/app.py::ChessVisionApp._bind_linux_mousewheel`
      - `chessvision/app.py::ChessVisionApp.on_send_chat`
        - `chessvision/app.py::_parse_legal_move`
        - `chessvision/app.py::ChessVisionApp.refresh_display`
        - `chessvision/app.py::ChessVisionApp.append_chat`
        - `chessvision/app.py::ChessVisionApp._sync_coach`
    - `chessvision/app.py::ChessVisionApp.refresh_display`
      - `chessvision/app.py::board_at_ply`
      - `chessvision/board_view.py::render_board_image`
        - `chessvision/board_view.py::_square_rect`
        - `chessvision/board_view.py::_parse_move`
        - `chessvision/board_view.py::_square_center`
        - `chessvision/board_view.py::_blend_sprite`
      - `chessvision/app.py::bgr_to_ppm_bytes`
      - `chessvision/board_view.py::render_eval_bar`
      - `chessvision/app.py::draw_camera_preview`
      - `chessvision/app.py::format_suggestions`
    - `chessvision/app.py::ChessVisionApp._schedule_poll`
    - `chessvision/app.py::ChessVisionApp.on_refresh_cameras`
  - `chessvision/app.py::ChessVisionApp._apply_finetuned_checkpoint`
    - `chessvision/live.py::load_model_checkpoint`
      - `chessvision/live.py::CheckpointError.__init__`
      - `chessvision/model.py::ModelConfig.__init__`
      - `chessvision/model.py::build_model`
        - `chessvision/model.py::ModelConfig.__init__`
        - `chessvision/model.py::SquareNet.__init__`
    - `chessvision/app.py::ChessVisionApp.refresh_display`
      - `chessvision/app.py::board_at_ply`
      - `chessvision/board_view.py::render_board_image`
        - `chessvision/board_view.py::_square_rect`
        - `chessvision/board_view.py::_parse_move`
        - `chessvision/board_view.py::_square_center`
        - `chessvision/board_view.py::_blend_sprite`
      - `chessvision/app.py::bgr_to_ppm_bytes`
      - `chessvision/board_view.py::render_eval_bar`
      - `chessvision/app.py::draw_camera_preview`
      - `chessvision/app.py::format_suggestions`
    - `chessvision/app.py::ChessVisionApp.append_chat`
  - `chessvision/app.py::ChessVisionApp._build_ui`
    - `chessvision/app.py::ChessVisionApp._populate_camera_options`
      - `chessvision/camera_utils.py::camera_label`
    - `chessvision/app.py::ChessVisionApp.on_select_promotion`
      - `chessvision/app.py::ChessVisionApp.refresh_display`
        - `chessvision/app.py::board_at_ply`
        - `chessvision/board_view.py::render_board_image`
        - `chessvision/app.py::bgr_to_ppm_bytes`
        - `chessvision/board_view.py::render_eval_bar`
    - `chessvision/app.py::ChessVisionApp._bind_linux_mousewheel`
    - `chessvision/app.py::ChessVisionApp.on_send_chat`
      - `chessvision/app.py::_parse_legal_move`
      - `chessvision/app.py::ChessVisionApp.refresh_display`
        - `chessvision/app.py::board_at_ply`
        - `chessvision/board_view.py::render_board_image`
        - `chessvision/app.py::bgr_to_ppm_bytes`
        - `chessvision/board_view.py::render_eval_bar`
      - `chessvision/app.py::ChessVisionApp.append_chat`
      - `chessvision/app.py::ChessVisionApp._sync_coach`
        - `chessvision/app.py::build_coach`
        - `chessvision/app.py::moves_to_report_rows`
      - `chessvision/app.py::ChessVisionApp._needs_auto_analysis`
  - `chessvision/app.py::ChessVisionApp._poll_camera`
    - `chessvision/app.py::ChessVisionApp._drain_ui_queue`
    - `chessvision/app.py::ChessVisionApp.refresh_display`
      - `chessvision/app.py::board_at_ply`
      - `chessvision/board_view.py::render_board_image`
        - `chessvision/board_view.py::_square_rect`
        - `chessvision/board_view.py::_parse_move`
        - `chessvision/board_view.py::_square_center`
        - `chessvision/board_view.py::_blend_sprite`
      - `chessvision/app.py::bgr_to_ppm_bytes`
      - `chessvision/board_view.py::render_eval_bar`
      - `chessvision/app.py::draw_camera_preview`
      - `chessvision/app.py::format_suggestions`
    - `chessvision/app.py::ChessVisionApp.append_chat`
    - `chessvision/live.py::read_frame`
      - `chessvision/live.py::CameraError.__init__`
    - `chessvision/app.py::ChessVisionApp.on_auto_calibrate`
      - `chessvision/board_warp.py::auto_detect_board`
        - `chessvision/board_warp.py::_find_chessboard_pattern_quads`
        - `chessvision/board_warp.py::_find_contour_board_quad`
        - `chessvision/board_warp.py::_score_checkerboard_quad`
        - `chessvision/board_warp.py::warp_board`
      - `chessvision/board_warp.py::save_calibration`
      - `chessvision/app.py::ChessVisionApp.refresh_display`
        - `chessvision/app.py::board_at_ply`
        - `chessvision/board_view.py::render_board_image`
        - `chessvision/app.py::bgr_to_ppm_bytes`
        - `chessvision/board_view.py::render_eval_bar`
    - `chessvision/app.py::ChessVisionApp._schedule_poll`
- **`chessvision/live.py`**
  - `chessvision/live.py::main`
    - `chessvision/live.py::run_live`
      - `chessvision/live.py::CheckpointError.__init__`
      - `chessvision/live.py::load_model_checkpoint`
        - `chessvision/live.py::CheckpointError.__init__`
        - `chessvision/model.py::ModelConfig.__init__`
        - `chessvision/model.py::build_model`
      - `chessvision/board_warp.py::load_calibration`
        - `chessvision/board_warp.py::BoardCalibration.from_dict`
      - `chessvision/live.py::LivePipeline.__init__`
        - `chessvision/decoder.py::MoveDecoder.__init__`
        - `chessvision/tracker.py::FrameTracker.__init__`
        - `chessvision/live.py::make_square_classifier`
      - `chessvision/live.py::open_camera`
        - `chessvision/live.py::CameraError.__init__`
        - `chessvision/live.py::lock_camera_controls`
      - `chessvision/live.py::_AsyncUciPrompt.__init__`
  - `chessvision/live.py::LivePipeline.__init__`
    - `chessvision/decoder.py::MoveDecoder.__init__`
    - `chessvision/tracker.py::FrameTracker.__init__`
      - `chessvision/board_warp.py::validate_corner_order`
    - `chessvision/live.py::make_square_classifier`
  - `chessvision/live.py::LivePipeline._apply_resync_result`
    - `chessvision/live.py::LivePipeline._expand_promotion_Step`
  - `chessvision/live.py::LivePipeline._try_auto_rollback_or_amend`
    - `chessvision/live.py::LivePipeline.classify_all_squares`
      - `chessvision/squares.py::slice_squares`
        - `chessvision/squares.py::slice_squares_rgb`
    - `chessvision/decoder.py::board_to_states`
    - `chessvision/resync.py::resync_search`
      - `chessvision/resync.py::_prepare_log_probs`
      - `chessvision/resync.py::_states_to_bitboards`
      - `chessvision/resync.py::_full_position_key`
      - `chessvision/resync.py::_board_bitboards`
      - `chessvision/resync.py::ResyncResult.__init__`
    - `chessvision/live.py::LivePipeline._format_resync_notice`
    - `chessvision/live.py::LivePipeline._apply_resync_result`
      - `chessvision/live.py::LivePipeline._expand_promotion_Step`
    - `chessvision/decoder.py::DecodeResult.__init__`
    - `chessvision/tracker.py::TrackResult.__init__`
  - `chessvision/live.py::LivePipeline.classify_all_squares`
    - `chessvision/squares.py::slice_squares`
      - `chessvision/squares.py::slice_squares_rgb`
        - `chessvision/squares.py::orient_board`
        - `chessvision/squares.py::square_crop_box`
- **`chessvision/train.py`**
  - `chessvision/train.py::main`
    - `chessvision/train.py::parse_args`
    - `chessvision/train.py::train`
      - `chessvision/train.py::_seed_everything`
      - `chessvision/train.py::resolve_squares_dirs`
        - `chessvision/train.py::_expand_path`
      - `chessvision/train.py::_resolve_device`
      - `chessvision/train.py::_load_split_dataset`
        - `chessvision/train.py::SquareMemmapDataset.__init__`
        - `chessvision/train.py::extract_meta_records`
      - `chessvision/train.py::_expand_path`
      - `chessvision/train.py::_build_loss`
  - `chessvision/train.py::SquareMemmapDataset.__getitem__`
    - `chessvision/train.py::square_to_nchw_float`
  - `chessvision/train.py::SquareMemmapDataset.__init__`
    - `chessvision/train.py::resolve_square_layout`
  - `chessvision/train.py::_build_scheduler`
    - `chessvision/train.py::_lr_scale`
  - `chessvision/train.py::_load_split_dataset`
    - `chessvision/train.py::SquareMemmapDataset.__init__`
      - `chessvision/train.py::resolve_square_layout`
    - `chessvision/train.py::extract_meta_records`
- **`experiments/compare.py`**
  - `experiments/compare.py::main`
    - `experiments/compare.py::parse_args`
    - `experiments/compare.py::load_run_metrics`
      - `experiments/compare.py::discover_metrics_paths`
    - `experiments/compare.py::render_markdown_report`
      - `experiments/compare.py::validate_comparable_runs`
        - `experiments/compare.py::extract_run_conditions`
      - `experiments/compare.py::extract_run_conditions`
        - `chessvision/train.py::resolve_squares_dirs`
      - `experiments/compare.py::compute_overall_accuracy`
      - `experiments/compare.py::build_summary_rows`
        - `experiments/compare.py::compute_overall_accuracy`
        - `experiments/compare.py::find_baseline_run`
        - `experiments/compare.py::extract_seq_move_accuracy`
        - `experiments/compare.py::extract_dimensions`
      - `experiments/compare.py::_fmt_opt_float`
      - `experiments/compare.py::select_best_config_by_val_seq`
        - `experiments/compare.py::extract_seq_move_accuracy`
        - `experiments/compare.py::compute_overall_accuracy`
    - `experiments/compare.py::render_csv_report`
      - `experiments/compare.py::validate_comparable_runs`
        - `experiments/compare.py::extract_run_conditions`
      - `experiments/compare.py::extract_run_conditions`
        - `chessvision/train.py::resolve_squares_dirs`
      - `experiments/compare.py::build_summary_rows`
        - `experiments/compare.py::compute_overall_accuracy`
        - `experiments/compare.py::find_baseline_run`
        - `experiments/compare.py::extract_seq_move_accuracy`
        - `experiments/compare.py::extract_dimensions`
  - `experiments/compare.py::build_summary_rows`
    - `experiments/compare.py::compute_overall_accuracy`
    - `experiments/compare.py::find_baseline_run`
    - `experiments/compare.py::extract_seq_move_accuracy`
      - `experiments/compare.py::_raw_seq_entry`
    - `experiments/compare.py::extract_dimensions`
    - `experiments/compare.py::summarize_per_square_error`
    - `experiments/compare.py::extract_dataset_label`
      - `experiments/compare.py::extract_run_conditions`
        - `chessvision/train.py::resolve_squares_dirs`
  - `experiments/compare.py::compare_by_dimension`
    - `experiments/compare.py::group_runs_by_dimension`
      - `experiments/compare.py::extract_dimensions`
    - `experiments/compare.py::compute_overall_accuracy`
  - `experiments/compare.py::extract_dataset_label`
    - `experiments/compare.py::extract_run_conditions`
      - `chessvision/train.py::resolve_squares_dirs`
        - `chessvision/train.py::_expand_path`
  - `experiments/compare.py::extract_run_conditions`
    - `chessvision/train.py::resolve_squares_dirs`
      - `chessvision/train.py::_expand_path`
- **`experiments/eval_checkpoint.py`**
  - `experiments/eval_checkpoint.py::main`
    - `experiments/eval_checkpoint.py::parse_args`
    - `experiments/eval_checkpoint.py::evaluate_checkpoint`
      - `chessvision/live.py::load_model_checkpoint`
        - `chessvision/live.py::CheckpointError.__init__`
        - `chessvision/model.py::ModelConfig.__init__`
        - `chessvision/model.py::build_model`
      - `chessvision/train.py::SquareMemmapDataset.__init__`
        - `chessvision/train.py::resolve_square_layout`
      - `chessvision/train.py::extract_meta_records`
      - `chessvision/train.py::_square_name`
      - `experiments/eval_checkpoint.py::_evaluate_sequence`
        - `experiments/sequence_eval.py::sequence_move_accuracy`
    - `experiments/eval_checkpoint.py::format_summary`
  - `experiments/eval_checkpoint.py::_evaluate_sequence`
    - `experiments/sequence_eval.py::sequence_move_accuracy`
      - `chessvision/decoder.py::MoveDecoder.__init__`
      - `experiments/sequence_eval.py::_find_unique_legal_move`
  - `experiments/eval_checkpoint.py::evaluate_checkpoint`
    - `chessvision/live.py::load_model_checkpoint`
      - `chessvision/live.py::CheckpointError.__init__`
      - `chessvision/model.py::ModelConfig.__init__`
      - `chessvision/model.py::build_model`
        - `chessvision/model.py::ModelConfig.__init__`
        - `chessvision/model.py::SquareNet.__init__`
    - `chessvision/train.py::SquareMemmapDataset.__init__`
      - `chessvision/train.py::resolve_square_layout`
    - `chessvision/train.py::extract_meta_records`
    - `chessvision/train.py::_square_name`
    - `experiments/eval_checkpoint.py::_evaluate_sequence`
      - `experiments/sequence_eval.py::sequence_move_accuracy`
        - `chessvision/decoder.py::MoveDecoder.__init__`
        - `experiments/sequence_eval.py::_find_unique_legal_move`
- **`experiments/run_experiment.py`**
  - `experiments/run_experiment.py::main`
    - `experiments/run_experiment.py::parse_args`
    - `experiments/run_experiment.py::run_experiment`
      - `experiments/run_experiment.py::load_config`
      - `experiments/run_experiment.py::extract_eval_conditions`
        - `chessvision/train.py::resolve_squares_dirs`
      - `experiments/run_experiment.py::_load_model_from_checkpoint`
        - `chessvision/model.py::build_model`
      - `experiments/run_experiment.py::_predict_split`
        - `chessvision/train.py::SquareMemmapDataset.__init__`
        - `chessvision/train.py::extract_meta_records`
      - `experiments/run_experiment.py::_evaluate_sequence_split`
        - `experiments/sequence_eval.py::sequence_move_accuracy`
      - `experiments/run_experiment.py::_compute_split_square_metrics`
        - `chessvision/train.py::_square_name`
    - `experiments/run_experiment.py::run_experiments`
      - `experiments/run_experiment.py::load_config`
      - `experiments/run_experiment.py::validate_consistent_conditions`
        - `experiments/run_experiment.py::extract_eval_conditions`
      - `experiments/run_experiment.py::run_experiment`
        - `experiments/run_experiment.py::load_config`
        - `experiments/run_experiment.py::extract_eval_conditions`
        - `experiments/run_experiment.py::_load_model_from_checkpoint`
        - `experiments/run_experiment.py::_predict_split`
    - `experiments/run_experiment.py::format_results_table`
      - `experiments/run_experiment.py::_compute_overall_accuracy`
  - `experiments/run_experiment.py::_check_sequence_metadata`
    - `chessvision/train.py::extract_meta_records`
    - `chessvision/train.py::read_meta`
  - `experiments/run_experiment.py::_compute_split_square_metrics`
    - `chessvision/train.py::_square_name`
  - `experiments/run_experiment.py::_evaluate_sequence_split`
    - `experiments/sequence_eval.py::sequence_move_accuracy`
      - `chessvision/decoder.py::MoveDecoder.__init__`
      - `experiments/sequence_eval.py::_find_unique_legal_move`
  - `experiments/run_experiment.py::_load_model_from_checkpoint`
    - `chessvision/model.py::build_model`
      - `chessvision/model.py::ModelConfig.__init__`
      - `chessvision/model.py::SquareNet.__init__`
        - `chessvision/model.py::_build_small_cnn`
        - `chessvision/model.py::_build_mobilenet_v3_small`
        - `chessvision/model.py::_build_resnet18`
        - `chessvision/model.py::SquareNet.apply_freeze`
- **`run_app.py`**
  - Chạy trực tiếp cấp module, nạp: `chessvision/app.py`
- **`tools/capture_game.py`**
  - `tools/capture_game.py::main`
    - `tools/capture_game.py::parse_args`
    - `chessvision/board_warp.py::load_calibration`
      - `chessvision/board_warp.py::BoardCalibration.from_dict`
    - `tools/capture_game.py::CaptureSession.__init__`
      - `chessvision/tracker.py::FrameTracker.__init__`
        - `chessvision/board_warp.py::validate_corner_order`
    - `tools/capture_game.py::run_capture_loop`
      - `tools/capture_game.py::_draw_overlay`
  - `tools/capture_game.py::CaptureSession.__init__`
    - `chessvision/tracker.py::FrameTracker.__init__`
      - `chessvision/board_warp.py::validate_corner_order`
  - `tools/capture_game.py::CaptureSession.apply_move`
    - `tools/capture_game.py::parse_move`
  - `tools/capture_game.py::CaptureSession.capture_stable_frame`
    - `tools/capture_game.py::corners_to_dict`
  - `tools/capture_game.py::run_capture_loop`
    - `tools/capture_game.py::_draw_overlay`
- **`tools/make_squares.py`**
  - `tools/make_squares.py::main`
    - `tools/make_squares.py::parse_args`
    - `tools/make_squares.py::_load_config`
    - `tools/adapters.py::load_chessred`
      - `tools/adapters.py::_validate_corner_order`
      - `tools/adapters.py::_require_dict`
      - `tools/adapters.py::_require_keys`
      - `tools/adapters.py::_parse_categories`
        - `tools/adapters.py::_require_list`
        - `tools/adapters.py::_require_dict`
        - `tools/adapters.py::_require_keys`
        - `tools/adapters.py::_is_int`
      - `tools/adapters.py::_require_list`
      - `tools/adapters.py::_is_int`
    - `tools/make_squares.py::load_own_samples`
      - `chessvision/board_warp.py::validate_corner_order`
      - `tools/adapters.py::ChessReDSample.__init__`
    - `tools/make_squares.py::build_square_dataset`
      - `chessvision/board_warp.py::validate_corner_order`
      - `chessvision/board_warp.py::validate_white_side`
      - `tools/make_squares.py::default_output_dir`
      - `tools/make_squares.py::partition_by_game`
      - `tools/make_squares.py::_write_split`
        - `chessvision/board_warp.py::warp_board`
        - `chessvision/squares.py::slice_squares_rgb`
        - `tools/adapters.py::fen_to_labels`
      - `tools/make_squares.py::validate_dataset`
  - `tools/make_squares.py::_write_split`
    - `chessvision/board_warp.py::warp_board`
      - `chessvision/board_warp.py::compute_homography`
        - `chessvision/board_warp.py::normalize_corners`
    - `chessvision/squares.py::slice_squares_rgb`
      - `chessvision/squares.py::orient_board`
        - `chessvision/board_warp.py::validate_white_side`
      - `chessvision/squares.py::square_crop_box`
    - `tools/adapters.py::fen_to_labels`
      - `tools/adapters.py::_square_index`
  - `tools/make_squares.py::build_square_dataset`
    - `chessvision/board_warp.py::validate_corner_order`
    - `chessvision/board_warp.py::validate_white_side`
    - `tools/make_squares.py::default_output_dir`
    - `tools/make_squares.py::partition_by_game`
    - `tools/make_squares.py::_write_split`
      - `chessvision/board_warp.py::warp_board`
        - `chessvision/board_warp.py::compute_homography`
      - `chessvision/squares.py::slice_squares_rgb`
        - `chessvision/squares.py::orient_board`
        - `chessvision/squares.py::square_crop_box`
      - `tools/adapters.py::fen_to_labels`
        - `tools/adapters.py::_square_index`
    - `tools/make_squares.py::validate_dataset`
  - `tools/make_squares.py::load_own_samples`
    - `chessvision/board_warp.py::validate_corner_order`
    - `tools/adapters.py::ChessReDSample.__init__`
- **`tools/preview_warp.py`**
  - `tools/preview_warp.py::main`
    - `tools/preview_warp.py::generate_previews`
      - `chessvision/board_warp.py::validate_corner_order`
      - `chessvision/board_warp.py::validate_white_side`
      - `tools/adapters.py::load_chessred`
        - `tools/adapters.py::_validate_corner_order`
        - `tools/adapters.py::_require_dict`
        - `tools/adapters.py::_require_keys`
        - `tools/adapters.py::_parse_categories`
      - `tools/preview_warp.py::select_evenly_across_games`
        - `tools/preview_warp.py::_evenly_spaced_indices`
      - `chessvision/board_warp.py::warp_board`
        - `chessvision/board_warp.py::compute_homography`
      - `tools/preview_warp.py::draw_warp_overlay`
        - `tools/adapters.py::fen_to_labels`
  - `tools/preview_warp.py::draw_warp_overlay`
    - `tools/adapters.py::fen_to_labels`
      - `tools/adapters.py::_square_index`
  - `tools/preview_warp.py::generate_previews`
    - `chessvision/board_warp.py::validate_corner_order`
    - `chessvision/board_warp.py::validate_white_side`
    - `tools/adapters.py::load_chessred`
      - `tools/adapters.py::_validate_corner_order`
      - `tools/adapters.py::_require_dict`
      - `tools/adapters.py::_require_keys`
      - `tools/adapters.py::_parse_categories`
        - `tools/adapters.py::_require_list`
        - `tools/adapters.py::_require_dict`
        - `tools/adapters.py::_require_keys`
        - `tools/adapters.py::_is_int`
      - `tools/adapters.py::_require_list`
      - `tools/adapters.py::_is_int`
    - `tools/preview_warp.py::select_evenly_across_games`
      - `tools/preview_warp.py::_evenly_spaced_indices`
    - `chessvision/board_warp.py::warp_board`
      - `chessvision/board_warp.py::compute_homography`
        - `chessvision/board_warp.py::normalize_corners`
    - `tools/preview_warp.py::draw_warp_overlay`
      - `tools/adapters.py::fen_to_labels`
        - `tools/adapters.py::_square_index`
  - `tools/preview_warp.py::select_evenly_across_games`
    - `tools/preview_warp.py::_evenly_spaced_indices`

## 4. Chi tiết từng file

### `chessvision/analysis.py` (602 LOC) — Phân tích ván cờ PGN bằng Stockfish và xuất kết quả JSON theo từng nước.
- Thành phần chính: `class EngineNotFoundError`, `class AnalysisThresholds`, `class EngineConfig`, `load_analysis_config()`, `win_percent()`, `score_to_cp()`, `classify_cpl()`

### `chessvision/app.py` (1192 LOC) — Ứng dụng desktop Tkinter cho ChessVision.
- Thành phần chính: `class ChessVisionApp`, `bgr_to_ppm_bytes()`, `build_coach()`, `moves_to_report_rows()`, `board_at_ply()`

### `chessvision/live.py` (1077 LOC) — Vòng lặp suy luận thời gian thực từ camera và quản lý trạng thái ván cờ.
- Thành phần chính: `class CameraError`, `class CheckpointError`, `class LiveFrameResult`, `load_model_checkpoint()`, `make_square_classifier()`, `lock_camera_controls()`, `open_camera()`

### `chessvision/train.py` (693 LOC) — Huấn luyện và đánh giá SquareNet từ tập ô cờ memmap uint8 (NHWC hoặc NCHW).
- Thành phần chính: `class SquareMemmapDataset`, `read_meta()`, `extract_meta_records()`, `resolve_square_layout()`, `square_to_nchw_float()`

### `experiments/compare.py` (677 LOC) — Gộp các file metrics.json, kiểm tra điều kiện đánh giá nhất quán và xuất báo cáo Markdown.
- Thành phần chính: `discover_metrics_paths()`, `load_run_metrics()`, `extract_run_conditions()`, `validate_comparable_runs()`

### `experiments/eval_checkpoint.py` (176 LOC) — Đánh giá độc lập một checkpoint SquareNet trên tập val hoặc test.
- Thành phần chính: `evaluate_checkpoint()`, `format_summary()`, `parse_args()`, `main()`

### `experiments/run_experiment.py` (506 LOC) — Trình chạy thí nghiệm từ cấu hình YAML, kiểm tra điều kiện nhất quán và xuất metrics.json.
- Thành phần chính: `load_config()`, `extract_eval_conditions()`, `validate_consistent_conditions()`, `run_experiment()`

### `run_app.py` (8 LOC) — Điểm vào khởi chạy ứng dụng ChessVision (chạy trực tiếp hoặc đóng gói PyInstaller).

### `tools/capture_game.py` (265 LOC) — Công cụ chụp khung hình ván cờ thật theo từng nước đi và xuất annotations.json.
- Thành phần chính: `class CaptureSession`, `parse_move()`, `corners_to_dict()`, `run_capture_loop()`, `parse_args()`

### `tools/make_squares.py` (539 LOC) — Tạo tập dữ liệu ô cờ dạng numpy memmap (uint8 NHWC) từ ChessReD2K hoặc nguồn tự chụp.
- Thành phần chính: `default_output_dir()`, `load_own_samples()`, `partition_by_game()`, `validate_dataset()`

### `tools/preview_warp.py` (267 LOC) — Tạo ảnh xem trước bàn cờ đã warp kèm lưới 8x8, nhãn a1/h8 và đánh dấu quân P/p theo FEN.
- Thành phần chính: `select_evenly_across_games()`, `draw_warp_overlay()`, `generate_previews()`, `build_parser()`

### `chessvision/paths.py` (87 LOC) — Định vị thư mục gốc và các đường dẫn mặc định cho ChessVision (chạy nguồn hoặc đóng gói).
- Thành phần chính: `get_app_root()`, `assets_pieces_dir()`, `calibration_path()`, `games_dir()`

### `chessvision/app_state.py` (481 LOC) — Quản lý trạng thái ứng dụng độc lập Tkinter cho ChessVision.
- Thành phần chính: `class MoveRecord`, `class DisplayState`, `class AppState`

### `chessvision/board_view.py` (279 LOC) — Vẽ bàn cờ và thanh đánh giá bằng OpenCV/NumPy.
- Thành phần chính: `load_piece_images()`, `render_board_image()`, `render_eval_bar()`

### `chessvision/board_warp.py` (494 LOC) — Chưa có docstring mô tả vai trò.
- Thành phần chính: `class BoardCalibration`, `validate_corner_order()`, `validate_white_side()`, `normalize_corners()`, `compute_homography()`

### `chessvision/camera_utils.py` (144 LOC) — Tiện ích phát hiện camera và lưu cấu hình nguồn camera cho ChessVision.
- Thành phần chính: `class CameraInfo`, `normalize_source()`, `list_cameras()`, `camera_label()`, `load_camera_preference()`

### `chessvision/chatbot.py` (502 LOC) — Chatbot huấn luyện viên cờ vua chỉ trả lời dựa trên số liệu engine và move_facts.
- Thành phần chính: `class ChessCoach`

### `chessvision/decoder.py` (180 LOC) — Chưa có docstring mô tả vai trò.
- Thành phần chính: `class DecodeResult`, `class MoveDecoder`, `board_to_states()`

### `chessvision/gui_finetune.py` (611 LOC) — Hộp thoại và pipeline Fine-tune bộ cờ mới hoàn toàn trên giao diện Tkinter.
- Thành phần chính: `class FineTuneDialog`, `board_states_from_fen()`, `finetune_from_captured_boards()`

### `chessvision/model.py` (369 LOC) — Mô hình SquareNet cấu hình được cho phân loại 3 lớp ô cờ (0=trống, 1=trắng, 2=đen).
- Thành phần chính: `class ModelConfig`, `class SquareNet`, `build_model()`, `count_parameters()`

### `chessvision/resync.py` (224 LOC) — Chưa có docstring mô tả vai trò.
- Thành phần chính: `class ResyncResult`, `resync_search()`

### `chessvision/squares.py` (125 LOC) — Chưa có docstring mô tả vai trò.
- Thành phần chính: `orient_board()`, `square_crop_box()`, `slice_squares_rgb()`, `slice_squares()`

### `chessvision/tracker.py` (351 LOC) — Chưa có docstring mô tả vai trò.
- Thành phần chính: `class TrackResult`, `class FrameTracker`, `estimate_noise()`, `square_diffs()`

### `experiments/sequence_eval.py` (126 LOC) — Đánh giá độ chính xác giải mã nước đi trên chuỗi khung hình theo từng ván.
- Thành phần chính: `sequence_move_accuracy()`

### `tools/adapters.py` (403 LOC) — Bộ đọc dữ liệu ChessReD và chuyển đổi FEN sang nhãn 3 lớp.
- Thành phần chính: `class ChessReDSample`, `fen_to_labels()`, `load_chessred()`

### `chessvision/move_facts.py` (131 LOC) — Trích xuất sự kiện kiểm chứng được bằng python-chess cho một nước đi.
- Thành phần chính: `move_facts()`

### `chessvision/__init__.py` (31 LOC) — Chưa có docstring mô tả vai trò.

### `tests/conftest.py` (3 LOC) — Chưa có docstring mô tả vai trò.

### `tests/test_adapters.py` (291 LOC) — Kiểm thử bộ đọc ChessReD và ánh xạ FEN -> nhãn 64 ô trong tools/adapters.py.
- Thành phần chính: `test_load_chessred_sample_data()`, `test_load_chessred_optional_corners_and_filter()`, `test_load_chessred_custom_corner_order_and_env_root()`, `test_fen_to_labels_starting_position_and_full_fen()`

### `tests/test_analysis.py` (393 LOC) — Kiểm thử phân tích ván cờ PGN bằng mock Stockfish.
- Thành phần chính: `class FakeEngine`, `test_load_yaml_thresholds_and_classification_boundaries()`, `test_load_default_config_and_invalid_thresholds()`, `test_analyze_game_cpl_and_classifications()`, `test_mate_score_handling_and_checkmate_terminal_position()`

### `tests/test_analysis_position.py` (236 LOC) — Kiểm thử win_percent, analyze_position (MultiPV) và summarize_weak_moves bằng mock engine.
- Thành phần chính: `class FakeMultiPVEngine`, `test_win_percent_formula_and_clamping()`, `test_analyze_position_multipv_lines_and_pv_cap()`, `test_analyze_position_single_legal_move()`, `test_analyze_position_checkmate()`

### `tests/test_app_smoke.py` (806 LOC) — Smoke test headless/mocked cho chessvision.app không cần màn hình, camera hay mạng.
- Thành phần chính: `test_build_coach_returns_chess_coach()`, `test_helpers_board_suggestions_and_preview()`, `test_app_headless_smoke_and_callbacks()`, `test_parse_args_pieces_dir()`

### `tests/test_app_state.py` (357 LOC) — Chưa có docstring mô tả vai trò.
- Thành phần chính: `test_tick_maps_statuses_and_records_san_moves()`, `test_undo_flip_manual_uci_and_pgn_autosave()`, `test_request_analysis_attaches_cp_loss_and_classification()`, `test_live_suggestions_keeps_only_latest_position()`

_Đã rút gọn chi tiết 31/64 file còn lại để giữ báo cáo trong ngưỡng 60,000 ký tự (xem đầy đủ trong `code_map.json`)._

## 5. Sơ đồ Mermaid
```mermaid
flowchart LR
    %% Đã rút gọn: hiển thị 60/1199 cạnh có mức độ liên quan (bậc kết nối) cao nhất.
    N0["chessvision/app.py::ChessVisionApp.__init__"]
    N1["chessvision/app.py::ChessVisionApp.refresh_display"]
    N2["chessvision/board_view.py::render_board_image"]
    N3["chessvision/app.py::main"]
    N4["chessvision/decoder.py::MoveDecoder.__init__"]
    N5["chessvision/live.py::LivePipeline.__init__"]
    N6["chessvision/app_state.py::AppState.__init__"]
    N7["chessvision/tracker.py::FrameTracker.__init__"]
    N8["chessvision/model.py::build_model"]
    N9["chessvision/model.py::SquareNet.__init__"]
    N10["chessvision/train.py::train"]
    N11["chessvision/train.py::resolve_squares_dirs"]
    N12["chessvision/train.py::_load_split_dataset"]
    N13["chessvision/train.py::_expand_path"]
    N14["chessvision/train.py::_build_loss"]
    N15["chessvision/train.py::_build_optimizer"]
    N16["chessvision/train.py::_build_scheduler"]
    N17["chessvision/model.py::count_parameters"]
    N18["chessvision/train.py::_augment_batch"]
    N19["chessvision/train.py::_square_name"]
    N20["chessvision/train.py::main"]
    N21["experiments/sequence_eval.py::sequence_move_accuracy"]
    N22["tests/test_auto_rollback.py::_make_state"]
    N23["tests/test_decoder_and_tracker.py::test_decoder_normal_move"]
    N24["tests/test_decoder_and_tracker.py::test_decoder_capture"]
    N25["tests/test_decoder_and_tracker.py::test_decoder_castling_both_sides"]
    N26["tests/test_decoder_and_tracker.py::test_decoder_en_passant"]
    N27["tests/test_decoder_and_tracker.py::test_decoder_pawn_promotion_defaults_to_queen_and_allows_override"]
    N28["tests/test_decoder_and_tracker.py::test_decoder_no_change"]
    N29["tests/test_decoder_and_tracker.py::test_decoder_moderate_noise_still_decodes_move"]
    N30["tests/test_decoder_and_tracker.py::test_tracker_unchanged_and_partial_reclassification"]
    N31["tests/test_decoder_and_tracker.py::test_tracker_hand_occlusion_blocks_classification"]
    N32["tests/test_decoder_and_tracker.py::test_tracker_uses_public_orient_board"]
    N33["tests/test_decoder_and_tracker.py::test_tracker_float_normalization_matches_squares"]
    N34["tests/test_decoder_sequence.py::test_decode_sequence_selects_two_ply_without_mutating_board"]
    N35["tests/test_decoder_sequence.py::test_decode_sequence_selects_one_ply_when_single_move_occurred"]
    N36["tests/test_decoder_sequence.py::test_decode_populates_moves_field"]
    N37["tests/test_live.py::test_live_pipeline_changed_squares_only_and_controls"]
    N38["tests/test_live.py::test_live_pipeline_status_reporting_hand_and_uncertain"]
    N39["tests/test_live.py::test_render_display_and_keyboard_controls"]
    N40["tests/test_live.py::test_key_m_non_blocking_and_eof_handling"]
    N41["tests/test_model_and_train.py::test_trainer_losses_and_metrics_schema"]
    N42["tests/test_model_and_train.py::test_trainer_init_from_finetune_with_freeze"]
    N43["tests/test_promotion_disambiguation.py::_make_live_with_fake_cnn"]
    N44["tests/test_resync_regression.py::_make_pipeline"]
    N45["tests/test_tracker_recovery.py::test_tracker_recovers_two_moves_after_hand_occlusion"]
    N46["tests/test_tracker_recovery.py::test_tracker_global_lighting_change_recovers_as_no_change"]
    N47["tests/test_tracker_recovery.py::test_tracker_nonsense_image_recovers_as_lost_and_unsticks"]
    N48["tests/test_tracker_recovery.py::test_full_scan_on_activity_catches_low_contrast_black_move"]
    N49["tests/test_train.py::test_train_aligns_with_make_squares_nhwc_contract"]
    N50["tests/test_train_nan.py::test_nan_loss_raises_after_20_consecutive_bad_batches"]
    N51["tests/test_train_nan.py::test_nan_loss_raises_when_first_epoch_exceeds_5_percent"]
    N52["tests/test_train_nan.py::test_nan_loss_skips_isolated_bad_batch_and_completes"]
    N53["tests/test_train_nan.py::test_grad_clip_applied_when_positive"]
    N54["tests/test_train_nan.py::test_non_finite_val_loss_treated_as_no_improvement_with_warning"]
    N55["tests/test_train_scheduler.py::test_default_scheduler_and_weight_decay"]
    N56["tests/test_train_scheduler.py::test_cosine_scheduler_without_warmup"]
    N57["tests/test_train_scheduler.py::test_linear_warmup_then_cosine"]
    N58["tools/adapters.py::load_chessred"]
    N59["tools/adapters.py::ChessReDSample.__init__"]
    N60["tools/make_squares.py::main"]
    N61["tools/preview_warp.py::generate_previews"]
    N0 --> N1
    N1 --> N2
    N3 --> N4
    N3 --> N5
    N3 --> N6
    N3 --> N0
    N5 --> N4
    N5 --> N7
    N8 --> N9
    N10 --> N11
    N10 --> N12
    N10 --> N13
    N10 --> N14
    N10 --> N15
    N10 --> N16
    N10 --> N17
    N10 --> N18
    N10 --> N19
    N20 --> N10
    N21 --> N4
    N22 --> N4
    N23 --> N4
    N24 --> N4
    N25 --> N4
    N26 --> N4
    N27 --> N4
    N28 --> N4
    N29 --> N4
    N30 --> N4
    N31 --> N4
    N32 --> N4
    N33 --> N4
    N34 --> N4
    N35 --> N4
    N36 --> N4
    N37 --> N4
    N38 --> N4
    N39 --> N4
    N40 --> N4
    N41 --> N10
    N42 --> N10
    N43 --> N4
    N44 --> N7
    N44 --> N4
    N45 --> N4
    N46 --> N4
    N47 --> N4
    N48 --> N4
    N49 --> N10
    N50 --> N10
    N51 --> N10
    N52 --> N10
    N53 --> N10
    N54 --> N10
    N55 --> N10
    N56 --> N10
    N57 --> N10
    N58 --> N59
    N60 --> N58
    N61 --> N58
    NOTE["Ghi chú: Đã cắt bớt, chỉ hiển thị 60/1199 cạnh liên quan nhất"]
```

## 6. Bản đồ test
- Sửa `chessvision/__init__.py` -> chạy: `tests/test_package_api.py`
- Sửa `chessvision/analysis.py` -> chạy: `tests/test_analysis.py`, `tests/test_analysis_position.py`, `tests/test_app_state.py`
- Sửa `chessvision/app.py` -> chạy: `tests/test_app_smoke.py`
- Sửa `chessvision/app_state.py` -> chạy: `tests/test_app_smoke.py`, `tests/test_app_state.py`, `tests/test_auto_rollback.py`, `tests/test_promotion_disambiguation.py`, `tests/test_resync_regression.py`
- Sửa `chessvision/board_view.py` -> chạy: `tests/test_app_smoke.py`, `tests/test_board_view.py`
- Sửa `chessvision/board_warp.py` -> chạy: `tests/test_app_smoke.py`, `tests/test_app_state.py`, `tests/test_auto_board_and_gui_finetune.py`, `tests/test_auto_rollback.py`, `tests/test_board_warp.py`, `tests/test_capture_game.py`, `tests/test_live.py`, `tests/test_promotion_disambiguation.py`
- Sửa `chessvision/camera_utils.py` -> chạy: `tests/test_camera_utils.py`
- Sửa `chessvision/chatbot.py` -> chạy: `tests/test_chatbot.py`
- Sửa `chessvision/decoder.py` -> chạy: `tests/test_app_state.py`, `tests/test_auto_rollback.py`, `tests/test_decoder_and_tracker.py`, `tests/test_decoder_sequence.py`, `tests/test_live.py`, `tests/test_promotion_disambiguation.py`, `tests/test_resync.py`, `tests/test_resync_regression.py`
- Sửa `chessvision/gui_finetune.py` -> chạy: `tests/test_auto_board_and_gui_finetune.py`
- Sửa `chessvision/live.py` -> chạy: `tests/test_app_smoke.py`, `tests/test_app_state.py`, `tests/test_auto_board_and_gui_finetune.py`, `tests/test_auto_rollback.py`, `tests/test_live.py`, `tests/test_promotion_disambiguation.py`, `tests/test_resync_regression.py`
- Sửa `chessvision/model.py` -> chạy: `tests/test_app_smoke.py`, `tests/test_auto_board_and_gui_finetune.py`, `tests/test_auto_rollback.py`, `tests/test_eval_checkpoint.py`, `tests/test_live.py`, `tests/test_model.py`, `tests/test_model_and_train.py`, `tests/test_promotion_disambiguation.py`
- Sửa `chessvision/move_facts.py` -> chạy: `tests/test_move_facts.py`
- Sửa `chessvision/paths.py` -> chạy: `tests/test_app_smoke.py`, `tests/test_paths.py`
- Sửa `chessvision/resync.py` -> chạy: `tests/test_resync.py`
- Sửa `chessvision/squares.py` -> chạy: `tests/test_decoder_and_tracker.py`, `tests/test_squares.py`
- Sửa `chessvision/tracker.py` -> chạy: `tests/test_app_state.py`, `tests/test_auto_rollback.py`, `tests/test_capture_game.py`, `tests/test_decoder_and_tracker.py`, `tests/test_live.py`, `tests/test_promotion_disambiguation.py`, `tests/test_resync_regression.py`, `tests/test_tracker_recovery.py`
- Sửa `chessvision/train.py` -> chạy: `tests/test_make_squares.py`, `tests/test_model_and_train.py`, `tests/test_train.py`, `tests/test_train_augment.py`, `tests/test_train_nan.py`, `tests/test_train_scheduler.py`
- Sửa `experiments/compare.py` -> chạy: `tests/test_compare.py`, `tests/test_experiments.py`
- Sửa `experiments/eval_checkpoint.py` -> chạy: `tests/test_eval_checkpoint.py`
- Sửa `experiments/run_experiment.py` -> chạy: `tests/test_experiments.py`, `tests/test_run_experiment.py`
- Sửa `experiments/sequence_eval.py` -> chạy: `tests/test_sequence_eval.py`
- Sửa `tools/adapters.py` -> chạy: `tests/test_adapters.py`, `tests/test_make_squares.py`, `tests/test_preview_warp.py`, `tests/test_train.py`
- Sửa `tools/capture_game.py` -> chạy: `tests/test_capture_game.py`
- Sửa `tools/make_squares.py` -> chạy: `tests/test_capture_game.py`, `tests/test_make_squares.py`, `tests/test_train.py`
- Sửa `tools/preview_warp.py` -> chạy: `tests/test_preview_warp.py`

## 7. Sổ tay bug
_Chưa ghi nhận hồ sơ sửa lỗi nào trong `.agent_learn/bugs/`._

## 8. Thẻ task
- **Implement board warp, square slicing, and SquareNet** [`completed`] | provider: `unknown` | vòng sửa: `0` | files: `AI/lib/python3.14/site-packages/pip/_vendor/urllib3/util/request.py`, `AI/lib/python3.14/site-packages/pip/_vendor/urllib3/util/response.py`, `AI/lib/python3.14/site-packages/pip/_vendor/urllib3/util/retry.py`, `AI/lib/python3.14/site-packages/pip/_vendor/urllib3/util/ssl_.py`, `AI/lib/python3.14/site-packages/pip/_vendor/urllib3/util/ssl_match_hostname.py`, `AI/lib/python3.14/site-packages/pip/_vendor/urllib3/util/ssltransport.py`
- **Build dataset adapters, memmap generator, and YAML trainer** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `1` | files: `configs/default.yaml`, `tests/test_data_and_train.py`, `tools/data_and_train.py`
- **Implement legal-move decoder and board stability tracker** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `1` | files: `chessvision/game.py`, `tests/test_game.py`
- **Implement live camera tracker and Stockfish PGN analysis** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `chessvision/pipeline.py`, `tests/test_pipeline.py`
- **Add experiment runner and data/training tests** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `experiments/runner.py`, `tests/test_tools_and_experiments.py`
- **Export package API and write usage documentation** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `chessvision/__init__.py`, `docs/USAGE.md`
- **Implement ChessReD adapter in tools/adapters.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `tools/adapters.py`
- **Add ChessReD adapter tests in tests/test_adapters.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `1` | files: `tests/test_adapters.py`
- **Implement perspective warp and calibration in board_warp.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `1` | files: `chessvision/board_warp.py`, `tests/test_board_warp.py`
- **Implement 64-square slicing and tensor output in squares.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `1` | files: `chessvision/squares.py`, `tests/test_squares.py`
- **Add synthetic chessboard tests for board_warp and squares** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `tests/test_board_warp.py`, `tests/test_squares.py`
- **Implement memmap square dataset builder in tools/make_squares.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `tests/test_make_squares.py`, `tools/make_squares.py`
- **Align training loader with uint8 square layout contract** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `chessvision/train.py`, `tests/test_train.py`
- **Add small-dataset pytest suite in tests/test_make_squares.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `tests/test_make_squares.py`
- **Implement configurable SquareNet in chessvision/model.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `chessvision/model.py`, `tests/test_model.py`
- **Implement YAML trainer and metrics export in chessvision/train.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `chessvision/train.py`, `tests/test_train.py`
- **Add CPU-only model and training tests in tests/test_model_and_train.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `tests/test_model_and_train.py`
- **Implement MoveDecoder in chessvision/decoder.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `chessvision/decoder.py`
- **Implement stability and change tracker in chessvision/tracker.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `1` | files: `chessvision/tracker.py`
- **Add decoder and tracker pytest suite in tests/test_decoder_and_tracker.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `tests/test_decoder_and_tracker.py`
- **Implement live pipeline core and camera/model handling in chessvision/live.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `chessvision/live.py`, `tests/test_live.py`
- **Add OpenCV live display and keyboard controls in chessvision/live.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `chessvision/live.py`, `tests/test_live.py`
- **Add headless pytest suite for live pipeline in tests/test_live.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `tests/test_live.py`
- **Implement Stockfish PGN analyzer in chessvision/analysis.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `chessvision/analysis.py`, `configs/analysis.yaml`
- **Add mock-engine PGN analysis tests in tests/test_analysis.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `tests/test_analysis.py`
- **Implement YAML experiment runner in experiments/run_experiment.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `experiments/run_experiment.py`, `tests/test_run_experiment.py`
- **Implement experiment comparison and Markdown report in experiments/compare.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `experiments/compare.py`, `tests/test_compare.py`
- **Add CPU-only experiment aggregation tests in tests/test_experiments.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `tests/test_experiments.py`
- **Audit module imports and data contracts** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `reports/integration_audit.md`
- **Run CPU-only pytest suite and triage failures** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `reports/test_results.md`
- **Fix verified integration bugs in source modules** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `chessvision/__init__.py`, `chessvision/analysis.py`, `chessvision/board_warp.py`, `chessvision/live.py`, `chessvision/squares.py`, `chessvision/tracker.py`
- **Generate final integration verification report** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `reports/integration_report.md`
- **Audit architecture, AGENTS.md alignment, and documentation** [`cancelled`] | provider: `unknown` | vòng sửa: `0` | files: _(không ghi)_
- **Verify test suite, end-to-end pipelines, and live-mode controls** [`cancelled`] | provider: `unknown` | vòng sửa: `0` | files: _(không ghi)_
- **Benchmark inference latency and per-frame pipeline performance** [`cancelled`] | provider: `unknown` | vòng sửa: `0` | files: _(không ghi)_
- **Write FINAL_AUDIT.md with status ratings and final verdict** [`cancelled`] | provider: `unknown` | vòng sửa: `0` | files: `FINAL_AUDIT.md`
- **Add package API tests in tests/test_package_api.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `tests/test_package_api.py`
- **Update checkpoint, config, and path handling in chessvision/train.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `chessvision/train.py`, `tests/test_train.py`
- **Add batch affine augmentation in chessvision/train.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `chessvision/train.py`, `tests/test_train_augment.py`
- **Normalize float images and deprecate corner_order in chessvision/squares.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `chessvision/squares.py`, `tests/test_squares.py`
- **Align orient_board and float normalization in chessvision/tracker.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `1` | files: `chessvision/tracker.py`, `tests/test_decoder_and_tracker.py`
- **Update checkpoint loading, camera warnings, and key m in chessvision/live.py** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `1` | files: `chessvision/live.py`, `tests/test_live.py`
- **Add move_index parsing to ChessReDSample** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `tests/test_adapters.py`, `tools/adapters.py`
- **Extend make_squares metadata and CLI overrides** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `tests/test_make_squares.py`, `tools/make_squares.py`
- **Implement sequence_move_accuracy evaluation and tests** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `experiments/sequence_eval.py`, `tests/test_sequence_eval.py`
- **Integrate sequence and test metrics into run_experiment** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `experiments/run_experiment.py`, `tests/test_run_experiment.py`
- **Add warp preview generator and tests** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `tests/test_preview_warp.py`, `tools/preview_warp.py`
- **Implement game capture tool and mock-frame tests** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `tests/test_capture_game.py`, `tools/capture_game.py`
- **Add pretrained option to model and tests** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `chessvision/model.py`, `tests/test_model.py`
- **Create member_a and member_b experiment configs** [`completed`] | provider: `antigravity:gemini` | vòng sửa: `0` | files: `configs/member_a.yaml`, `configs/member_b.yaml`

## 9. Giải thích "vì sao" & câu hỏi tự kiểm tra
_Không có giải thích bổ sung từ LLM ở lần chạy này._

## 10. Giới hạn đã biết
- **Bản chất phân tích tĩnh**: Báo cáo này được dựng hoàn toàn bằng phân tích tĩnh (AST & `tokenize`), **không thực thi code** nên có thể thiếu các lời gọi động (`getattr`, callback truyền qua tham số, decorator sinh hàm lúc chạy, monkey-patch hoặc dynamic dispatch).
- **Số lời gọi chưa phân giải được (`unresolved`)**: `5743` (bao gồm hàm builtin/thư viện ngoài, callback và lời gọi động).
- **Danh sách lỗi ghi nhận khi quét (`0`)**:
  - _(Không có lỗi đọc/phân tích file nào)_
