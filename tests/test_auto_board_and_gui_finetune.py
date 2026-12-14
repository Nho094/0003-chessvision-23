"""Kiểm thử CPU-only cho OpenCV auto_detect_board và pipeline Fine-tune GUI."""

from __future__ import annotations

from pathlib import Path

import chess
import cv2
import numpy as np

from chessvision.board_warp import auto_detect_board
from chessvision.gui_finetune import board_states_from_fen, finetune_from_captured_boards
from chessvision.live import load_model_checkpoint
from chessvision.model import build_model


def _make_perspective_chessboard_frame() -> tuple[np.ndarray, np.ndarray]:
    """Tạo ảnh bàn cờ 8x8 tổng hợp trên nền bàn tối, bị biến dạng phối cảnh."""
    board_flat = np.zeros((400, 400, 3), dtype=np.uint8)
    cell = 50
    for r in range(8):
        for c in range(8):
            color = (235, 235, 235) if (r + c) % 2 == 0 else (55, 95, 55)
            board_flat[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = color
            # Vẽ quân Đen ở 2 hàng trên (0, 1) và quân Trắng ở 2 hàng dưới (6, 7)
            cx = c * cell + cell // 2
            cy = r * cell + cell // 2
            if r in (0, 1):
                cv2.circle(board_flat, (cx, cy), 14, (20, 20, 20), -1)
            elif r in (6, 7):
                cv2.circle(board_flat, (cx, cy), 14, (250, 250, 250), -1)

    canvas = np.full((520, 680, 3), 25, dtype=np.uint8)
    src = np.array([[0, 0], [399, 0], [399, 399], [0, 399]], dtype=np.float32)
    true_dst = np.array([[150, 70], [520, 85], [575, 450], [105, 440]], dtype=np.float32)
    h_mat = cv2.getPerspectiveTransform(src, true_dst)
    warped_into_scene = cv2.warpPerspective(board_flat, h_mat, (680, 520))
    mask = cv2.warpPerspective(np.full((400, 400), 255, dtype=np.uint8), h_mat, (680, 520))
    canvas[mask > 0] = warped_into_scene[mask > 0]
    return canvas, true_dst


def test_auto_detect_board_finds_perspective_corners() -> None:
    """auto_detect_board tự động tìm lại 4 góc ngoài của bàn cờ trên ảnh phối cảnh."""
    frame, true_corners = _make_perspective_chessboard_frame()
    cal = auto_detect_board(frame)
    assert cal is not None
    assert cal.corners.shape == (4, 2)
    # Sai số trung bình mỗi góc nhỏ hơn 12px trên khung 680x520
    dists = np.linalg.norm(cal.corners - true_corners, axis=1)
    assert float(dists.mean()) < 12.0

    # Khung đen hoàn toàn -> trả về None an toàn
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    assert auto_detect_board(blank) is None


def test_gui_finetune_saves_reloadable_checkpoint(tmp_path: Path) -> None:
    """finetune_from_captured_boards huấn luyện nhanh trên CPU và xuất model.pt nạp lại được."""
    base_model = build_model({"backbone": "small_cnn", "activation": "relu"})
    board_img_1 = np.random.default_rng(0).integers(0, 255, size=(512, 512, 3), dtype=np.uint8)
    board_img_2 = np.random.default_rng(1).integers(0, 255, size=(512, 512, 3), dtype=np.uint8)

    b2 = chess.Board()
    b2.push_uci("e2e4")

    samples = [
        (board_img_1, chess.STARTING_FEN),
        (board_img_2, b2.fen()),
        (board_img_1, "empty"),
    ]
    assert int(board_states_from_fen("empty").sum()) == 0

    progress_steps: list[int] = []
    out_ckpt = tmp_path / "custom_board" / "model.pt"
    report = finetune_from_captured_boards(
        base_model=base_model,
        samples=samples,
        out_checkpoint=out_ckpt,
        epochs=2,
        batch_size=64,
        device="cpu",
        progress_cb=lambda ep, _tot, _tr, _va: progress_steps.append(ep),
    )

    assert out_ckpt.is_file()
    assert report["num_boards"] == 3
    assert report["num_squares"] == 192
    assert progress_steps == [1, 2]

    reloaded = load_model_checkpoint(out_ckpt, device="cpu")
    assert reloaded is not None
    assert reloaded.backbone_name == "small_cnn"

    # Kiểm tra cả với mobilenet_v3_small để đảm bảo model_config trích xuất đúng kiến trúc
    mobilenet = build_model({"backbone": "mobilenet_v3_small", "activation": "gelu"})
    out_mb = tmp_path / "custom_board" / "mb.pt"
    finetune_from_captured_boards(
        base_model=mobilenet,
        samples=samples,
        out_checkpoint=out_mb,
        epochs=1,
        batch_size=64,
        device="cpu",
    )
    reloaded_mb = load_model_checkpoint(out_mb, device="cpu")
    assert reloaded_mb.backbone_name == "mobilenet_v3_small"
    assert reloaded_mb.activation_name == "gelu"
