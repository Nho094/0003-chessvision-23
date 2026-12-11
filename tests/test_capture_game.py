"""Kiểm thử CPU nhanh cho tools/capture_game.py bằng khung hình tổng hợp."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import cv2
import numpy as np
import pytest

from chessvision.board_warp import BoardCalibration
from chessvision.tracker import FrameTracker
from tools.capture_game import CaptureSession, parse_args, parse_move
from tools.make_squares import load_own_samples


def _make_board_frame(color: tuple[int, int, int] = (180, 180, 180), size: int = 256) -> np.ndarray:
    """Tạo khung hình tổng hợp vẽ bàn cờ đơn giản bằng cv2."""
    frame = np.full((size, size, 3), color, dtype=np.uint8)
    step = size // 8
    for r in range(8):
        for c in range(8):
            if (r + c) % 2 == 1:
                cv2.rectangle(
                    frame,
                    (c * step, r * step),
                    ((c + 1) * step - 1, (r + 1) * step - 1),
                    (60, 60, 60),
                    -1,
                )
    return frame


def _make_calibration(size: int = 256) -> BoardCalibration:
    corners = np.array(
        [[0.0, 0.0], [size - 1.0, 0.0], [size - 1.0, size - 1.0], [0.0, size - 1.0]],
        dtype=np.float32,
    )
    return BoardCalibration(corners=corners, size=size)


def test_parse_move_supports_uci_and_san() -> None:
    board = chess.Board()
    m1 = parse_move(board, "e2e4")
    assert m1 == chess.Move.from_uci("e2e4")
    board.push(m1)

    m2 = parse_move(board, "c5")
    assert m2 == chess.Move.from_uci("c7c5")
    board.push(m2)

    m3 = parse_move(board, "Nf3")
    assert m3 == chess.Move.from_uci("g1f3")

    with pytest.raises(ValueError):
        parse_move(board, "")
    with pytest.raises(ValueError):
        parse_move(board, "e2e5")


def test_capture_session_stability_moves_and_load_own_samples(tmp_path: Path) -> None:
    cal = _make_calibration(256)
    tracker = FrameTracker(stable_frames=2, noise_threshold=0.0)
    session = CaptureSession(tmp_path, cal, game_id=7, tracker=tracker)

    assert session.split == "train"
    assert session.move_index == 0

    frame0 = _make_board_frame()
    # Khung đầu chưa đủ stable_frames=2 -> không lưu được
    res1 = session.process_frame(frame0)
    assert not res1.stable
    assert session.capture_stable_frame() is None

    # Khung giống hệt lần 2 -> ổn định và lưu được vào images/
    res2 = session.process_frame(frame0)
    assert res2.stable
    sample0 = session.capture_stable_frame()
    assert sample0 is not None
    assert sample0["image_id"] == 1
    assert sample0["game_id"] == 7
    assert sample0["split"] == "train"
    assert sample0["move_index"] == 0
    assert sample0["fen"] == chess.STARTING_FEN
    assert (tmp_path / sample0["path"]).is_file()

    # Áp dụng nước đi UCI rồi SAN
    session.apply_move("e2e4")
    assert session.move_index == 1
    frame1 = _make_board_frame()
    cv2.circle(frame1, (144, 144), 10, (255, 255, 255), -1)
    # Ổn định sau 2 khung giống nhau
    session.process_frame(frame1)
    session.process_frame(frame1)
    sample1 = session.capture_stable_frame()
    assert sample1 is not None
    assert sample1["move_index"] == 1

    session.apply_move("Nf6")
    assert session.move_index == 2
    assert session.fen.startswith("rnbqkb1r/pppppppp/5n2/8/4P3/8/PPPP1PPP/RNBQKBNR")

    # Ghi annotations.json và kiểm tra đọc lại bằng load_own_samples
    ann_path = session.save_annotations()
    raw = json.loads(ann_path.read_text(encoding="utf-8"))
    assert isinstance(raw, list)
    assert len(raw) == 2

    loaded = load_own_samples(tmp_path)
    assert len(loaded) == 2
    assert loaded[0].image_id == 1
    assert loaded[0].game_id == 7
    assert loaded[0].split == "train"
    assert loaded[0].move_index == 0
    assert loaded[0].image_path.is_file()
    assert loaded[1].move_index == 1
    assert loaded[1].fen == sample1["fen"]


def test_capture_session_rejects_hand_occluded_frame(tmp_path: Path) -> None:
    cal = _make_calibration(256)
    tracker = FrameTracker(stable_frames=1, noise_threshold=0.0)
    session = CaptureSession(tmp_path, cal, game_id=2, split="test", tracker=tracker)

    base = _make_board_frame()
    assert session.process_frame(base).stable
    assert session.capture_stable_frame() is not None

    # Vẽ mảng lớn giả lập tay che bàn cờ -> hand_detected=True, không cho lưu
    occluded = base.copy()
    cv2.rectangle(occluded, (0, 0), (200, 200), (240, 120, 80), -1)
    res = session.process_frame(occluded)
    assert res.hand_detected
    assert not session.is_stable
    assert session.capture_stable_frame() is None


def test_split_validation_and_cli_defaults(tmp_path: Path) -> None:
    cal = _make_calibration(256)
    with pytest.raises(ValueError, match="split"):
        CaptureSession(tmp_path, cal, split="val")

    args_default = parse_args(["--calibration", "cal.json", "--output-dir", "out"])
    assert args_default.split == "train"

    args_test = parse_args(
        ["--calibration", "cal.json", "--output-dir", "out", "--split", "test", "--game-id", "3"]
    )
    assert args_test.split == "test"
    assert args_test.game_id == 3
