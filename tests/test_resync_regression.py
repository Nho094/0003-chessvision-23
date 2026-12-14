"""Kiểm thử hồi quy resync với ảnh bàn cờ tổng hợp OpenCV (cv2)."""

from __future__ import annotations

from pathlib import Path

import chess
import cv2
import numpy as np
import pytest
import torch

import chessvision.live as live_mod
from chessvision.app_state import AppState
from chessvision.board_warp import BoardCalibration
from chessvision.decoder import MoveDecoder
from chessvision.live import LivePipeline
from chessvision.model import build_model
from chessvision.tracker import FrameTracker

_BXH6_START_FEN = "r1bq1rk1/pp2ppp1/2np3n/8/4P3/2N1BN2/PPPQ1PPP/R3KB1R w KQ - 0 1"


def _render_board_bgr(board: chess.Board, size: int = 512) -> np.ndarray:
    """Vẽ ảnh bàn cờ BGR tổng hợp bằng cv2 để mô phỏng khung hình camera đã hiệu chuẩn."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    cell = size // 8
    for sq in chess.SQUARES:
        f_idx = chess.square_file(sq)
        r_idx = chess.square_rank(sq)
        x0, y0 = f_idx * cell, (7 - r_idx) * cell
        bg = 120 if (f_idx + r_idx) % 2 == 0 else 135
        cv2.rectangle(img, (x0, y0), (x0 + cell - 1, y0 + cell - 1), (bg, bg, bg), thickness=-1)
        piece = board.piece_at(sq)
        if piece is not None:
            c = 245 if piece.color == chess.WHITE else 15
            cv2.circle(
                img,
                (x0 + cell // 2, y0 + cell // 2),
                int(cell * 0.35),
                (c, c, c),
                thickness=-1,
            )
    return img


def _fake_classify(batch: torch.Tensor) -> np.ndarray:
    """Bộ phân loại giả dựa trên độ sáng tâm ô (trắng/đen/trống)."""
    arr = batch.detach().cpu().numpy()
    h, w = arr.shape[2], arr.shape[3]
    means = arr[:, :, h // 2 - 4 : h // 2 + 4, w // 2 - 4 : w // 2 + 4].mean(axis=(1, 2, 3))
    out = np.full((len(means), 3), 0.01, dtype=np.float32)
    for idx, val in enumerate(means):
        if val > 0.80:
            out[idx] = (0.01, 0.98, 0.01)
        elif val < 0.20:
            out[idx] = (0.01, 0.01, 0.98)
        else:
            out[idx] = (0.98, 0.01, 0.01)
    return out


def _make_pipeline(start_fen: str) -> LivePipeline:
    model = build_model({"backbone": "small_cnn", "activation": "relu"})
    cal = BoardCalibration(
        corners=np.array([[0, 0], [511, 0], [511, 511], [0, 511]], dtype=np.float32),
        size=512,
    )
    tracker = FrameTracker(stable_frames=1, settle_frames=6, full_scan_on_activity=True)
    pipe = LivePipeline(
        model=model,
        calibration=cal,
        decoder=MoveDecoder(margin_threshold=1.5),
        tracker=tracker,
        start_fen=start_fen,
    )
    pipe._classify_fn = _fake_classify
    return pipe


def _make_state(tmp_path: Path, start_fen: str) -> AppState:
    return AppState(_make_pipeline(start_fen), games_dir=tmp_path / "games", enable_suggestions=False)


def test_bxh6_gxh6_qxh6_misrecognition_auto_resync(tmp_path: Path) -> None:
    """Máy nhận nhầm Re8 thay vì gxh6 trong chuỗi Bxh6 gxh6 Qxh6 -> tự lùi và đồng bộ đúng."""
    state = _make_state(tmp_path, _BXH6_START_FEN)
    try:
        base = chess.Board(_BXH6_START_FEN)
        state.tick(_render_board_bgr(base))

        # Máy nhận đúng Bxh6 nhưng chốt nhầm Re8 thay vì gxh6
        wrong = base.copy()
        wrong.push_san("Bxh6")
        state.tick(_render_board_bgr(wrong))
        wrong.push_san("Re8")
        state.tick(_render_board_bgr(wrong))
        assert [m.san for m in state.snapshot().moves] == ["Bxh6", "Re8"]

        # Trên bàn cờ thật thực tế là chuỗi ăn quân liên tiếp Bxh6 gxh6 Qxh6
        real = base.copy()
        for san in ("Bxh6", "gxh6", "Qxh6"):
            real.push_san(san)

        frame_real = _render_board_bgr(real)
        for _ in range(4):
            state.tick(frame_real)

        snap = state.snapshot()
        assert [m.san for m in snap.moves] == ["Bxh6", "gxh6", "Qxh6"]
        assert snap.fen == real.fen()
        assert snap.warning is None
    finally:
        state.close()


def test_bxh6_gxh6_qxh6_missed_captures_auto_resync(tmp_path: Path) -> None:
    """Bỏ lỡ toàn bộ chuỗi 3 ply Bxh6 gxh6 Qxh6 -> tự động đồng bộ lại khi bàn cờ ổn định."""
    state = _make_state(tmp_path, _BXH6_START_FEN)
    try:
        base = chess.Board(_BXH6_START_FEN)
        state.tick(_render_board_bgr(base))

        real = base.copy()
        for san in ("Bxh6", "gxh6", "Qxh6"):
            real.push_san(san)

        frame_real = _render_board_bgr(real)
        for _ in range(5):
            state.tick(frame_real)

        snap = state.snapshot()
        assert [m.san for m in snap.moves] == ["Bxh6", "gxh6", "Qxh6"]
        assert snap.fen == real.fen()
        assert snap.warning is None
    finally:
        state.close()


def test_six_ply_drift_force_resync_with_cv2_frame() -> None:
    """Lệch 6 ply (3 nước sai trên pipeline + 3 nước thật trên bàn) -> force_resync(frame_bgr) phục hồi."""
    base = chess.Board()
    for san in ("e4", "e5", "Nf3", "Nc6", "Bc4"):
        base.push_san(san)

    pipe = _make_pipeline(base.fen())
    pipe.process_frame(_render_board_bgr(base))

    # Pipeline ghi nhận sai 3 ply liên tiếp
    for san in ("Nf6", "d3", "Bc5"):
        pipe.push_uci(pipe.board.parse_san(san).uci())

    # Trên bàn cờ thật đi 3 ply khác (tổng khoảng cách lệch = 6 ply)
    real = base.copy()
    for san in ("Be7", "O-O", "d6"):
        real.push_san(san)

    changed = pipe.force_resync(_render_board_bgr(real))

    assert changed is True
    assert pipe.board.fen() == real.fen()
    assert pipe.status == "ok"


def test_five_ply_drift_force_resync_from_cached_probs() -> None:
    """Lệch 5 ply (2 nước sai + 3 nước thật) -> force_resync() dùng xác suất đã cache để phục hồi."""
    base = chess.Board()
    for san in ("d4", "d5", "c4", "e6"):
        base.push_san(san)

    pipe = _make_pipeline(base.fen())
    pipe.process_frame(_render_board_bgr(base))

    # Pipeline ghi nhận sai 2 ply
    for san in ("Nc3", "Nf6"):
        pipe.push_uci(pipe.board.parse_san(san).uci())

    # Trên bàn cờ thật đi 3 ply khác (tổng khoảng cách lệch = 5 ply)
    real = base.copy()
    for san in ("Nf3", "c5", "e3"):
        real.push_san(san)

    # Đưa 1 khung hình để cập nhật tracker.last_probs (chưa đủ 3 khung cho auto-resync)
    pipe.process_frame(_render_board_bgr(real))
    assert pipe.board.fen() != real.fen()

    changed = pipe.force_resync()

    assert changed is True
    assert pipe.board.fen() == real.fen()
    assert pipe.status == "ok"


def test_auto_resync_throttling_streak_and_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    """Auto-resync chỉ chạy khi _mismatch_streak >= 3 và cách lần chạy trước >= 0.5 s."""
    now = [10.0]
    monkeypatch.setattr(live_mod.time, "perf_counter", lambda: now[0])

    base = chess.Board()
    for san in ("d4", "d5", "c4", "e6"):
        base.push_san(san)

    pipe = _make_pipeline(base.fen())
    pipe.process_frame(_render_board_bgr(base), timestamp=now[0])

    for san in ("Nc3", "Nf6"):
        pipe.push_uci(pipe.board.parse_san(san).uci())

    real = base.copy()
    for san in ("Nf3", "c5", "e3"):
        real.push_san(san)
    frame_real = _render_board_bgr(real)

    # Khung 1 và 2: streak < 3 -> chưa resync
    now[0] = 10.1
    pipe.process_frame(frame_real, timestamp=now[0])
    assert pipe._mismatch_streak == 1
    assert pipe.board.fen() != real.fen()

    now[0] = 10.2
    pipe.process_frame(frame_real, timestamp=now[0])
    assert pipe._mismatch_streak == 2
    assert pipe.board.fen() != real.fen()

    # Khung 3: streak == 3 nhưng chưa đủ 0.5 s kể từ _last_resync_ts -> bị chặn bởi interval
    pipe._last_resync_ts = 10.0
    now[0] = 10.3
    pipe.process_frame(frame_real, timestamp=now[0])
    assert pipe._mismatch_streak == 3
    assert pipe.board.fen() != real.fen()

    # Khung 4: đủ >= 0.5 s -> resync chạy và phục hồi đúng thế cờ
    now[0] = 10.6
    pipe.process_frame(frame_real, timestamp=now[0])
    assert pipe.board.fen() == real.fen()
    assert pipe._mismatch_streak == 0


def test_resync_no_change_on_already_correct_board() -> None:
    """Thế cờ đã khớp ảnh -> force_resync trả False và lịch sử không đổi."""
    base = chess.Board()
    for san in ("e4", "e5", "Nf3"):
        base.push_san(san)

    pipe = _make_pipeline(chess.STARTING_FEN)
    for mv in base.move_stack:
        pipe.push_uci(mv.uci())

    frame_ok = _render_board_bgr(base)
    prev_fen = pipe.board.fen()
    prev_stack = list(pipe.board.move_stack)

    assert pipe.force_resync(frame_ok) is False
    assert pipe.board.fen() == prev_fen
    assert list(pipe.board.move_stack) == prev_stack

    pipe.process_frame(frame_ok)
    assert pipe.board.fen() == prev_fen
    assert list(pipe.board.move_stack) == prev_stack
    assert pipe._mismatch_streak == 0


def test_resync_no_change_on_near_uniform_probabilities() -> None:
    """Xác suất gần đều -> force_resync và process_frame đều không làm đổi bàn cờ."""
    base = chess.Board()
    for san in ("e4", "e5"):
        base.push_san(san)

    pipe = _make_pipeline(chess.STARTING_FEN)
    for mv in base.move_stack:
        pipe.push_uci(mv.uci())

    def _near_uniform(batch: torch.Tensor) -> np.ndarray:
        n = batch.shape[0]
        return np.tile(np.array([[0.34, 0.33, 0.33]], dtype=np.float32), (n, 1))

    pipe._classify_fn = _near_uniform
    frame = _render_board_bgr(base)
    prev_fen = pipe.board.fen()
    prev_stack = list(pipe.board.move_stack)

    assert pipe.force_resync(frame) is False
    assert pipe.board.fen() == prev_fen
    assert list(pipe.board.move_stack) == prev_stack

    for _ in range(4):
        pipe.process_frame(frame)
    assert pipe.board.fen() == prev_fen
    assert list(pipe.board.move_stack) == prev_stack
