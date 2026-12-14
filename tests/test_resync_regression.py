"""Kiểm thử hồi quy resync với ảnh bàn cờ tổng hợp OpenCV (cv2)."""

from __future__ import annotations

from pathlib import Path

import chess
import cv2
import numpy as np
import torch

from chessvision.app_state import AppState
from chessvision.board_warp import BoardCalibration
from chessvision.decoder import MoveDecoder
from chessvision.live import LivePipeline
from chessvision.model import build_model
from chessvision.resync import ResyncResult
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
    """Máy nhận nhầm Bg5 thay vì Bxh6; khi ảnh cv2 ổn định sau Bxh6 gxh6 Qxh6 thì tự lùi và đồng bộ."""
    state = _make_state(tmp_path, _BXH6_START_FEN)
    try:
        base = chess.Board(_BXH6_START_FEN)
        state.tick(_render_board_bgr(base))

        # Máy chốt nhầm Bg5 thay vì Bxh6
        wrong = base.copy()
        wrong.push_san("Bg5")
        state.tick(_render_board_bgr(wrong))
        assert [m.san for m in state.snapshot().moves] == ["Bg5"]

        # Trên bàn cờ thật thực tế là chuỗi ăn quân liên tiếp Bxh6 gxh6 Qxh6
        real = base.copy()
        for san in ("Bxh6", "gxh6", "Qxh6"):
            real.push_san(san)

        frame_real = _render_board_bgr(real)
        for _ in range(3):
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
        for _ in range(3):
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
    real_sans = ("Be7", "O-O", "d6")
    for san in real_sans:
        real.push_san(san)

    res = pipe.force_resync(_render_board_bgr(real), max_back=3, max_plies=3)

    assert isinstance(res, ResyncResult)
    assert res.back_steps == 3
    assert len(res.moves) == 3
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

    # Đưa 1 khung hình để cập nhật tracker.last_probs (chưa đủ 2 khung cho auto-resync)
    pipe.process_frame(_render_board_bgr(real))
    assert pipe.board.fen() != real.fen()

    res = pipe.force_resync(max_back=3, max_plies=3)

    assert isinstance(res, ResyncResult)
    assert res.back_steps == 2
    assert len(res.moves) == 3
    assert pipe.board.fen() == real.fen()
    assert pipe.status == "ok"
