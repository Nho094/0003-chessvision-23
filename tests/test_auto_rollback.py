"""Kiểm thử tự động hoàn tác & đính chính khi ảnh bàn cờ ổn định không khớp nước vừa chốt."""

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


def _render_board_bgr(board: chess.Board, size: int = 512) -> np.ndarray:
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
            cv2.circle(img, (x0 + cell // 2, y0 + cell // 2), int(cell * 0.35), (c, c, c), thickness=-1)
    return img


def _fake_classify(batch: torch.Tensor) -> np.ndarray:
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


def _make_state(tmp_path: Path, start_fen: str) -> AppState:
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
    return AppState(pipe, games_dir=tmp_path / "games", enable_suggestions=False)


def _advance_auto_resync(state: AppState, frame: np.ndarray, now: list[float]) -> None:
    """Đẩy đủ 5 khung ổn định và 2 lần gọi resync cách nhau >= 1.0 s."""
    for _ in range(5):
        now[0] += 0.1
        state.tick(frame)
    now[0] += 1.1
    state.tick(frame)


def test_castling_premature_king_step_auto_amends_to_castling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nhập thành: máy lỡ bắt vội Kf1 (e1f1), khi thả tay ra là O-O (e1g1) thì tự hoàn tác Kf1 -> O-O."""
    now = [10.0]
    monkeypatch.setattr(live_mod.time, "perf_counter", lambda: now[0])

    start_fen = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1"
    state = _make_state(tmp_path, start_fen)
    try:
        b_init = chess.Board(start_fen)
        state.tick(_render_board_bgr(b_init))

        # Nhịp 1: người chơi đặt Vua qua 1 ô (hoặc bóng tay làm máy chốt nhầm Kf1)
        b_wrong_king = b_init.copy()
        b_wrong_king.push_uci("e1f1")
        now[0] += 0.1
        state.tick(_render_board_bgr(b_wrong_king))
        assert [m.san for m in state.snapshot().moves] == ["Kf1"]

        # Nhịp 2: người chơi hoàn tất nhập thành O-O (Vua g1, Xe f1) và thả tay ra
        b_castled = b_init.copy()
        b_castled.push_uci("e1g1")
        frame_castled = _render_board_bgr(b_castled)
        _advance_auto_resync(state, frame_castled, now)

        snap = state.snapshot()
        assert [m.uci for m in snap.moves] == ["e1g1"]
        assert [m.san for m in snap.moves] == ["O-O"]
        assert snap.warning is None
    finally:
        state.close()


def test_phantom_or_taken_back_move_auto_undoes_to_match_camera(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Máy lỡ chốt nhầm nước đi (hoặc người chơi đi lại trên bàn thật), thả tay ra tự hoàn tác khớp ảnh."""
    now = [10.0]
    monkeypatch.setattr(live_mod.time, "perf_counter", lambda: now[0])

    state = _make_state(tmp_path, chess.STARTING_FEN)
    try:
        b_start = chess.Board()
        state.tick(_render_board_bgr(b_start))

        # Máy chốt nước e2e4
        b_e4 = b_start.copy()
        b_e4.push_uci("e2e4")
        now[0] += 0.1
        state.tick(_render_board_bgr(b_e4))
        assert [m.uci for m in state.snapshot().moves] == ["e2e4"]

        # Khi thả tay ra, trên bàn cờ thật quân tốt thực tế vẫn đang ở e2 (b_start)
        frame_start = _render_board_bgr(b_start)
        _advance_auto_resync(state, frame_start, now)

        snap = state.snapshot()
        assert snap.moves == []
        assert snap.fen == chess.STARTING_FEN
    finally:
        state.close()


def test_missed_castling_within_two_plies_auto_resyncs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sót chuỗi 2 ply (d3 và O-O) nằm trong giới hạn max_forward=2 -> tự phục hồi đúng."""
    now = [10.0]
    monkeypatch.setattr(live_mod.time, "perf_counter", lambda: now[0])

    # Thế cờ sau 5... g6
    fen_after_g6 = "r1bqkb1r/pp1ppp1p/2n2np1/2p5/2B1P3/2N2N2/PPPP1PPP/R1BQ1RK1 w kq - 0 6"
    state = _make_state(tmp_path, fen_after_g6)
    try:
        b_base = chess.Board(fen_after_g6)
        state.tick(_render_board_bgr(b_base))

        # Pipeline đã nhận 6. Ng5 Bg7, nhưng bỏ lỡ 7. d3 O-O (2 ply tiến)
        state.push_uci("f3g5")
        state.push_uci("f8g7")
        assert [m.san for m in state.snapshot().moves] == ["Ng5", "Bg7"]

        b_real = b_base.copy()
        for uci in ("f3g5", "f8g7", "d2d3", "e8g8"):
            b_real.push_uci(uci)

        frame_real = _render_board_bgr(b_real)
        _advance_auto_resync(state, frame_real, now)

        snap = state.snapshot()
        assert [m.san for m in snap.moves] == ["Ng5", "Bg7", "d3", "O-O"]
        assert snap.fen == b_real.fen()
    finally:
        state.close()
