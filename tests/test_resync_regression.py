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


def _advance_auto_resync(
    tick_fn,
    frame: np.ndarray,
    now: list[float],
    *,
    frames_before_first: int = 5,
) -> None:
    """Đẩy đủ khung ổn định (>=5) và 2 lần gọi resync cách nhau >=1.0 s để kích hoạt tự đồng bộ."""
    for _ in range(frames_before_first):
        now[0] += 0.1
        tick_fn(frame)
    now[0] += 1.1
    tick_fn(frame)


def test_bxh6_gxh6_qxh6_misrecognition_auto_resync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Máy nhận nhầm Re8 thay vì gxh6 trong chuỗi Bxh6 gxh6 Qxh6 (lùi 1, tiến 2) -> tự đồng bộ đúng."""
    now = [10.0]
    monkeypatch.setattr(live_mod.time, "perf_counter", lambda: now[0])

    state = _make_state(tmp_path, _BXH6_START_FEN)
    try:
        base = chess.Board(_BXH6_START_FEN)
        state.tick(_render_board_bgr(base))

        # Máy nhận đúng Bxh6 nhưng chốt nhầm Re8 thay vì gxh6
        wrong = base.copy()
        wrong.push_san("Bxh6")
        now[0] += 0.1
        state.tick(_render_board_bgr(wrong))
        wrong.push_san("Re8")
        now[0] += 0.1
        state.tick(_render_board_bgr(wrong))
        assert [m.san for m in state.snapshot().moves] == ["Bxh6", "Re8"]

        # Trên bàn cờ thật thực tế là chuỗi ăn quân liên tiếp Bxh6 gxh6 Qxh6
        real = base.copy()
        for san in ("Bxh6", "gxh6", "Qxh6"):
            real.push_san(san)

        frame_real = _render_board_bgr(real)
        _advance_auto_resync(state.tick, frame_real, now)

        snap = state.snapshot()
        assert [m.san for m in snap.moves] == ["Bxh6", "gxh6", "Qxh6"]
        assert snap.fen == real.fen()
        assert snap.warning is None
        assert snap.notice is not None
        assert snap.notice.startswith("Đã tự đồng bộ:")
    finally:
        state.close()


def test_five_ply_drift_exceeds_limit_no_auto_resync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lệch 5 ply (2 nước sai + 3 nước thật, vượt max_forward=2) -> không tự đồng bộ và lịch sử không đổi."""
    now = [10.0]
    monkeypatch.setattr(live_mod.time, "perf_counter", lambda: now[0])

    base = chess.Board()
    for san in ("d4", "d5", "c4", "e6"):
        base.push_san(san)

    state = _make_state(tmp_path, base.fen())
    try:
        state.tick(_render_board_bgr(base))
        state.push_uci(state.pipeline.board.parse_san("Nc3").uci())
        state.push_uci(state.pipeline.board.parse_san("Nf6").uci())
        prev_fen = state.snapshot().fen
        prev_moves = [m.san for m in state.snapshot().moves]

        real = base.copy()
        for san in ("Nf3", "c5", "e3"):
            real.push_san(san)

        frame_real = _render_board_bgr(real)
        _advance_auto_resync(state.tick, frame_real, now)

        snap = state.snapshot()
        assert [m.san for m in snap.moves] == prev_moves
        assert snap.fen == prev_fen
    finally:
        state.close()


def test_two_ply_drift_force_resync_with_cv2_frame() -> None:
    """Lệch trong giới hạn (1 nước sai + 2 nước thật) -> force_resync(frame_bgr) phục hồi."""
    base = chess.Board()
    for san in ("e4", "e5", "Nf3", "Nc6", "Bc4"):
        base.push_san(san)

    pipe = _make_pipeline(base.fen())
    pipe.process_frame(_render_board_bgr(base))

    # Pipeline ghi nhận sai 1 ply
    pipe.push_uci(pipe.board.parse_san("Nf6").uci())

    # Trên bàn cờ thật đi 2 ply khác (lùi 1, tiến 2)
    real = base.copy()
    for san in ("Be7", "O-O"):
        real.push_san(san)

    changed = pipe.force_resync(_render_board_bgr(real))

    assert changed is True
    assert pipe.board.fen() == real.fen()
    assert pipe.status == "ok"


def test_five_ply_drift_exceeds_limit_force_resync_returns_false() -> None:
    """Lệch 5 ply (2 nước sai + 3 nước thật, vượt giới hạn 2 ply) -> force_resync không đổi lịch sử."""
    base = chess.Board()
    for san in ("d4", "d5", "c4", "e6"):
        base.push_san(san)

    pipe = _make_pipeline(base.fen())
    pipe.process_frame(_render_board_bgr(base))

    for san in ("Nc3", "Nf6"):
        pipe.push_uci(pipe.board.parse_san(san).uci())
    prev_fen = pipe.board.fen()
    prev_stack = list(pipe.board.move_stack)

    real = base.copy()
    for san in ("Nf3", "c5", "e3"):
        real.push_san(san)

    changed = pipe.force_resync(_render_board_bgr(real))

    assert changed is False
    assert pipe.board.fen() == prev_fen
    assert list(pipe.board.move_stack) == prev_stack


def test_two_ply_drift_force_resync_from_cached_probs() -> None:
    """Lệch 2 ply tiến (sót 2 nước) -> force_resync() dùng xác suất đã cache để phục hồi."""
    base = chess.Board()
    for san in ("d4", "d5", "c4", "e6"):
        base.push_san(san)

    pipe = _make_pipeline(base.fen())
    pipe.process_frame(_render_board_bgr(base))

    # Trên bàn cờ thật đi 2 ply bị bỏ sót
    real = base.copy()
    for san in ("Nf3", "c5"):
        real.push_san(san)

    # Đưa 1 khung hình để cập nhật tracker.last_probs (chưa đủ 5 khung cho auto-resync)
    pipe.process_frame(_render_board_bgr(real))
    assert pipe.board.fen() != real.fen()

    changed = pipe.force_resync()

    assert changed is True
    assert pipe.board.fen() == real.fen()
    assert pipe.status == "ok"


def test_auto_resync_requires_streak_five_and_two_confirmations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto-resync chỉ chạy khi streak >= 5, cách nhau >= 1.0 s và 2 lần liên tiếp cùng kết quả."""
    now = [10.0]
    monkeypatch.setattr(live_mod.time, "perf_counter", lambda: now[0])

    base = chess.Board()
    for san in ("d4", "d5", "c4", "e6"):
        base.push_san(san)

    pipe = _make_pipeline(base.fen())
    pipe.process_frame(_render_board_bgr(base), timestamp=now[0])
    pipe.push_uci(pipe.board.parse_san("Nc3").uci())

    real = base.copy()
    for san in ("Nf3", "c5"):
        real.push_san(san)
    frame_real = _render_board_bgr(real)

    # 4 khung đầu: streak < 5 -> chưa chạy resync
    for idx in range(1, 5):
        now[0] += 0.1
        pipe.process_frame(frame_real, timestamp=now[0])
        assert pipe._mismatch_streak == idx
        assert pipe.board.fen() != real.fen()

    # Khung 5: streak == 5 -> lần gọi resync thứ nhất chỉ ghi nhớ, CHƯA đổi board
    now[0] += 0.1
    pipe.process_frame(frame_real, timestamp=now[0])
    assert pipe._mismatch_streak == 5
    assert pipe.board.fen() != real.fen()
    assert pipe._pending_resync is not None

    # Khung 6 sau 0.5 s (< 1.0 s): bị chặn bởi interval -> vẫn chưa đổi board
    now[0] += 0.5
    pipe.process_frame(frame_real, timestamp=now[0])
    assert pipe.board.fen() != real.fen()

    # Khung 7 sau >= 1.0 s kể từ lần gọi trước: lần gọi thứ hai cùng kết quả -> áp dụng!
    now[0] += 0.6
    pipe.process_frame(frame_real, timestamp=now[0])
    assert pipe.board.fen() == real.fen()
    assert pipe._mismatch_streak == 0
    assert pipe.last_resync_notice is not None
    assert "lùi 1 nước" in pipe.last_resync_notice


def test_auto_resync_anti_oscillation_within_10s(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sau khi tự đồng bộ từ A -> B, không nhảy ngược về A trong vòng 10 s."""
    now = [10.0]
    monkeypatch.setattr(live_mod.time, "perf_counter", lambda: now[0])

    base = chess.Board()
    for san in ("d4", "d5", "c4", "e6"):
        base.push_san(san)

    pipe = _make_pipeline(base.fen())
    pipe.process_frame(_render_board_bgr(base), timestamp=now[0])

    # Thế A: đi Nc3
    board_a = base.copy()
    board_a.push_san("Nc3")
    pipe.push_uci(pipe.board.parse_san("Nc3").uci())
    frame_a = _render_board_bgr(board_a)

    # Thế B: lùi Nc3 và đi Nf3
    board_b = base.copy()
    board_b.push_san("Nf3")
    frame_b = _render_board_bgr(board_b)

    # Tự đồng bộ A -> B
    _advance_auto_resync(lambda f: pipe.process_frame(f, timestamp=now[0]), frame_b, now)
    assert pipe.board.fen() == board_b.fen()

    # Sau 3.5 s (đã qua thời gian nghỉ 3 s nhưng vẫn trong 10 s): khung hình quay lại A
    now[0] += 3.5
    _advance_auto_resync(lambda f: pipe.process_frame(f, timestamp=now[0]), frame_a, now)
    assert pipe.board.fen() == board_b.fen()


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


def test_resync_replaces_misread_move_instead_of_hallucinating_opponent_move(
    tmp_path: Path,
) -> None:
    """Nhận nhầm Qh4 thay vì Qh5: phải xóa Qh4 và ghi Qh5, không bịa nước tốt đen (a5) để đi tiếp."""
    # Thế cờ sau 28. Be4 Rf7 (Hậu trắng ở h6, Tốt đen ở a6)
    fen_after_28 = "7k/1p2br1n/p6Q/3B4/P3B3/8/1PP3PP/7K w - - 1 29"
    state = _make_state(tmp_path, fen_after_28)
    try:
        base = chess.Board(fen_after_28)
        state.tick(_render_board_bgr(base))

        # Máy nhận nhầm 29. Qh4
        wrong = base.copy()
        wrong.push_san("Qh4")
        state.tick(_render_board_bgr(wrong))
        assert [m.san for m in state.snapshot().moves] == ["Qh4"]

        # Thực tế Hậu trắng ở h5, tốt đen a6 KHÔNG đi (nhiễu nhẹ ở a6/a5 khiến decode_sequence dễ bịa a5+Qh5)
        real = base.copy()
        real.push_san("Qh5")
        real_states = [0] * 64
        for sq in chess.SQUARES:
            pc = real.piece_at(sq)
            real_states[sq] = 0 if pc is None else (1 if pc.color == chess.WHITE else 2)

        def _noisy_a_file_classify(batch: torch.Tensor) -> np.ndarray:
            out = np.full((len(batch), 3), 0.005, dtype=np.float32)
            for idx in range(len(batch)):
                out[idx, real_states[idx]] = 0.99
            # Giảm độ tự tin ở a6, a5 (biên bàn) để kích hoạt bẫy decode_sequence(a5, Qh5)
            out[chess.A6] = (0.35, 0.01, 0.64)
            out[chess.A5] = (0.64, 0.01, 0.35)
            return out

        state.pipeline._classify_fn = _noisy_a_file_classify
        snap = state.tick(_render_board_bgr(real))

        assert [m.san for m in snap.moves] == ["Qh5"]
        assert state.pipeline.board.fen() == real.fen()
    finally:
        state.close()
