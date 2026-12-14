"""Kiểm thử giải mã đa giả thuyết phong cấp (Hậu/Mã/Xe/Tượng) và nút đổi nhanh 1-click."""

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
from chessvision.tracker import FrameTracker


def _render_board_bgr(board: chess.Board, size: int = 512) -> np.ndarray:
    """Vẽ bàn cờ tổng hợp BGR khớp bộ phân loại giả theo độ sáng tâm ô."""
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


def _make_live_with_fake_cnn(start_fen: str) -> LivePipeline:
    model = build_model({"backbone": "small_cnn", "activation": "relu"})
    cal = BoardCalibration(
        corners=np.array([[0, 0], [511, 0], [511, 511], [0, 511]], dtype=np.float32),
        size=512,
    )
    tracker = FrameTracker(stable_frames=1, settle_frames=5, full_scan_on_activity=True)
    pipe = LivePipeline(
        model=model,
        calibration=cal,
        decoder=MoveDecoder(margin_threshold=1.0),
        tracker=tracker,
        start_fen=start_fen,
    )
    pipe._classify_fn = _fake_classify
    return pipe


def _feed_stable(state: AppState, board_on_table: chess.Board) -> None:
    frame = _render_board_bgr(board_on_table)
    state.tick(frame)
    state.tick(frame)


def test_knight_promotion_retroactively_disambiguated_by_l_jump(tmp_path: Path) -> None:
    """Phong Mã e7e8n: ban đầu đoán e8=Q, khi quân đó nhảy chữ L sang f6 thì tự sửa lịch sử thành e8=N."""
    start_fen = "7k/4P3/8/8/8/8/p7/4K3 w - - 0 1"
    pipe = _make_live_with_fake_cnn(start_fen)
    state = AppState(pipe, games_dir=tmp_path / "games", enable_suggestions=False)
    try:
        real_board = chess.Board(start_fen)
        _feed_stable(state, real_board)

        # 1. Trắng phong Mã trên bàn thật (e7e8n) -> camera thấy quân trắng ở e8, tạm ghi nhận e8=Q
        real_board.push_uci("e7e8n")
        _feed_stable(state, real_board)
        assert [m.uci for m in state.snapshot().moves] == ["e7e8q"]

        # 1... Đen đi Kh7 (vì g7 đang bị Mã e8 kiểm soát)
        real_board.push_uci("h8h7")
        _feed_stable(state, real_board)
        assert [m.uci for m in state.snapshot().moves] == ["e7e8q", "h8h7"]

        # 2. Quân vừa phong ở e8 nhảy chữ L tới f6 (e8f6+) -> Hậu không đi được chữ L -> tự lật lại thành e7e8n!
        real_board.push_uci("e8f6")
        _feed_stable(state, real_board)
        snap = state.snapshot()
        assert [m.uci for m in snap.moves] == ["e7e8n", "h8h7", "e8f6"]
        assert snap.moves[0].san == "e8=N"
        assert snap.moves[2].san == "Nf6+"
    finally:
        state.close()


def test_rook_promotion_disambiguated_when_queen_causes_stalemate(tmp_path: Path) -> None:
    """Phong Xe né Hòa Pat: nhánh =Q bị Stalemate, ngay khi Đen đi tiếp a7a8 thì tự đổi thành =R."""
    # Trắng có Vua b5, Tốt c7; Đen có Vua a7. Nếu c7c8q -> Vua Đen a7 bị Hòa Pat (a8,b8,b7,a6,b6 đều bị khống chế)!
    # Nếu c7c8r -> ô b6 không bị Xe c8 kiểm soát (nhưng Vua trắng b5 vẫn kiểm soát b6!), thử Vua trắng c5, Tốt c7, Vua đen a7:
    # Với WK c5, WP c7, BK a7:
    # - Nếu c7c8q: a8(Q), b8(Q), b7(Q+K), a6(Q: c8-b7-a6!), b6(K) -> STALEMATE!
    # - Nếu c7c8r: ô a6 KHÔNG bị Xe c8 hay Vua c5 kiểm soát -> Vua đen đi được a7a6!
    start_fen = "8/k1P5/8/2K5/8/8/8/8 w - - 0 1"
    pipe = _make_live_with_fake_cnn(start_fen)
    state = AppState(pipe, games_dir=tmp_path / "games", enable_suggestions=False)
    try:
        real_board = chess.Board(start_fen)
        _feed_stable(state, real_board)

        real_board.push_uci("c7c8r")
        _feed_stable(state, real_board)
        assert state.snapshot().moves[0].uci == "c7c8q"

        # 1... Đen đi a7a6 (bất hợp lệ trên =Q vì Pat và =B vì chiếu c8-a6 -> loại Q, B; còn giữ N và R)
        real_board.push_uci("a7a6")
        _feed_stable(state, real_board)
        assert len(state.snapshot().moves) == 2

        # 2. Trắng đi thẳng c8a8+ -> loại nốt nhánh Mã (=N), chốt 100% là c7c8r!
        real_board.push_uci("c8a8")
        _feed_stable(state, real_board)
        snap = state.snapshot()
        assert [m.uci for m in snap.moves] == ["c7c8r", "a7a6", "c8a8"]
        assert snap.moves[0].san == "c8=R"
        assert snap.moves[2].san == "Ra8+"
    finally:
        state.close()


def test_underpromotion_disambiguated_by_check_rules_and_manual_override(tmp_path: Path) -> None:
    """Phong Mã không chiếu Vua h8 (trong khi Q/R chiếu hàng 8) + kiểm tra override_promotion 1-click."""
    start_fen = "7k/p3P3/8/8/8/8/8/4K3 w - - 0 1"
    pipe = _make_live_with_fake_cnn(start_fen)
    state = AppState(pipe, games_dir=tmp_path / "games", enable_suggestions=False)
    try:
        real_board = chess.Board(start_fen)
        _feed_stable(state, real_board)

        real_board.push_uci("e7e8n")
        _feed_stable(state, real_board)
        assert state.snapshot().moves[0].uci == "e7e8q"

        # Người dùng cũng có thể bấm nút 1-click chọn Tượng (B) hoặc Xe (R) ngay lập tức
        assert state.override_promotion(chess.BISHOP) is True
        assert state.snapshot().moves[0].uci == "e7e8b"
        assert state.override_promotion(chess.QUEEN) is True
        assert state.snapshot().moves[0].uci == "e7e8q"

        # Khôi phục nhánh giả thuyết bằng cách undo và nhận diện lại rồi để Đen đi a7a6 (không đỡ chiếu hàng 8)
        state.undo()
        _feed_stable(state, chess.Board(start_fen))
        _feed_stable(state, real_board)
        assert state.snapshot().moves[0].uci == "e7e8q"

        real_board.push_uci("a7a6")
        _feed_stable(state, real_board)
        snap = state.snapshot()
        # Q và R đều chiếu h8 nên bị loại, còn N (ưu tiên hơn B) thắng cuộc!
        assert [m.uci for m in snap.moves] == ["e7e8n", "a7a6"]
    finally:
        state.close()


def test_fast_multi_ply_and_chat_input_preserve_knight_promotion(tmp_path: Path) -> None:
    """Đi liền 2 nước nhanh (phong Mã + Đen không đỡ chiếu hàng 8) hoặc gõ qua chat đều tự nhận Mã."""
    start_fen = "7k/p3P3/8/8/8/8/8/4K3 w - - 0 1"
    pipe = _make_live_with_fake_cnn(start_fen)
    state = AppState(pipe, games_dir=tmp_path / "games", enable_suggestions=False)
    try:
        real_board = chess.Board(start_fen)
        _feed_stable(state, real_board)

        # Trường hợp 1: người chơi đi liền 2 nước nhanh (1. e8=N a6) trước khi camera chốt nước 1
        real_board.push_uci("e7e8n")
        real_board.push_uci("a7a6")
        for _ in range(3):
            _feed_stable(state, real_board)
        assert [m.uci for m in state.snapshot().moves] == ["e7e8n", "a7a6"]

        # Trường hợp 2: test bằng gõ chat (push_uci): gõ e7e8q -> h8h7 -> e8f6 (chữ L) tự lật sang e7e8n!
        state.reset()
        state.push_uci("e7e8q")
        state.push_uci("h8h7")
        state.push_uci("e8f6")
        assert [m.uci for m in state.snapshot().moves] == ["e7e8n", "h8h7", "e8f6"]
    finally:
        state.close()
