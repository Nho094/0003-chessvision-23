"""Kiểm thử resync_search theo hợp đồng mục 11 (CPU, không dùng dữ liệu ngoài)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields
import inspect
import time

import chess
import numpy as np
import pytest

from chessvision.decoder import board_to_states
from chessvision.resync import (
    ResyncResult,
    _bitboards_to_states,
    _board_bitboards,
    resync_search,
)


def _probs_from_board(board: chess.Board, conf: float = 0.96) -> np.ndarray:
    """Tạo ma trận xác suất (64, 3) sạch khớp với thế cờ."""
    states = board_to_states(board)
    other = (1.0 - conf) / 2.0
    probs = np.full((64, 3), other, dtype=np.float64)
    probs[np.arange(64), states] = conf
    return probs


def _apply_resync(board: chess.Board, res: ResyncResult) -> chess.Board:
    """Áp dụng kết quả resync lên bản sao bàn cờ để kiểm tra thế cuối."""
    out = board.copy()
    for _ in range(res.back_steps):
        out.pop()
    for mv in res.moves:
        out.push(mv)
    return out


def test_resync_contract_fields_and_defaults() -> None:
    """Kiểm tra trường của ResyncResult (frozen) và tham số mặc định của resync_search."""
    assert [f.name for f in fields(ResyncResult)] == [
        "back_steps",
        "moves",
        "score",
        "margin",
    ]
    sample = ResyncResult(
        back_steps=1,
        moves=(chess.Move.from_uci("e2e4"),),
        score=-1.5,
        margin=2.0,
    )
    with pytest.raises(FrozenInstanceError):
        sample.back_steps = 2  # type: ignore[misc]

    sig = inspect.signature(resync_search)
    assert sig.parameters["max_back"].default == 8
    assert sig.parameters["max_forward"].default == 4
    assert sig.parameters["beam_width"].default == 24
    assert sig.parameters["margin_threshold"].default == 1.0
    assert sig.parameters["time_budget_s"].default == 0.25


def test_bitboard_states_match_board_to_states() -> None:
    """Trạng thái 64 ô tính từ bitboard khớp tuyệt đối với board_to_states."""
    fens = [
        chess.STARTING_FEN,
        "r1bq1rk1/pp2ppp1/2np3p/8/4P3/2N1BN2/PPPQ1PPP/R3KB1R w KQ - 0 1",
        "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
    ]
    for fen in fens:
        b = chess.Board(fen)
        states = _bitboards_to_states(*_board_bitboards(b))
        expected = board_to_states(b)
        assert states.shape == (64,)
        assert np.array_equal(states, expected)


def test_resync_recovers_history_drifted_by_five_to_six_plies() -> None:
    """Khôi phục đúng khi lịch sử bị nhận sai 5-6 ply."""
    base = chess.Board()
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6"):
        base.push_uci(uci)

    # Máy nhận sai liên tiếp 6 ply từ thế cờ gốc
    drifted = base.copy()
    for uci in ("f1b5", "a7a6", "b5a4", "b7b5", "a4b3", "g8f6"):
        drifted.push_uci(uci)
    stack_before = list(drifted.move_stack)

    # Bàn thật thực tế đi nhánh khác (2 ply từ base)
    real = base.copy()
    for uci in ("f1c4", "f8c5"):
        real.push_uci(uci)

    res = resync_search(drifted, _probs_from_board(real), max_forward=2)

    assert isinstance(res, ResyncResult)
    assert 5 <= res.back_steps <= 6
    assert res.margin >= 1.0
    recovered = _apply_resync(drifted, res)
    assert np.array_equal(board_to_states(recovered), board_to_states(real))
    assert list(drifted.move_stack) == stack_before


def test_resync_recovers_consecutive_captures_bxh6_gxh6_qxh6() -> None:
    """Phục hồi chuỗi ăn quân liên tiếp Bxh6 gxh6 Qxh6 từ thế có Be3 + Qd2 và tốt đen g7, h6."""
    board = chess.Board("r1bq1rk1/pp2ppp1/2np3p/8/4P3/2N1BN2/PPPQ1PPP/R3KB1R w KQ - 0 1")
    assert board.is_valid()
    assert board.piece_at(chess.E3) == chess.Piece(chess.BISHOP, chess.WHITE)
    assert board.piece_at(chess.D2) == chess.Piece(chess.QUEEN, chess.WHITE)
    assert board.piece_at(chess.G7) == chess.Piece(chess.PAWN, chess.BLACK)
    assert board.piece_at(chess.H6) == chess.Piece(chess.PAWN, chess.BLACK)
    fen_before = board.fen()

    real = board.copy()
    for san in ("Bxh6", "gxh6", "Qxh6"):
        real.push_san(san)

    res = resync_search(board, _probs_from_board(real))

    assert isinstance(res, ResyncResult)
    assert res.back_steps == 0
    assert [m.uci() for m in res.moves] == ["e3h6", "g7h6", "d2h6"]
    assert res.margin >= 1.0
    recovered = _apply_resync(board, res)
    assert recovered.fen() == real.fen()
    assert board.fen() == fen_before


def test_resync_recovers_wrong_move_before_bxh6_gxh6_qxh6() -> None:
    """Lùi 1 nước chốt nhầm rồi phục hồi đúng chuỗi Bxh6 gxh6 Qxh6."""
    base = chess.Board("r1bq1rk1/pp2ppp1/2np3p/8/4P3/2N1BN2/PPPQ1PPP/R3KB1R w KQ - 0 1")
    drifted = base.copy()
    drifted.push_san("Bg5")

    real = base.copy()
    for san in ("Bxh6", "gxh6", "Qxh6"):
        real.push_san(san)

    res = resync_search(drifted, _probs_from_board(real))

    assert res is not None
    assert res.back_steps == 1
    assert [m.uci() for m in res.moves] == ["e3h6", "g7h6", "d2h6"]
    assert _apply_resync(drifted, res).fen() == real.fen()


def test_resync_returns_none_when_board_already_matches() -> None:
    """Thế cờ hiện tại đã khớp probs -> trả None và không sửa board đầu vào."""
    board = chess.Board()
    for uci in ("e2e4", "e7e5", "g1f3"):
        board.push_uci(uci)
    fen_before = board.fen()
    stack_before = list(board.move_stack)

    res = resync_search(board, _probs_from_board(board))

    assert res is None
    assert board.fen() == fen_before
    assert list(board.move_stack) == stack_before


def test_resync_returns_none_on_near_uniform_probabilities() -> None:
    """Xác suất gần đều không đủ biên độ -> trả None và giữ nguyên board."""
    board = chess.Board()
    for uci in ("e2e4", "e7e5"):
        board.push_uci(uci)
    stack_before = list(board.move_stack)

    near_uniform = np.tile(np.array([0.34, 0.33, 0.33], dtype=np.float64), (64, 1))
    assert resync_search(board, near_uniform) is None
    assert list(board.move_stack) == stack_before


def test_resync_midgame_cpu_runtime_under_300ms() -> None:
    """Thời gian chạy trung cuộc trên CPU phải dưới 300 ms."""
    board = chess.Board()
    for uci in (
        "e2e4",
        "c7c5",
        "g1f3",
        "d7d6",
        "d2d4",
        "c5d4",
        "f3d4",
        "g8f6",
        "b1c3",
        "a7a6",
        "c1e3",
        "e7e5",
    ):
        board.push_uci(uci)

    # Tạo thế lệch 2 ply từ giữa ván để kích hoạt tìm kiếm rộng
    target = board.copy()
    target.pop()
    target.pop()
    target.push_uci("f1e2")
    target.push_uci("e7e6")
    probs = _probs_from_board(target)

    t0 = time.perf_counter()
    res = resync_search(board, probs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 300.0, f"resync_search took {elapsed_ms:.1f} ms (>= 300 ms)"
    assert res is not None


def test_resync_rollback_only_and_promotion_and_checkmate() -> None:
    """Kiểm tra lùi thuần (max_forward=0), phong cấp hậu mặc định và thế chiếu hết."""
    base = chess.Board()
    drifted = base.copy()
    drifted.push_uci("e2e4")
    drifted.push_uci("e7e5")
    res_back = resync_search(drifted, _probs_from_board(base), max_back=2, max_forward=0)
    assert res_back is not None
    assert res_back.back_steps == 2
    assert res_back.moves == ()

    promo = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    promo_real = promo.copy()
    promo_real.push_uci("a7a8q")
    res_promo = resync_search(promo, _probs_from_board(promo_real), max_back=1, max_forward=2)
    assert res_promo is not None
    assert res_promo.moves == (chess.Move.from_uci("a7a8q"),)
    assert res_promo.margin >= 1.0

    mated = chess.Board()
    for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
        mated.push_uci(uci)
    assert mated.is_checkmate()
    assert resync_search(mated, _probs_from_board(mated), max_back=2, max_forward=2) is None


def test_resync_validates_inputs() -> None:
    """Kiểm tra báo lỗi rõ ràng khi tham số hoặc probs không hợp lệ."""
    board = chess.Board()
    valid_p = _probs_from_board(board)

    with pytest.raises(ValueError):
        resync_search(board, np.zeros((63, 3)))
    with pytest.raises(ValueError):
        bad_p = valid_p.copy()
        bad_p[0, 0] = np.nan
        resync_search(board, bad_p)
    with pytest.raises(ValueError):
        resync_search(board, valid_p, max_back=-1)
    with pytest.raises(ValueError):
        resync_search(board, valid_p, max_forward=-1)
    with pytest.raises(ValueError):
        resync_search(board, valid_p, beam_width=0)
    with pytest.raises(ValueError):
        resync_search(board, valid_p, margin_threshold=-0.1)
    with pytest.raises(ValueError):
        resync_search(board, valid_p, time_budget_s=0.0)
