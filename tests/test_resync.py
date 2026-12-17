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
    assert sig.parameters["max_back"].default == 4
    assert sig.parameters["max_forward"].default == 2
    assert sig.parameters["beam_width"].default == 24
    assert sig.parameters["margin_threshold"].default == 2.0
    assert sig.parameters["min_gain"].default == 6.0
    assert sig.parameters["time_budget_s"].default == 0.15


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


def test_resync_recovers_one_and_two_ply_drift() -> None:
    """Lệch 1 và 2 ply được phục hồi đúng, không sửa board đầu vào."""
    base = chess.Board()
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6"):
        base.push_uci(uci)

    # Lệch 1 ply: nhận nhầm f1b5 thay vì f1c4
    drifted_1 = base.copy()
    drifted_1.push_uci("f1b5")
    stack_1 = list(drifted_1.move_stack)
    real_1 = base.copy()
    real_1.push_uci("f1c4")

    res_1 = resync_search(drifted_1, _probs_from_board(real_1))
    assert isinstance(res_1, ResyncResult)
    assert res_1.back_steps == 1
    assert [m.uci() for m in res_1.moves] == ["f1c4"]
    assert res_1.margin >= 2.0
    assert _apply_resync(drifted_1, res_1).fen() == real_1.fen()
    assert list(drifted_1.move_stack) == stack_1

    # Lệch 2 ply: nhận nhầm d2d3 h7h6 thay vì f1c4 f8c5
    drifted_2 = base.copy()
    for uci in ("d2d3", "h7h6"):
        drifted_2.push_uci(uci)
    stack_2 = list(drifted_2.move_stack)
    real_2 = base.copy()
    for uci in ("f1c4", "f8c5"):
        real_2.push_uci(uci)

    res_2 = resync_search(drifted_2, _probs_from_board(real_2))
    assert isinstance(res_2, ResyncResult)
    assert res_2.back_steps == 2
    assert [m.uci() for m in res_2.moves] == ["f1c4", "f8c5"]
    assert res_2.margin >= 2.0
    assert _apply_resync(drifted_2, res_2).fen() == real_2.fen()
    assert list(drifted_2.move_stack) == stack_2


def test_resync_returns_none_when_drift_exceeds_limits() -> None:
    """Lệch quá 4 ply lùi hoặc quá 2 ply tiến thì trả None và lịch sử không đổi."""
    base = chess.Board()
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6"):
        base.push_uci(uci)

    # Lệch 4 ply lùi: vẫn phục hồi được với max_back=4
    drifted_4 = base.copy()
    for uci in ("d2d3", "h7h6", "a2a3", "a7a6"):
        drifted_4.push_uci(uci)
    real_4 = base.copy()
    real_4.push_uci("f1c4")
    res_4 = resync_search(drifted_4, _probs_from_board(real_4))
    assert isinstance(res_4, ResyncResult)
    assert res_4.back_steps == 4
    assert [m.uci() for m in res_4.moves] == ["f1c4"]

    # Lệch 5 ply lùi (vượt quá max_back=4): 1 nước tốt sai + 4 nước lặp đi lặp lại không cải thiện thế cờ
    drifted_back = base.copy()
    for uci in ("d2d3", "g8f6", "b1c3", "f6g8", "c3b1"):
        drifted_back.push_uci(uci)
    stack_back = list(drifted_back.move_stack)
    real_back = base.copy()
    for uci in ("f1c4", "f8c5"):
        real_back.push_uci(uci)

    assert resync_search(drifted_back, _probs_from_board(real_back)) is None
    assert list(drifted_back.move_stack) == stack_back

    # Lệch 3 ply tiến (Bxh6 gxh6 Qxh6)
    mid = chess.Board("r1bq1rk1/pp2ppp1/2np3p/8/4P3/2N1BN2/PPPQ1PPP/R3KB1R w KQ - 0 1")
    stack_fwd = list(mid.move_stack)
    real_fwd = mid.copy()
    for san in ("Bxh6", "gxh6", "Qxh6"):
        real_fwd.push_san(san)

    assert resync_search(mid, _probs_from_board(real_fwd)) is None
    assert list(mid.move_stack) == stack_fwd


def test_resync_recovers_missed_castling_one_ply() -> None:
    """Nhập thành bị sót 1 nước được phục hồi đúng."""
    board = chess.Board()
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"):
        board.push_uci(uci)
    fen_before = board.fen()

    real = board.copy()
    real.push_san("O-O")

    res = resync_search(board, _probs_from_board(real))

    assert isinstance(res, ResyncResult)
    assert res.back_steps == 0
    assert [m.uci() for m in res.moves] == ["e1g1"]
    assert res.margin >= 2.0
    assert _apply_resync(board, res).fen() == real.fen()
    assert board.fen() == fen_before


def test_resync_returns_none_on_piece_type_ambiguity() -> None:
    """Hai chuỗi 1-2 nước cho cùng bản đồ màu nhưng khác thế cờ đầy đủ -> trả None."""
    # Thế giữa ván có lịch sử 2 nước để vét cạn các phương án lùi 0..2, tiến 0..2
    mid = chess.Board()
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"):
        mid.push_uci(uci)

    # Vét cạn các chuỗi 1-2 nước hợp lệ trong phạm vi lùi 0..2, tiến 0..2
    by_color_map: dict[tuple[int, int], tuple[str, chess.Board]] = {}
    ambiguous_board: chess.Board | None = None

    base = mid.copy()
    for back in range(3):
        if back > 0:
            base.pop()
        for mv1 in base.legal_moves:
            if mv1.promotion is not None and mv1.promotion != chess.QUEEN:
                continue
            b1 = base.copy(stack=False)
            b1.push(mv1)
            for mv2 in b1.legal_moves:
                if mv2.promotion is not None and mv2.promotion != chess.QUEEN:
                    continue
                b2 = b1.copy(stack=False)
                b2.push(mv2)
                bb = _board_bitboards(b2)
                epd = b2.epd()
                prev = by_color_map.get(bb)
                if prev is None:
                    by_color_map[bb] = (epd, b2)
                elif prev[0] != epd:
                    ambiguous_board = b2
                    break
            if ambiguous_board is not None:
                break
        if ambiguous_board is not None:
            break

    assert ambiguous_board is not None, "Không tìm được cặp chuỗi mơ hồ"
    res = resync_search(mid, _probs_from_board(ambiguous_board))
    assert res is None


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


def test_resync_midgame_cpu_runtime_under_150ms() -> None:
    """Thời gian chạy trung cuộc trên CPU phải dưới 150 ms."""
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

    assert elapsed_ms < 150.0, f"resync_search took {elapsed_ms:.1f} ms (>= 150 ms)"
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
        resync_search(board, valid_p, min_gain=-0.1)
    with pytest.raises(ValueError):
        resync_search(board, valid_p, time_budget_s=0.0)
