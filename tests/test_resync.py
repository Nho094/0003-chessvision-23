"""Kiểm thử resync_search phục hồi lệch nhiều nước đi."""

from __future__ import annotations

import chess
import numpy as np
import pytest

from chessvision.decoder import board_to_states
from chessvision.resync import ResyncResult, resync_search


def _probs_from_board(board: chess.Board, conf: float = 0.96) -> np.ndarray:
    """Tạo ma trận xác suất (64, 3) sạch khớp với thế cờ."""
    states = board_to_states(board)
    other = (1.0 - conf) / 2.0
    probs = np.full((64, 3), other, dtype=np.float64)
    probs[np.arange(64), states] = conf
    return probs


def test_resync_recovers_consecutive_captures_bxh6_gxh6_qxh6() -> None:
    """Phục hồi chuỗi ăn quân liên tiếp trên cùng ô: Bxh6 gxh6 Qxh6 (3 ply)."""
    # Trắng có Tượng e3 và Hậu d2 trên đường chéo c1-h6; Đen có Mã h6 và Tốt g7
    board = chess.Board("r1bq1rk1/pp2ppp1/2np3n/8/4P3/2N1BN2/PPPQ1PPP/R3KB1R w KQ - 0 1")
    fen_before = board.fen()

    real = board.copy()
    for san in ("Bxh6", "gxh6", "Qxh6"):
        real.push_san(san)

    res = resync_search(board, _probs_from_board(real), max_back=2, max_plies=3)

    assert isinstance(res, ResyncResult)
    assert res.back_steps == 0
    assert [m.uci() for m in res.moves] == ["e3h6", "g7h6", "d2h6"]
    assert res.final_fen == real.fen()
    assert res.gain > 2.0
    assert res.margin >= 1.0
    assert board.fen() == fen_before


def test_resync_recovers_wrong_capture_followed_by_consecutive_captures() -> None:
    """Lùi 1 nước chốt nhầm rồi phục hồi đúng chuỗi Bxh6 gxh6 Qxh6."""
    base = chess.Board("r1bq1rk1/pp2ppp1/2np3n/8/4P3/2N1BN2/PPPQ1PPP/R3KB1R w KQ - 0 1")

    # Máy nhận nhầm Trắng đi Bg5 thay vì Bxh6
    drifted = base.copy()
    drifted.push_san("Bg5")

    real = base.copy()
    for san in ("Bxh6", "gxh6", "Qxh6"):
        real.push_san(san)

    res = resync_search(drifted, _probs_from_board(real), max_back=2, max_plies=3)

    assert res is not None
    assert res.back_steps == 1
    assert [m.uci() for m in res.moves] == ["e3h6", "g7h6", "d2h6"]
    assert res.final_fen == real.fen()


def test_resync_recovers_multi_ply_castling_desync() -> None:
    """Sót Bg7 + máy nhận nhầm Rg8 -> tự lùi 1 ply và phục hồi Bg7 d3 O-O."""
    fen_after_g6 = "r1bqkb1r/pp1ppp1p/2n2np1/2p5/2B1P3/2N2N2/PPPP1PPP/R1BQ1RK1 w kq - 0 6"
    base = chess.Board(fen_after_g6)

    drifted = base.copy()
    drifted.push_uci("f3g5")
    drifted.push_uci("h8g8")

    real = base.copy()
    for uci in ("f3g5", "f8g7", "d2d3", "e8g8"):
        real.push_uci(uci)

    res = resync_search(drifted, _probs_from_board(real), max_back=3, max_plies=3)

    assert res is not None
    assert res.back_steps == 1
    assert [m.uci() for m in res.moves] == ["f8g7", "d2d3", "e8g8"]
    assert res.final_fen == real.fen()


def test_resync_pure_rollback_on_phantom_move() -> None:
    """Máy chốt nhầm 1 nước nhưng bàn thật vẫn ở thế trước -> lùi 1 ply, moves rỗng."""
    base = chess.Board()
    drifted = base.copy()
    drifted.push_uci("e2e4")

    res = resync_search(drifted, _probs_from_board(base), max_back=2, max_plies=2)

    assert res is not None
    assert res.back_steps == 1
    assert res.moves == ()
    assert res.final_fen == base.fen()


def test_resync_rollback_only_when_max_plies_zero() -> None:
    """max_plies=0 chỉ cho phép hoàn tác, không tìm nước tiến."""
    base = chess.Board()
    drifted = base.copy()
    drifted.push_uci("e2e4")
    drifted.push_uci("e7e5")

    res = resync_search(drifted, _probs_from_board(base), max_back=2, max_plies=0)

    assert res is not None
    assert res.back_steps == 2
    assert res.moves == ()
    assert res.final_fen == base.fen()


def test_resync_returns_none_when_board_already_matches() -> None:
    """Thế cờ hiện tại đã khớp probs -> không cần resync (trả None)."""
    board = chess.Board()
    board.push_uci("e2e4")

    res = resync_search(board, _probs_from_board(board), max_back=2, max_plies=2)
    assert res is None


def test_resync_returns_none_on_uniform_noise() -> None:
    """Xác suất nhiễu đều (không đủ margin/gain) -> trả None."""
    board = chess.Board()
    board.push_uci("e2e4")
    uniform = np.full((64, 3), 1.0 / 3.0, dtype=np.float64)

    res = resync_search(board, uniform, max_back=2, max_plies=2)
    assert res is None


def test_resync_handles_promotion_without_collapsing_margin() -> None:
    """Nước phong cấp ưu tiên default_promotion và giữ nguyên margin dương."""
    board = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    real = board.copy()
    real.push_uci("a7a8q")

    res = resync_search(
        board,
        _probs_from_board(real),
        max_back=1,
        max_plies=2,
        default_promotion=chess.QUEEN,
    )

    assert res is not None
    assert res.back_steps == 0
    assert res.moves == (chess.Move.from_uci("a7a8q"),)
    assert res.margin >= 1.0


def test_resync_handles_checkmate_terminal_position() -> None:
    """Thế chiếu hết (không có nước hợp lệ) không gây lỗi; vẫn lùi được nếu cần."""
    base = chess.Board()
    for uci in ("f2f3", "e7e5", "g2g4"):
        base.push_uci(uci)
    mated = base.copy()
    mated.push_uci("d8h4")  # Fool's mate
    assert mated.is_checkmate()

    # Khớp thế chiếu hết -> None
    assert resync_search(mated, _probs_from_board(mated), max_back=2, max_plies=2) is None

    # Bàn thật thực ra chưa chiếu hết -> lùi 1 ply thành công
    res = resync_search(mated, _probs_from_board(base), max_back=2, max_plies=2)
    assert res is not None
    assert res.back_steps == 1
    assert res.moves == ()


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
        resync_search(board, valid_p, max_plies=-1)
    with pytest.raises(ValueError):
        resync_search(board, valid_p, beam_width=0)
    with pytest.raises(ValueError):
        resync_search(board, valid_p, margin_threshold=-0.1)
    with pytest.raises(ValueError):
        resync_search(board, valid_p, eps=0.0)
    with pytest.raises(ValueError):
        resync_search(board, valid_p, default_promotion=chess.PAWN)
