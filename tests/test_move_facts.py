"""Kiểm thử đơn vị cho chessvision/move_facts.py (chỉ CPU, python-chess)."""

from __future__ import annotations

import chess
import pytest

from chessvision.move_facts import move_facts


def test_capture_and_check_facts() -> None:
    # Trắng ăn tốt f7 chiếu vua đen bằng hậu.
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    fen_before = board.fen()

    facts = move_facts(board, played="h5f7", best="h5f7", pv=["h5f7"])

    assert board.fen() == fen_before
    assert facts["played_san"] == "Qxf7#"
    assert facts["played_is_capture"] is True
    assert facts["played_gives_check"] is True
    assert facts["played_gives_checkmate"] is True
    assert facts["best_gives_checkmate"] is True
    assert facts["best_wins_material"] is True
    assert facts["hanging_pieces"] == []


def test_hanging_piece_detection() -> None:
    # Trắng đi mã lên e5 bị tốt d6/hậu tấn công và không có quân bảo vệ; mã ở c3 có tốt b2 bảo vệ.
    board = chess.Board("4k3/8/3p4/8/8/2N2N2/1P6/4K3 w - - 0 1")
    facts = move_facts(board, played=chess.Move.from_uci("f3e5"), best="c3d5", pv=[])

    assert facts["played_is_capture"] is False
    assert facts["played_gives_check"] is False
    assert facts["hanging_pieces"] == [{"square": "e5", "piece": "knight"}]


def test_material_delta_with_played_pv_vs_best() -> None:
    # Trắng đi xe e1-e5 tự treo xe cho hậu đen; PV sau nước đi là đen ăn xe (d6e5).
    board = chess.Board("4k3/8/3q4/8/8/8/8/4R1K1 w - - 0 1")
    facts = move_facts(
        board,
        played="e1e5",
        best="e1e2",
        pv=["d6e5"],
    )

    assert facts["hanging_pieces"] == [{"square": "e5", "piece": "rook"}]
    assert facts["played_material_delta"] == -5
    assert facts["best_material_delta"] == 0
    assert facts["material_diff_vs_best"] == -5
    assert facts["best_wins_material"] is False
    assert facts["best_gives_checkmate"] is False


def test_best_pv_wins_material_and_delivers_checkmate() -> None:
    # Thế cờ Trắng ăn xe không bị bảo vệ bằng Qxa8 (vua đen còn ô h7 nên chưa chiếu hết).
    board = chess.Board("r5k1/5pp1/7p/8/8/8/5PPP/Q5K1 w - - 0 1")
    facts_win = move_facts(board, played="g1f1", best="a1a8", pv=["a1a8"])
    assert facts_win["best_wins_material"] is True
    assert facts_win["best_material_delta"] == 5
    assert facts_win["material_diff_vs_best"] == -5
    assert facts_win["best_gives_checkmate"] is False

    # Chiếu hết trong 2 nước theo PV của best: 1. Ra8+ Kh7 (hoặc không có) -> dùng thế cờ mate in 1.
    mate_board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    facts_mate = move_facts(mate_board, played="g1f1", best="a1a8", pv=["a1a8"])
    assert facts_mate["best_gives_checkmate"] is True
    assert facts_mate["played_gives_checkmate"] is False


def test_illegal_move_raises_value_error() -> None:
    board = chess.Board()
    with pytest.raises(ValueError):
        move_facts(board, played="e2e5", best="e2e4", pv=[])
