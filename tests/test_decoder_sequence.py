from __future__ import annotations

import chess
import numpy as np

from chessvision.decoder import MoveDecoder, board_to_states


def _probs_from_board(board: chess.Board, conf: float = 0.96) -> np.ndarray:
    """Tạo ma trận xác suất (64, 3) sạch tương ứng với trạng thái bàn cờ."""
    states = board_to_states(board)
    other = (1.0 - conf) / 2.0
    probs = np.full((64, 3), other, dtype=np.float64)
    probs[np.arange(64), states] = conf
    return probs


def _probs_after_moves(board: chess.Board, ucis: list[str], conf: float = 0.96) -> np.ndarray:
    """Tạo xác suất cho thế cờ sau khi đi chuỗi nước UCI hợp lệ."""
    nxt = board.copy()
    for uci in ucis:
        nxt.push(chess.Move.from_uci(uci))
    return _probs_from_board(nxt, conf=conf)


def test_decode_sequence_selects_two_ply_without_mutating_board() -> None:
    board = chess.Board()
    fen_before = board.fen()
    decoder = MoveDecoder(margin_threshold=1.0)
    probs = _probs_after_moves(board, ["e2e4", "e7e5"])

    res = decoder.decode_sequence(board, probs, max_plies=2)

    assert res.status == "ok"
    assert res.moves == (chess.Move.from_uci("e2e4"), chess.Move.from_uci("e7e5"))
    assert res.move == chess.Move.from_uci("e7e5")
    assert res.margin >= 1.0
    assert board.fen() == fen_before


def test_decode_sequence_selects_one_ply_when_single_move_occurred() -> None:
    board = chess.Board()
    fen_before = board.fen()
    decoder = MoveDecoder(margin_threshold=1.0)
    probs = _probs_after_moves(board, ["d2d4"])

    res = decoder.decode_sequence(board, probs, max_plies=2)

    assert res.status == "ok"
    assert res.moves == (chess.Move.from_uci("d2d4"),)
    assert res.move == chess.Move.from_uci("d2d4")
    assert board.fen() == fen_before


def test_decode_sequence_returns_uncertain_on_uniform_noise() -> None:
    board = chess.Board()
    decoder = MoveDecoder(margin_threshold=1.0)
    uniform = np.full((64, 3), 1.0 / 3.0, dtype=np.float64)

    res = decoder.decode_sequence(board, uniform, max_plies=2)

    assert res.status == "uncertain"
    assert res.move is None
    assert res.moves == ()
    assert res.margin < decoder.margin_threshold


def test_decode_populates_moves_field() -> None:
    board = chess.Board()
    decoder = MoveDecoder(margin_threshold=1.0)

    res_ok = decoder.decode(board, _probs_after_moves(board, ["e2e4"]))
    assert res_ok.status == "ok"
    assert res_ok.moves == (chess.Move.from_uci("e2e4"),)

    res_same = decoder.decode(board, _probs_from_board(board))
    assert res_same.status == "no_change"
    assert res_same.moves == ()
