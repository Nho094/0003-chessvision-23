"""Trích xuất sự kiện kiểm chứng được bằng python-chess cho một nước đi."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import chess

PIECE_VALUES: dict[chess.PieceType, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


def _parse_move(board: chess.Board, move: chess.Move | str) -> chess.Move:
    """Chuyển nước đi (Move, UCI hoặc SAN) sang chess.Move và kiểm tra hợp lệ."""
    if isinstance(move, chess.Move):
        parsed = move
    else:
        text = move.strip()
        try:
            parsed = chess.Move.from_uci(text)
            if parsed not in board.legal_moves:
                parsed = board.parse_san(text)
        except ValueError:
            parsed = board.parse_san(text)

    if parsed not in board.legal_moves:
        raise ValueError(f"Nước đi không hợp lệ trên thế cờ: {move}")
    return parsed


def _material_balance(board: chess.Board, color: chess.Color) -> int:
    """Tính chênh lệch chất theo góc nhìn của bên `color`."""
    total = 0
    for piece_type, value in PIECE_VALUES.items():
        if value == 0:
            continue
        total += value * len(board.pieces(piece_type, color))
        total -= value * len(board.pieces(piece_type, not color))
    return total


def _apply_line(board: chess.Board, moves: Sequence[chess.Move | str]) -> chess.Board:
    """Đi lần lượt các nước hợp lệ trên bản sao bàn cờ, dừng khi gặp nước không hợp lệ."""
    cur = board.copy()
    for raw in moves:
        try:
            mv = _parse_move(cur, raw)
        except ValueError:
            break
        cur.push(mv)
    return cur


def _find_hanging_pieces(board: chess.Board, color: chess.Color) -> list[dict[str, str]]:
    """Tìm các quân (trừ vua) của `color` đang bị đối phương tấn công và không có quân bảo vệ."""
    opponent = not color
    hanging: list[dict[str, str]] = []
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece is None or piece.color != color or piece.piece_type == chess.KING:
            continue
        if board.is_attacked_by(opponent, sq) and not board.is_attacked_by(color, sq):
            hanging.append(
                {
                    "square": chess.square_name(sq),
                    "piece": chess.piece_name(piece.piece_type),
                }
            )
    return hanging


def move_facts(
    board_before: chess.Board,
    played: chess.Move | str,
    best: chess.Move | str | None = None,
    pv: Sequence[chess.Move | str] | None = None,
) -> dict[str, Any]:
    """Trả về các sự kiện kiểm chứng được bằng python-chess, không suy đoán chiến thuật."""
    mover = board_before.turn
    played_mv = _parse_move(board_before, played)
    best_mv = _parse_move(board_before, best) if best is not None else None

    board_after_played = board_before.copy()
    board_after_played.push(played_mv)

    # Phân biệt pv đi tiếp sau `played` hay pv bắt đầu từ `board_before` (nhánh `best`).
    pv_list = list(pv) if pv else []
    played_end = board_after_played
    best_end = board_before.copy()
    if best_mv is not None:
        best_end.push(best_mv)

    if pv_list:
        first_is_after_played = False
        try:
            _parse_move(board_after_played, pv_list[0])
            first_is_after_played = True
        except ValueError:
            first_is_after_played = False

        if first_is_after_played:
            played_end = _apply_line(board_after_played, pv_list)
        else:
            best_end = _apply_line(board_before, pv_list)

    mat_before = _material_balance(board_before, mover)
    played_mat_delta = _material_balance(played_end, mover) - mat_before
    best_mat_delta = _material_balance(best_end, mover) - mat_before

    best_gives_checkmate = best_end.is_checkmate() and best_end.turn != mover

    return {
        "played_san": board_before.san(played_mv),
        "best_san": board_before.san(best_mv) if best_mv is not None else None,
        "played_is_capture": board_before.is_capture(played_mv),
        "played_gives_check": board_before.gives_check(played_mv),
        "played_gives_checkmate": board_after_played.is_checkmate(),
        "hanging_pieces": _find_hanging_pieces(board_after_played, mover),
        "played_material_delta": played_mat_delta,
        "best_material_delta": best_mat_delta,
        "material_diff_vs_best": played_mat_delta - best_mat_delta,
        "best_gives_checkmate": best_gives_checkmate,
        "best_wins_material": best_mat_delta > 0,
    }
