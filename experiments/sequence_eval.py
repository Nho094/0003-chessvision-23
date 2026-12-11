"""Đánh giá độ chính xác giải mã nước đi trên chuỗi khung hình theo từng ván."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import chess
import numpy as np

from chessvision.decoder import MoveDecoder


def _find_unique_legal_move(board: chess.Board, target_board_fen: str) -> chess.Move | None:
    """Tìm nước đi hợp lệ duy nhất tạo ra bố cục quân khớp target_board_fen."""
    matched: chess.Move | None = None
    for move in board.legal_moves:
        board.push(move)
        try:
            is_match = board.board_fen() == target_board_fen
        finally:
            board.pop()
        if is_match:
            if matched is not None:
                return None  # Mơ hồ: có nhiều hơn 1 nước hợp lệ khớp
            matched = move
    return matched


def sequence_move_accuracy(
    probs: np.ndarray,
    images: Sequence[Mapping[str, Any]],
    decoder: MoveDecoder | None = None,
) -> dict[str, float | int]:
    """Tính độ chính xác giải mã nước đi trên các cặp khung liên tiếp theo game_id và move_index."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    if probs_arr.ndim != 3 or probs_arr.shape[1:] != (64, 3):
        raise ValueError(f"probs must have shape (N, 64, 3), got {probs_arr.shape}")
    if len(images) != probs_arr.shape[0]:
        raise ValueError(
            f"images length ({len(images)}) must match probs length ({probs_arr.shape[0]})"
        )

    move_decoder = decoder if decoder is not None else MoveDecoder()

    # Nhóm ảnh theo game_id kèm chỉ số gốc trong probs
    by_game: dict[Any, list[tuple[int, int, Mapping[str, Any]]]] = defaultdict(list)
    for idx, img in enumerate(images):
        game_id = img.get("game_id")
        move_index = img.get("move_index")
        if game_id is None or move_index is None or isinstance(move_index, bool):
            continue
        by_game[game_id].append((int(move_index), idx, img))

    pairs = 0
    skipped = 0
    correct = 0
    uncertain = 0
    wrong = 0

    special_totals = {"castling": 0, "en_passant": 0, "promotion": 0}
    special_correct = {"castling": 0, "en_passant": 0, "promotion": 0}

    for entries in by_game.values():
        entries.sort(key=lambda item: item[0])
        for (prev_mi, _, prev_img), (next_mi, next_idx, next_img) in zip(entries, entries[1:]):
            if next_mi - prev_mi != 1:
                continue

            prev_fen = prev_img.get("fen")
            next_fen = next_img.get("fen")
            if not isinstance(prev_fen, str) or not isinstance(next_fen, str) or not next_fen.strip():
                skipped += 1
                continue

            try:
                board = chess.Board(prev_fen)
            except ValueError:
                skipped += 1
                continue

            target_placement = next_fen.split()[0]
            gt_move = _find_unique_legal_move(board, target_placement)
            if gt_move is None:
                skipped += 1
                continue

            pairs += 1
            is_castling = board.is_castling(gt_move)
            is_ep = board.is_en_passant(gt_move)
            is_promo = gt_move.promotion is not None

            res = move_decoder.decode(board, probs_arr[next_idx])
            is_correct = res.status == "ok" and res.move == gt_move

            if is_correct:
                correct += 1
            elif res.status == "uncertain":
                uncertain += 1
            else:
                wrong += 1

            if is_castling:
                special_totals["castling"] += 1
                if is_correct:
                    special_correct["castling"] += 1
            if is_ep:
                special_totals["en_passant"] += 1
                if is_correct:
                    special_correct["en_passant"] += 1
            if is_promo:
                special_totals["promotion"] += 1
                if is_correct:
                    special_correct["promotion"] += 1

    result: dict[str, float | int] = {
        "move_accuracy": correct / pairs if pairs else 0.0,
        "uncertain_rate": uncertain / pairs if pairs else 0.0,
        "wrong_rate": wrong / pairs if pairs else 0.0,
        "skipped": skipped,
        "pairs": pairs,
    }
    for key in ("castling", "en_passant", "promotion"):
        if special_totals[key] > 0:
            result[f"{key}_accuracy"] = special_correct[key] / special_totals[key]
    return result
