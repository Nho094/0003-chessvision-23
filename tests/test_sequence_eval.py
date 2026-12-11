"""Kiểm thử đánh giá chuỗi nước đi trong experiments/sequence_eval.py (CPU, nhanh)."""

from __future__ import annotations

import chess
import numpy as np
import pytest

from chessvision.decoder import board_to_states
from experiments.sequence_eval import sequence_move_accuracy


def _probs_from_fen(fen: str, noise: float = 0.05, rng: np.random.Generator | None = None) -> np.ndarray:
    """Tạo ma trận xác suất (64, 3) từ nhãn one-hot của FEN cộng nhiễu nhẹ."""
    states = board_to_states(chess.Board(fen))
    probs = np.eye(3, dtype=np.float64)[states]
    if noise > 0.0:
        gen = rng if rng is not None else np.random.default_rng(0)
        probs = probs + gen.uniform(0.0, noise, size=probs.shape)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return probs


def _build_sequence(
    start_fen: str,
    uci_moves: list[str],
    game_id: int,
    start_index: int = 0,
    noise: float = 0.05,
    rng: np.random.Generator | None = None,
) -> tuple[list[np.ndarray], list[dict]]:
    board = chess.Board(start_fen)
    probs_list = [_probs_from_fen(board.fen(), noise=noise, rng=rng)]
    images = [{"game_id": game_id, "move_index": start_index, "fen": board.fen()}]
    for step, uci in enumerate(uci_moves, start=1):
        board.push_uci(uci)
        probs_list.append(_probs_from_fen(board.fen(), noise=noise, rng=rng))
        images.append({"game_id": game_id, "move_index": start_index + step, "fen": board.fen()})
    return probs_list, images


def test_sequence_eval_groups_sorts_and_ignores_gaps() -> None:
    rng = np.random.default_rng(42)
    p1, imgs1 = _build_sequence(chess.STARTING_FEN, ["e2e4", "e7e5", "g1f3"], game_id=1, rng=rng)
    p2, imgs2 = _build_sequence(chess.STARTING_FEN, ["d2d4", "d7d5"], game_id=2, rng=rng)

    # Thêm ảnh có khoảng nhảy move_index (không liên tiếp) ở game 2
    b_gap = chess.Board(imgs2[-1]["fen"])
    b_gap.push_uci("c2c4")
    p2.append(_probs_from_fen(b_gap.fen(), noise=0.05, rng=rng))
    imgs2.append({"game_id": 2, "move_index": 5, "fen": b_gap.fen()})

    # Xáo trộn thứ tự đầu vào để kiểm tra nhóm theo game_id và sắp xếp theo move_index
    all_probs = p1 + p2
    all_imgs = imgs1 + imgs2
    order = [4, 1, 6, 0, 5, 2, 3, 7]
    shuffled_probs = np.stack([all_probs[i] for i in order], axis=0)
    shuffled_imgs = [all_imgs[i] for i in order]

    res = sequence_move_accuracy(shuffled_probs, shuffled_imgs)
    assert res["pairs"] == 5
    assert res["skipped"] == 0
    assert res["move_accuracy"] == pytest.approx(1.0)
    assert res["uncertain_rate"] == pytest.approx(0.0)
    assert res["wrong_rate"] == pytest.approx(0.0)
    assert "castling_accuracy" not in res
    assert "en_passant_accuracy" not in res
    assert "promotion_accuracy" not in res


def test_sequence_eval_special_moves() -> None:
    rng = np.random.default_rng(7)
    # Nhập thành cánh vua (Trắng)
    p_castle, i_castle = _build_sequence(
        "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
        ["e1g1"],
        game_id=10,
        rng=rng,
    )
    # Bắt tốt qua đường (Trắng: e5xd6)
    p_ep, i_ep = _build_sequence(
        "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
        ["e5d6"],
        game_id=11,
        rng=rng,
    )
    # Phong cấp hậu (Trắng: e7e8q)
    p_promo, i_promo = _build_sequence(
        "7k/4P3/8/8/8/8/8/4K3 w - - 0 1",
        ["e7e8q"],
        game_id=12,
        rng=rng,
    )

    probs = np.stack(p_castle + p_ep + p_promo, axis=0)
    images = i_castle + i_ep + i_promo

    res = sequence_move_accuracy(probs, images)
    assert res["pairs"] == 3
    assert res["skipped"] == 0
    assert res["move_accuracy"] == pytest.approx(1.0)
    assert res["castling_accuracy"] == pytest.approx(1.0)
    assert res["en_passant_accuracy"] == pytest.approx(1.0)
    assert res["promotion_accuracy"] == pytest.approx(1.0)


def test_sequence_eval_uncertain_wrong_and_no_error_accumulation() -> None:
    rng = np.random.default_rng(123)
    probs_list, images = _build_sequence(
        chess.STARTING_FEN,
        ["e2e4", "e7e5", "g1f3"],
        game_id=1,
        noise=0.05,
        rng=rng,
    )

    # Cặp 1 (e2e4): đưa xác suất của nước sai (d2d4) -> wrong, không ảnh hưởng cặp 2
    b_wrong = chess.Board(chess.STARTING_FEN)
    b_wrong.push_uci("d2d4")
    probs_list[1] = _probs_from_fen(b_wrong.fen(), noise=0.02, rng=rng)

    # Cặp 2 (e7e5): xác suất đồng đều -> uncertain
    probs_list[2] = np.full((64, 3), 1.0 / 3.0, dtype=np.float64)

    # Cặp 3 (g1f3): giữ nguyên sạch -> đúng (chứng minh không tích lũy lỗi từ cặp 1-2)
    res = sequence_move_accuracy(np.stack(probs_list, axis=0), images)
    assert res["pairs"] == 3
    assert res["skipped"] == 0
    assert res["move_accuracy"] == pytest.approx(1.0 / 3.0)
    assert res["uncertain_rate"] == pytest.approx(1.0 / 3.0)
    assert res["wrong_rate"] == pytest.approx(1.0 / 3.0)


def test_sequence_eval_counts_skipped_unreachable_transition() -> None:
    rng = np.random.default_rng(9)
    b0 = chess.Board(chess.STARTING_FEN)
    b_bad = chess.Board(chess.STARTING_FEN)
    b_bad.push_uci("e2e4")
    b_bad.push_uci("e7e5")  # nhảy 2 nước trong 1 bước move_index -> không có nước hợp lệ nào khớp

    probs = np.stack(
        [
            _probs_from_fen(b0.fen(), rng=rng),
            _probs_from_fen(b_bad.fen(), rng=rng),
        ],
        axis=0,
    )
    images = [
        {"game_id": 1, "move_index": 0, "fen": b0.fen()},
        {"game_id": 1, "move_index": 1, "fen": b_bad.fen()},
    ]

    res = sequence_move_accuracy(probs, images)
    assert res["pairs"] == 0
    assert res["skipped"] == 1
    assert res["move_accuracy"] == 0.0
    assert res["uncertain_rate"] == 0.0
    assert res["wrong_rate"] == 0.0


def test_sequence_eval_validates_shapes() -> None:
    with pytest.raises(ValueError):
        sequence_move_accuracy(np.zeros((2, 64, 2)), [{}, {}])
    with pytest.raises(ValueError):
        sequence_move_accuracy(np.zeros((2, 64, 3)), [{}])
