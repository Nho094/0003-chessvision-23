from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from chessvision.game import BoardTracker, MoveDecoder, QUEEN_PIECE_TYPE

try:
    import chess
except ImportError:
    chess = None


# --- Hỗ trợ chạy test cả khi môi trường chưa cài python-chess ---
@dataclass(frozen=True)
class _MockPiece:
    color: bool  # True = trắng, False = đen


@dataclass(frozen=True)
class _MockMove:
    from_square: int
    to_square: int
    promotion: int | None = None
    extra_remove: int | None = None
    extra_move: tuple[int, int] | None = None  # dùng cho nhập thành (xe đi cùng)

    def uci(self) -> str:
        files = "abcdefgh"
        f_str = f"{files[self.from_square % 8]}{self.from_square // 8 + 1}"
        t_str = f"{files[self.to_square % 8]}{self.to_square // 8 + 1}"
        promo_map = {5: "q", 4: "r", 3: "b", 2: "n"}
        return f"{f_str}{t_str}{promo_map.get(self.promotion, '')}"


class _MockBoard:
    def __init__(self, pieces: dict[int, bool], legal_moves: list[_MockMove]) -> None:
        self._pieces = {sq: _MockPiece(c) for sq, c in pieces.items()}
        self.legal_moves = list(legal_moves)
        self._stack: list[dict[int, _MockPiece]] = []

    def piece_at(self, sq: int) -> _MockPiece | None:
        return self._pieces.get(sq)

    def push(self, move: _MockMove) -> None:
        self._stack.append(dict(self._pieces))
        piece = self._pieces.pop(move.from_square)
        if move.extra_remove is not None:
            self._pieces.pop(move.extra_remove, None)
        self._pieces[move.to_square] = piece
        if move.extra_move is not None:
            r_from, r_to = move.extra_move
            self._pieces[r_to] = self._pieces.pop(r_from)

    def pop(self) -> None:
        self._pieces = self._stack.pop()


def _sq(name: str) -> int:
    return (int(name[1]) - 1) * 8 + (ord(name[0]) - ord("a"))


def _probs_from_board(board, conf: float = 0.96, noise: np.ndarray | None = None) -> np.ndarray:
    other = (1.0 - conf) / 2.0
    probs = np.full((64, 3), other, dtype=np.float64)
    for sq in range(64):
        piece = board.piece_at(sq)
        cls = 0 if piece is None else (1 if piece.color else 2)
        probs[sq, cls] = conf
    if noise is not None:
        probs = np.clip(probs + noise, 1e-4, 1.0)
        probs /= probs.sum(axis=1, keepdims=True)
    return probs


def _make_scenario(kind: str):
    """Trả về (board, target_uci) cho từng tình huống cờ."""
    if chess is not None:
        if kind == "normal":
            return chess.Board(), "e2e4"
        if kind == "capture":
            return chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"), "e4d5"
        if kind == "castle_k":
            return chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"), "e1g1"
        if kind == "castle_q":
            return chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"), "e1c1"
        if kind == "en_passant":
            return chess.Board("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"), "e5f6"
        if kind == "promotion":
            return chess.Board("k7/4P3/8/8/8/8/8/4K3 w - - 0 1"), "e7e8q"

    if kind == "normal":
        b = _MockBoard(
            {_sq("e2"): True, _sq("d2"): True, _sq("e7"): False},
            [_MockMove(_sq("e2"), _sq("e4")), _MockMove(_sq("e2"), _sq("e3")), _MockMove(_sq("d2"), _sq("d4"))],
        )
        return b, "e2e4"
    if kind == "capture":
        b = _MockBoard(
            {_sq("e4"): True, _sq("d5"): False, _sq("e1"): True},
            [_MockMove(_sq("e4"), _sq("d5")), _MockMove(_sq("e4"), _sq("e5"))],
        )
        return b, "e4d5"
    if kind == "castle_k":
        b = _MockBoard(
            {_sq("e1"): True, _sq("h1"): True, _sq("a1"): True, _sq("e8"): False},
            [
                _MockMove(_sq("e1"), _sq("g1"), extra_move=(_sq("h1"), _sq("f1"))),
                _MockMove(_sq("e1"), _sq("c1"), extra_move=(_sq("a1"), _sq("d1"))),
                _MockMove(_sq("e1"), _sq("f1")),
            ],
        )
        return b, "e1g1"
    if kind == "castle_q":
        b = _MockBoard(
            {_sq("e1"): True, _sq("h1"): True, _sq("a1"): True, _sq("e8"): False},
            [
                _MockMove(_sq("e1"), _sq("g1"), extra_move=(_sq("h1"), _sq("f1"))),
                _MockMove(_sq("e1"), _sq("c1"), extra_move=(_sq("a1"), _sq("d1"))),
                _MockMove(_sq("e1"), _sq("d1")),
            ],
        )
        return b, "e1c1"
    if kind == "en_passant":
        b = _MockBoard(
            {_sq("e5"): True, _sq("f5"): False, _sq("d5"): False},
            [
                _MockMove(_sq("e5"), _sq("f6"), extra_remove=_sq("f5")),
                _MockMove(_sq("e5"), _sq("e6")),
            ],
        )
        return b, "e5f6"
    if kind == "promotion":
        b = _MockBoard(
            {_sq("e7"): True, _sq("e1"): True, _sq("a8"): False},
            [
                _MockMove(_sq("e7"), _sq("e8"), promotion=5),
                _MockMove(_sq("e7"), _sq("e8"), promotion=4),
                _MockMove(_sq("e7"), _sq("e8"), promotion=3),
                _MockMove(_sq("e7"), _sq("e8"), promotion=2),
            ],
        )
        return b, "e7e8q"
    raise ValueError(kind)


def _find_move(board, uci: str):
    for m in board.legal_moves:
        if m.uci() == uci:
            return m
    raise AssertionError(f"Move {uci} not in legal_moves")


@pytest.mark.parametrize("kind", ["normal", "capture", "castle_k", "castle_q", "en_passant", "promotion"])
def test_decoder_legal_moves(kind: str) -> None:
    board, uci = _make_scenario(kind)
    target = _find_move(board, uci)

    board.push(target)
    probs = _probs_from_board(board)
    board.pop()

    res = MoveDecoder(margin_threshold=1.0).decode(board, probs)
    assert res.status == "ok"
    assert res.move is not None
    assert res.move.uci() == uci
    assert res.margin > 1.0


def test_decoder_promotion_override() -> None:
    board, _ = _make_scenario("promotion")
    target_n = _find_move(board, "e7e8n")

    board.push(target_n)
    probs = _probs_from_board(board)
    board.pop()

    knight_type = chess.KNIGHT if chess is not None else 2
    res = MoveDecoder(default_promotion=QUEEN_PIECE_TYPE).decode(board, probs, promotion=knight_type)
    assert res.status == "ok"
    assert res.move.uci() == "e7e8n"


def test_decoder_no_change() -> None:
    board, _ = _make_scenario("normal")
    probs = _probs_from_board(board)
    res = MoveDecoder(margin_threshold=1.0).decode(board, probs)
    assert res.status == "no_change"
    assert res.move is None


def test_decoder_moderate_and_heavy_noise() -> None:
    board, uci = _make_scenario("normal")
    target = _find_move(board, uci)

    board.push(target)
    rng = np.random.default_rng(42)
    moderate = _probs_from_board(board, conf=0.75, noise=rng.normal(0.0, 0.05, size=(64, 3)))
    board.pop()

    decoder = MoveDecoder(margin_threshold=1.0)
    res_ok = decoder.decode(board, moderate)
    assert res_ok.status == "ok"
    assert res_ok.move.uci() == uci

    # Nhiễu nặng gần phân bố đều -> biên độ thấp -> uncertain
    heavy = np.full((64, 3), 1.0 / 3.0, dtype=np.float64)
    res_uncertain = decoder.decode(board, heavy)
    assert res_uncertain.status == "uncertain"
    assert res_uncertain.move is None


def test_decoder_invalid_shape() -> None:
    board, _ = _make_scenario("normal")
    with pytest.raises(ValueError):
        MoveDecoder().decode(board, np.zeros((64, 2)))


# --- BoardTracker tests với ảnh tổng hợp ---
def _draw_board(size: int = 256) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    cell = size // 8
    for r in range(8):
        for c in range(8):
            val = 210 if (r + c) % 2 == 0 else 60
            img[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = val
    return img


def _paint_square(img: np.ndarray, sq_name: str, color: tuple[int, int, int]) -> None:
    sq = _sq(sq_name)
    rank, file_idx = divmod(sq, 8)
    row = 7 - rank
    cell = img.shape[0] // 8
    img[row * cell + 4 : (row + 1) * cell - 4, file_idx * cell + 4 : (file_idx + 1) * cell - 4] = color


def test_tracker_stable_hand_and_move() -> None:
    tracker = BoardTracker(stable_frames=3, motion_threshold=2.0, square_diff_threshold=10.0, max_changed_squares=6)
    base = _draw_board(256)
    _paint_square(base, "e2", (250, 250, 250))

    # 2 khung đầu đang ổn định dần, khung thứ 3 đạt trạng thái stable
    assert tracker.update(base).status == "moving"
    assert tracker.update(base).status == "moving"
    res = tracker.update(base)
    assert res.status == "stable"
    assert res.frame is not None

    # Không đổi -> tiếp tục stable, không có ô nào thay đổi
    res_same = tracker.update(base)
    assert res_same.status == "stable"
    assert not res_same.changed_squares.any()

    # Tay che một mảng lớn (> 6 ô) -> hand
    hand_frame = base.copy()
    hand_frame[64:192, 64:192] = (180, 120, 90)
    res_hand = tracker.update(hand_frame)
    assert res_hand.status == "hand"
    assert res_hand.frame is None

    # Tay rút ra sau khi đi nước e2 -> e4 (chỉ đổi đúng 2 ô)
    after = _draw_board(256)
    _paint_square(after, "e4", (250, 250, 250))
    assert tracker.update(after).status == "moving"
    assert tracker.update(after).status == "moving"
    assert tracker.update(after).status == "moving"
    res_after = tracker.update(after)
    assert res_after.status == "stable"
    assert set(np.flatnonzero(res_after.changed_squares).tolist()) == {_sq("e2"), _sq("e4")}


def test_tracker_reset_and_validation() -> None:
    tracker = BoardTracker(stable_frames=2)
    f = _draw_board(128)
    assert tracker.update(f).status == "moving"
    assert tracker.update(f).status == "stable"

    tracker.reset()
    assert tracker.update(f).status == "moving"

    with pytest.raises(ValueError):
        tracker.update(_draw_board(256))
