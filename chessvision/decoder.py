from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import chess
import numpy as np

DecodeStatus = Literal["ok", "uncertain", "no_change"]
_VALID_PROMOTIONS = (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
_SQUARES = np.arange(64)


@dataclass(frozen=True)
class DecodeResult:
    """Kết quả giải mã nước đi từ ma trận xác suất 64x3."""

    move: chess.Move | None
    score: float
    margin: float
    status: DecodeStatus
    moves: tuple[chess.Move, ...] = ()


def board_to_states(board: chess.Board) -> np.ndarray:
    """Chuyển thế cờ sang mảng 64 ô theo thứ tự chess.SQUARES: 0=trống, 1=trắng, 2=đen."""
    states = np.zeros(64, dtype=np.int8)
    for sq in range(64):
        piece = board.piece_at(sq)
        if piece is not None:
            states[sq] = 1 if piece.color == chess.WHITE else 2
    return states


class MoveDecoder:
    """Chọn nước đi hợp lệ khớp nhất với ma trận xác suất 3 lớp (64, 3)."""

    def __init__(
        self,
        margin_threshold: float = 1.0,
        default_promotion: int = chess.QUEEN,
        eps: float = 1e-9,
    ) -> None:
        if margin_threshold < 0.0:
            raise ValueError(f"margin_threshold must be non-negative, got {margin_threshold}")
        if default_promotion not in _VALID_PROMOTIONS:
            raise ValueError(f"invalid default_promotion: {default_promotion}")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")

        self.margin_threshold = float(margin_threshold)
        self.default_promotion = default_promotion
        self.eps = float(eps)

    def _prepare_log_probs(self, P: np.ndarray) -> np.ndarray:
        """Kiểm tra ma trận xác suất (64, 3) và chuyển sang log-xác suất."""
        probs = np.asarray(P, dtype=np.float64)
        if probs.shape != (64, 3):
            raise ValueError(f"P must have shape (64, 3), got {probs.shape}")
        if not np.all(np.isfinite(probs)):
            raise ValueError("P must contain only finite values")
        return np.log(np.clip(probs, self.eps, 1.0))

    def decode(
        self,
        board: chess.Board,
        P: np.ndarray,
        promotion: int | None = None,
    ) -> DecodeResult:
        """Thử mọi nước hợp lệ và ứng viên không đổi, trả về DecodeResult."""
        log_p = self._prepare_log_probs(P)

        promo = self.default_promotion if promotion is None else promotion
        if promo not in _VALID_PROMOTIONS:
            raise ValueError(f"invalid promotion piece type: {promo}")

        # Ứng viên "không có nước đi" (bàn cờ giữ nguyên)
        candidates: list[tuple[float, chess.Move | None]] = [
            (float(log_p[_SQUARES, board_to_states(board)].sum()), None)
        ]

        for move in board.legal_moves:
            # Lọc 1 loại quân phong cấp vì 4 nước phong cấp cho cùng trạng thái 3 lớp
            if move.promotion is not None and move.promotion != promo:
                continue
            board.push(move)
            try:
                score = float(log_p[_SQUARES, board_to_states(board)].sum())
            finally:
                board.pop()
            candidates.append((score, move))

        candidates.sort(key=lambda item: item[0], reverse=True)
        best_score, best_move = candidates[0]
        margin = best_score - candidates[1][0] if len(candidates) > 1 else float("inf")

        if margin < self.margin_threshold:
            return DecodeResult(move=None, score=best_score, margin=margin, status="uncertain")
        if best_move is None:
            return DecodeResult(move=None, score=best_score, margin=margin, status="no_change")
        return DecodeResult(
            move=best_move,
            score=best_score,
            margin=margin,
            status="ok",
            moves=(best_move,),
        )

    def decode_sequence(
        self,
        board: chess.Board,
        P: np.ndarray,
        max_plies: int = 2,
    ) -> DecodeResult:
        """Thử chuỗi nước hợp lệ dài 0..max_plies, trả về DecodeResult với moves tốt nhất."""
        if max_plies < 1:
            raise ValueError(f"max_plies must be >= 1, got {max_plies}")
        log_p = self._prepare_log_probs(P)

        promo_rank = {
            self.default_promotion: 0,
            chess.QUEEN: 1,
            chess.KNIGHT: 2,
            chess.ROOK: 3,
            chess.BISHOP: 4,
        }
        # Gộp các chuỗi chỉ khác nhau ở loại quân phong cấp (cho cùng trạng thái 3 lớp cuối) để không triệt tiêu margin
        by_final_state: dict[bytes, tuple[float, tuple[int, ...], tuple[chess.Move, ...]]] = {
            board_to_states(board).tobytes(): (
                float(log_p[_SQUARES, board_to_states(board)].sum()),
                (),
                (),
            )
        }

        def _seq_promo_priority(seq: tuple[chess.Move, ...]) -> tuple[int, ...]:
            return tuple(promo_rank.get(m.promotion, 0) if m.promotion is not None else 0 for m in seq)

        def _search(prefix: tuple[chess.Move, ...], depth: int) -> None:
            for move in board.legal_moves:
                if (
                    depth == max_plies
                    and move.promotion is not None
                    and move.promotion != self.default_promotion
                ):
                    continue
                seq = (*prefix, move)
                board.push(move)
                try:
                    st = board_to_states(board)
                    sc = float(log_p[_SQUARES, st].sum())
                    prio = _seq_promo_priority(seq)
                    key = st.tobytes()
                    prev = by_final_state.get(key)
                    if prev is None or sc > prev[0] + 1e-9 or (abs(sc - prev[0]) <= 1e-9 and prio < prev[1]):
                        by_final_state[key] = (sc, prio, seq)
                    if depth < max_plies:
                        _search(seq, depth + 1)
                finally:
                    board.pop()

        _search((), 1)

        candidates = [(sc, seq) for sc, _, seq in by_final_state.values()]
        candidates.sort(key=lambda item: item[0], reverse=True)
        best_score, best_seq = candidates[0]
        margin = best_score - candidates[1][0] if len(candidates) > 1 else float("inf")
        required_margin = self.margin_threshold * max(1, len(best_seq))

        if margin < required_margin:
            return DecodeResult(move=None, score=best_score, margin=margin, status="uncertain")
        if not best_seq:
            return DecodeResult(move=None, score=best_score, margin=margin, status="no_change")
        return DecodeResult(
            move=best_seq[-1],
            score=best_score,
            margin=margin,
            status="ok",
            moves=best_seq,
        )
