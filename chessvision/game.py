from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

try:
    import chess
except ImportError:  # shortcut: cho phép chạy test trên môi trường chưa cài python-chess
    chess = None

QUEEN_PIECE_TYPE = chess.QUEEN if chess is not None else 5
_SQ_IDX = np.arange(64)

DecodeStatus = Literal["ok", "uncertain", "no_change"]
TrackStatus = Literal["stable", "moving", "hand"]


@dataclass(frozen=True)
class DecodeResult:
    move: Any | None
    score: float
    margin: float
    status: DecodeStatus


@dataclass(frozen=True)
class TrackResult:
    status: TrackStatus
    frame: np.ndarray | None
    changed_squares: np.ndarray


def _board_state(board: Any) -> np.ndarray:
    """Chuyển trạng thái bàn cờ sang mảng 64 phần tử: 0=trống, 1=trắng, 2=đen."""
    state = np.zeros(64, dtype=np.int8)
    for sq in range(64):
        piece = board.piece_at(sq)
        if piece is not None:
            state[sq] = 1 if piece.color else 2
    return state


class MoveDecoder:
    """Giải mã nước đi hợp lệ khớp nhất với ma trận xác suất 3 lớp (64, 3)."""

    def __init__(
        self,
        margin_threshold: float = 1.0,
        default_promotion: int = QUEEN_PIECE_TYPE,
        eps: float = 1e-9,
    ) -> None:
        self.margin_threshold = margin_threshold
        self.default_promotion = default_promotion
        self.eps = eps

    def decode(
        self,
        board: Any,
        probs: np.ndarray,
        promotion: int | None = None,
    ) -> DecodeResult:
        p = np.asarray(probs, dtype=np.float64)
        if p.shape != (64, 3):
            raise ValueError(f"probs must have shape (64, 3), got {p.shape}")

        promo = self.default_promotion if promotion is None else promotion
        log_p = np.log(np.clip(p, self.eps, 1.0))

        # Ứng viên "không có nước đi" (giữ nguyên thế cờ hiện tại)
        candidates: list[tuple[float, Any | None]] = [
            (float(log_p[_SQ_IDX, _board_state(board)].sum()), None)
        ]

        for move in board.legal_moves:
            if move.promotion is not None and move.promotion != promo:
                continue
            board.push(move)
            try:
                score = float(log_p[_SQ_IDX, _board_state(board)].sum())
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
        return DecodeResult(move=best_move, score=best_score, margin=margin, status="ok")


def _to_gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame.astype(np.float32)
    if frame.ndim == 3 and frame.shape[2] == 3:
        return frame.astype(np.float32).mean(axis=2)
    raise ValueError(f"frame must have shape (H, W) or (H, W, 3), got {frame.shape}")


def _square_diffs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Tính sai khác trung bình theo từng ô (thứ tự chess.SQUARES: a1=0 .. h8=63)."""
    h, w = a.shape
    cell_h, cell_w = h / 8.0, w / 8.0
    diff = np.abs(a - b)
    out = np.empty(64, dtype=np.float32)
    for sq in range(64):
        rank, file_idx = divmod(sq, 8)
        row = 7 - rank
        y0, y1 = int(round(row * cell_h)), int(round((row + 1) * cell_h))
        x0, x1 = int(round(file_idx * cell_w)), int(round((file_idx + 1) * cell_w))
        out[sq] = float(diff[y0:y1, x0:x1].mean())
    return out


class BoardTracker:
    """Phát hiện khung bàn cờ ổn định và loại khung có tay che."""

    def __init__(
        self,
        stable_frames: int = 3,
        motion_threshold: float = 2.0,
        square_diff_threshold: float = 10.0,
        max_changed_squares: int = 6,
    ) -> None:
        if stable_frames < 1:
            raise ValueError("stable_frames must be >= 1")
        self.stable_frames = stable_frames
        self.motion_threshold = motion_threshold
        self.square_diff_threshold = square_diff_threshold
        self.max_changed_squares = max_changed_squares
        self._prev_gray: np.ndarray | None = None
        self._last_stable: np.ndarray | None = None
        self._stable_count: int = 0

    def reset(self) -> None:
        self._prev_gray = None
        self._last_stable = None
        self._stable_count = 0

    def update(self, frame: np.ndarray) -> TrackResult:
        gray = _to_gray(frame)
        if self._prev_gray is not None and gray.shape != self._prev_gray.shape:
            raise ValueError(f"frame shape changed from {self._prev_gray.shape} to {gray.shape}")

        if self._last_stable is None:
            changed = np.ones(64, dtype=bool)
        else:
            changed = _square_diffs(gray, self._last_stable) > self.square_diff_threshold

        # Nhiều ô thay đổi hơn mức tối đa của một nước đi hợp lệ (nhập thành = 4 ô) -> tay che
        if self._last_stable is not None and int(changed.sum()) > self.max_changed_squares:
            self._prev_gray = gray
            self._stable_count = 0
            return TrackResult(status="hand", frame=None, changed_squares=changed)

        if self._prev_gray is None:
            self._stable_count = 1
        else:
            motion = float(np.abs(gray - self._prev_gray).mean())
            self._stable_count = self._stable_count + 1 if motion <= self.motion_threshold else 0

        self._prev_gray = gray

        if self._stable_count >= self.stable_frames:
            self._last_stable = gray
            return TrackResult(status="stable", frame=frame, changed_squares=changed)
        return TrackResult(status="moving", frame=None, changed_squares=changed)
