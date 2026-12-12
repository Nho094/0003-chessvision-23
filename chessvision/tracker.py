from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Sequence

import chess
import cv2
import numpy as np
import torch

from .board_warp import DEFAULT_CORNER_ORDER, validate_corner_order
from .decoder import DecodeResult, MoveDecoder
from .squares import orient_board, square_crop_box

TrackerStatus = Literal["ok", "uncertain", "no_change", "hand", "unstable", "noisy", "lost"]
ClassifyFn = Callable[[torch.Tensor], np.ndarray]


@dataclass(frozen=True)
class TrackResult:
    """Kết quả theo dõi một khung hình bàn cờ đã warp."""

    status: TrackerStatus
    stable: bool
    hand_detected: bool
    changed_squares: tuple[int, ...]
    probs: np.ndarray | None
    decode: DecodeResult | None
    frame_diff: float


def _to_gray_float(frame: np.ndarray, white_side: str = "bottom") -> np.ndarray:
    """Chuyển ảnh bàn cờ về ảnh xám float32 (0..255) đã xoay đúng hướng."""
    if frame.ndim == 3 and frame.shape[2] == 3:
        gray = cv2.cvtColor(orient_board(frame, white_side), cv2.COLOR_RGB2GRAY)
    elif frame.ndim == 2:
        gray = orient_board(frame, white_side)
    else:
        raise ValueError(f"frame must have shape (H, W) or (H, W, 3), got {frame.shape}")

    arr = gray.astype(np.float32, copy=False)
    if np.issubdtype(gray.dtype, np.floating) and float(arr.max(initial=0.0)) <= 1.0:
        return arr * 255.0
    return arr


def estimate_noise(gray: np.ndarray) -> float:
    """Ước lượng nhiễu cao tần bằng độ lệch trung bình so với lọc trung vị 3x3."""
    u8 = np.clip(gray, 0.0, 255.0).astype(np.uint8)
    blurred = cv2.medianBlur(u8, 3).astype(np.float32)
    return float(np.abs(gray - blurred).mean())


def square_diffs(gray_a: np.ndarray, gray_b: np.ndarray) -> np.ndarray:
    """Tính độ lệch tuyệt đối trung bình của 64 ô theo thứ tự chess.SQUARES."""
    if gray_a.shape != gray_b.shape or gray_a.ndim != 2:
        raise ValueError(f"expected matching 2D grayscale arrays, got {gray_a.shape} vs {gray_b.shape}")

    diff = np.abs(gray_a - gray_b)
    h, w = diff.shape
    if h % 8 == 0 and w % 8 == 0:
        grid = diff.reshape(8, h // 8, 8, w // 8).mean(axis=(1, 3))
        # Hàng 0 là rank 8 (a8..h8), đảo ngược trục hàng để khớp chess.SQUARES (a1=0..h8=63)
        return np.ascontiguousarray(grid[::-1, :].reshape(64), dtype=np.float32)

    out = np.empty(64, dtype=np.float32)
    for sq in range(64):
        f, r = sq & 7, 7 - (sq >> 3)
        out[sq] = float(diff[(r * h) // 8 : ((r + 1) * h) // 8, (f * w) // 8 : ((f + 1) * w) // 8].mean())
    return out


def _slice_selected_squares(
    board_img: np.ndarray,
    squares: Sequence[int],
    margin: float = 0.2,
    extra_top: float = 0.0,
    tile_size: int = 64,
    white_side: str = "bottom",
    corner_order: Sequence[str] = DEFAULT_CORNER_ORDER,
) -> torch.Tensor:
    """Chỉ cắt các ô cần phân loại lại thành tensor (K, 3, tile_size, tile_size) float32 [0, 1]."""
    if board_img.ndim != 3 or board_img.shape[2] != 3:
        raise ValueError(f"board_img must have shape (H, W, 3), got {board_img.shape}")
    validate_corner_order(corner_order)

    oriented = orient_board(board_img, white_side)
    h, w, _ = oriented.shape
    crops = np.empty((len(squares), tile_size, tile_size, 3), dtype=oriented.dtype)
    for idx, sq in enumerate(squares):
        x0, y0, x1, y1 = square_crop_box(sq, w, h, margin=margin, extra_top=extra_top)
        crop = oriented[y0:y1, x0:x1]
        if crop.shape[0] != tile_size or crop.shape[1] != tile_size:
            crop = cv2.resize(crop, (tile_size, tile_size), interpolation=cv2.INTER_LINEAR)
        crops[idx] = crop

    if np.issubdtype(crops.dtype, np.integer):
        arr = crops.astype(np.float32) / 255.0
    else:
        arr = crops.astype(np.float32, copy=False)
        if float(arr.max(initial=0.0)) > 1.0:
            arr = arr / 255.0
    arr = np.clip(arr, np.float32(0.0), np.float32(1.0))
    return torch.from_numpy(np.ascontiguousarray(np.transpose(arr, (0, 3, 1, 2))))


class FrameTracker:
    """Theo dõi độ ổn định khung hình, phát hiện tay che và chỉ phân loại lại ô thay đổi."""

    def __init__(
        self,
        stable_frames: int = 2,
        motion_threshold: float = 4.0,
        change_threshold: float = 12.0,
        hand_square_count: int = 10,
        hand_diff_threshold: float = 20.0,
        noise_threshold: float = 15.0,
        white_side: str = "bottom",
        corner_order: Sequence[str] = DEFAULT_CORNER_ORDER,
        margin: float = 0.2,
        extra_top: float = 0.0,
        tile_size: int = 64,
        settle_frames: int = 30,
        full_scan_on_activity: bool = False,
        activity_threshold: float = 3.5,
    ) -> None:
        if stable_frames < 1:
            raise ValueError(f"stable_frames must be >= 1, got {stable_frames}")
        if settle_frames < 1:
            raise ValueError(f"settle_frames must be >= 1, got {settle_frames}")
        if min(motion_threshold, change_threshold, hand_diff_threshold, noise_threshold) < 0.0:
            raise ValueError("thresholds must be non-negative")
        if not (1 <= hand_square_count <= 64):
            raise ValueError(f"hand_square_count must be in [1, 64], got {hand_square_count}")
        validate_corner_order(corner_order)

        self.stable_frames = int(stable_frames)
        self.motion_threshold = float(motion_threshold)
        self.change_threshold = float(change_threshold)
        self.hand_square_count = int(hand_square_count)
        self.hand_diff_threshold = float(hand_diff_threshold)
        self.noise_threshold = float(noise_threshold)
        self.white_side = white_side
        self.corner_order = tuple(corner_order)
        self.margin = float(margin)
        self.extra_top = float(extra_top)
        self.tile_size = int(tile_size)
        self.settle_frames = int(settle_frames)
        self.full_scan_on_activity = bool(full_scan_on_activity)
        self.activity_threshold = float(activity_threshold)

        self._prev_gray: np.ndarray | None = None
        self._last_stable_gray: np.ndarray | None = None
        self._last_probs: np.ndarray | None = None
        self._stable_count: int = 0
        self._settle_count: int = 0
        self._pending_activity: bool = False

    def reset(self) -> None:
        """Xóa trạng thái khung trước và xác suất đệm (dùng khi ván mới/lật bàn/hoàn tác)."""
        self._prev_gray = None
        self._last_stable_gray = None
        self._last_probs = None
        self._stable_count = 0
        self._settle_count = 0
        self._pending_activity = False

    @property
    def last_probs(self) -> np.ndarray | None:
        """Trả về bản sao ma trận xác suất (64, 3) gần nhất nếu đã có."""
        return None if self._last_probs is None else self._last_probs.copy()

    def _is_hand_occluded(self, sq_diffs: np.ndarray) -> bool:
        n_changed = int((sq_diffs >= self.change_threshold).sum())
        return n_changed >= self.hand_square_count or float(sq_diffs.mean()) >= self.hand_diff_threshold

    def _classify_changed(self, frame: np.ndarray, changed: tuple[int, ...], classify_fn: ClassifyFn) -> np.ndarray:
        batch = _slice_selected_squares(
            frame, changed, margin=self.margin, extra_top=self.extra_top,
            tile_size=self.tile_size, white_side=self.white_side, corner_order=self.corner_order,
        )
        new_probs = np.asarray(classify_fn(batch), dtype=np.float32)
        if new_probs.shape != (len(changed), 3):
            raise ValueError(f"classify_fn must return shape ({len(changed)}, 3), got {new_probs.shape}")
        if self._last_probs is None:
            if len(changed) != 64:
                raise RuntimeError("initial classification must cover all 64 squares")
            return new_probs.copy()
        probs = self._last_probs.copy()
        probs[list(changed)] = new_probs
        return probs

    def _unstable_or_hand(self, gray: np.ndarray, frame_diff: float) -> TrackResult:
        if self._last_stable_gray is not None:
            sq_diffs = square_diffs(gray, self._last_stable_gray)
            if self._is_hand_occluded(sq_diffs):
                changed = tuple(int(i) for i in np.flatnonzero(sq_diffs >= self.change_threshold))
                return TrackResult("hand", False, True, changed, self.last_probs, None, frame_diff)
        return TrackResult("unstable", False, False, (), self.last_probs, None, frame_diff)

    def _recover_settled(
        self,
        frame: np.ndarray,
        gray: np.ndarray,
        frame_diff: float,
        board: chess.Board | None,
        classify_fn: ClassifyFn | None,
        decoder: MoveDecoder | None,
    ) -> TrackResult:
        """Phân loại lại cả 64 ô và thử giải mã chuỗi tối đa 2 nước khi khung bị kẹt quá lâu."""
        all_squares = tuple(range(64))
        probs = self._classify_changed(frame, all_squares, classify_fn) if classify_fn is not None else self.last_probs
        decode_res = (
            decoder.decode_sequence(board, probs, max_plies=2)
            if (decoder and board and probs is not None)
            else None
        )
        self._last_stable_gray = gray
        self._last_probs = probs
        self._settle_count = 0
        if decode_res is None:
            return TrackResult("ok", True, False, all_squares, self.last_probs, None, frame_diff)
        status: TrackerStatus = "lost" if decode_res.status == "uncertain" else decode_res.status
        return TrackResult(status, True, False, all_squares, self.last_probs, decode_res, frame_diff)

    def update(
        self,
        frame: np.ndarray,
        board: chess.Board | None = None,
        classify_fn: ClassifyFn | None = None,
        decoder: MoveDecoder | None = None,
    ) -> TrackResult:
        """Cập nhật một khung đã warp; chỉ phân loại lại ô đổi và giải mã khi khung ổn định."""
        gray = _to_gray_float(frame, white_side=self.white_side)

        if self.noise_threshold > 0.0 and estimate_noise(gray) > self.noise_threshold:
            self._stable_count = 0
            self._settle_count = 0
            return TrackResult("noisy", False, False, (), self.last_probs, None, float("nan"))

        if self._prev_gray is None:
            self._prev_gray, self._stable_count, frame_diff = gray, 1, 0.0
        else:
            frame_diff = float(np.abs(gray - self._prev_gray).mean())
            self._prev_gray = gray
            if frame_diff > self.motion_threshold:
                self._stable_count = 0
                self._settle_count = 0
                self._pending_activity = True
                return self._unstable_or_hand(gray, frame_diff)
            self._stable_count += 1

        if self._stable_count < self.stable_frames:
            return self._unstable_or_hand(gray, frame_diff)

        # Khung ổn định đầu tiên: chỉ khởi tạo ảnh tham chiếu cho thế cờ bắt đầu, không tự suy diễn nước đi
        if self._last_stable_gray is None:
            changed = tuple(range(64))
            probs = self._classify_changed(frame, changed, classify_fn) if classify_fn is not None else None
            self._last_stable_gray, self._last_probs = gray, probs
            self._settle_count = 0
            self._pending_activity = False
            return TrackResult("no_change", True, False, changed, self.last_probs, None, frame_diff)

        sq_diffs = square_diffs(gray, self._last_stable_gray)
        changed = tuple(int(i) for i in np.flatnonzero(sq_diffs >= self.change_threshold))

        # Tay đứng yên che bàn cờ: giữ nguyên khung ổn định, nhưng phục hồi nếu kẹt đủ settle_frames
        if self._is_hand_occluded(sq_diffs):
            self._pending_activity = True
            self._settle_count += 1
            if self._settle_count >= self.settle_frames:
                if self.full_scan_on_activity and classify_fn is not None and decoder is not None and board is not None:
                    # Nếu vẫn là tay đang che thật (không khớp thế cờ hợp lệ nào), giữ trạng thái hand chờ rút tay
                    probe_probs = self._classify_changed(frame, tuple(range(64)), classify_fn)
                    probe_dec = decoder.decode_sequence(board, probe_probs, max_plies=2)
                    if probe_dec.status == "uncertain":
                        self._settle_count = self.settle_frames - 5
                        return TrackResult("hand", True, True, changed, self.last_probs, None, frame_diff)
                return self._recover_settled(frame, gray, frame_diff, board, classify_fn, decoder)
            return TrackResult("hand", True, True, changed, self.last_probs, None, frame_diff)

        if self.full_scan_on_activity:
            has_subtle_change = bool(len(sq_diffs) > 0 and float(sq_diffs.max()) >= self.activity_threshold)
            if not changed and not self._pending_activity and not has_subtle_change:
                self._last_stable_gray = gray
                self._settle_count = 0
                return TrackResult("no_change", True, False, (), self.last_probs, None, frame_diff)

            # Quét trọn bộ 64 ô trên GPU để bắt chính xác cả quân Đen đi vào ô tối dưới ánh sáng yếu
            all_squares = tuple(range(64))
            probs = self._classify_changed(frame, all_squares, classify_fn) if classify_fn is not None else self.last_probs
            if decoder is None or board is None or probs is None:
                self._last_stable_gray, self._last_probs = gray, probs
                self._settle_count = 0
                self._pending_activity = False
                return TrackResult("ok", True, False, all_squares, self.last_probs, None, frame_diff)

            decode_res = decoder.decode(board, probs)
            if decode_res.status == "uncertain":
                # Kiểm tra ngay chuỗi 0..2 nước (xử lý cả trường hợp vừa rút tay chưa đi hoặc vừa đi nhanh 2 nước)
                seq_res = decoder.decode_sequence(board, probs, max_plies=2)
                if seq_res.status in ("ok", "no_change"):
                    self._last_stable_gray, self._last_probs = gray, probs
                    self._settle_count = 0
                    self._pending_activity = False
                    return TrackResult(
                        seq_res.status,
                        True,
                        False,
                        all_squares,
                        probs.copy(),
                        seq_res,
                        frame_diff,
                    )
                self._settle_count += 1
                if self._settle_count >= self.settle_frames:
                    self._last_stable_gray, self._last_probs = gray, probs
                    self._settle_count = 0
                    self._pending_activity = False
                    return TrackResult("lost", True, False, all_squares, probs.copy(), seq_res, frame_diff)
                return TrackResult("uncertain", True, False, all_squares, probs.copy(), decode_res, frame_diff)

            self._last_stable_gray, self._last_probs = gray, probs
            self._settle_count = 0
            self._pending_activity = False
            return TrackResult(decode_res.status, True, False, all_squares, probs.copy(), decode_res, frame_diff)

        # Không có ô nào đổi đáng kể: dùng lại xác suất cũ, bỏ qua suy luận
        if not changed:
            self._last_stable_gray = gray
            self._settle_count = 0
            return TrackResult("no_change", True, False, (), self.last_probs, None, frame_diff)

        probs = self._classify_changed(frame, changed, classify_fn) if classify_fn is not None else self.last_probs
        decode_res = decoder.decode(board, probs) if (decoder and board and probs is not None) else None

        if decode_res is None:
            self._last_stable_gray, self._last_probs = gray, probs
            self._settle_count = 0
            return TrackResult("ok", True, False, changed, self.last_probs, None, frame_diff)

        if decode_res.status == "uncertain":
            self._settle_count += 1
            if self._settle_count >= self.settle_frames:
                return self._recover_settled(frame, gray, frame_diff, board, classify_fn, decoder)
            return TrackResult("uncertain", True, False, changed, None if probs is None else probs.copy(), decode_res, frame_diff)

        self._last_stable_gray, self._last_probs = gray, probs
        self._settle_count = 0
        return TrackResult(decode_res.status, True, False, changed, None if probs is None else probs.copy(), decode_res, frame_diff)
