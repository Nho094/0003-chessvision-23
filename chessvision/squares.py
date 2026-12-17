#AI!: giải thích code dưới;
from __future__ import annotations

from typing import Sequence

import chess
import cv2
import numpy as np
import torch

from .board_warp import (
    DEFAULT_CORNER_ORDER,
    validate_white_side,
)


def orient_board(board_img: np.ndarray, white_side: str) -> np.ndarray:
    """Xoay ảnh bàn cờ đã warp về hướng chuẩn (quân trắng ở cạnh dưới)."""
    side = validate_white_side(white_side)
    if side == "bottom":
        return board_img
    if side == "left":
        return cv2.rotate(board_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if side == "top":
        return cv2.rotate(board_img, cv2.ROTATE_180)
    return cv2.rotate(board_img, cv2.ROTATE_90_CLOCKWISE)


_orient_board = orient_board


def square_crop_box(
    square: int,
    width: int,
    height: int,
    margin: float = 0.2,
    extra_top: float = 0.0,
) -> tuple[int, int, int, int]:
    """Tính tọa độ (x0, y0, x1, y1) đã kẹp biên cho một ô theo chỉ số chess.SQUARES."""
    if not (0 <= square < 64):
        raise ValueError(f"square must be in [0, 63], got {square}")
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be positive, got ({width}, {height})")
    if margin < 0.0:
        raise ValueError(f"margin must be non-negative, got {margin}")
    if extra_top < 0.0:
        raise ValueError(f"extra_top must be non-negative, got {extra_top}")

    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)
    row = 7 - rank_idx  # hàng 0 là rank 8 (a8..h8), hàng 7 là rank 1 (a1..h1)

    cell_w = width / 8.0
    cell_h = height / 8.0

    x0 = int(round((file_idx - margin) * cell_w))
    x1 = int(round((file_idx + 1 + margin) * cell_w))
    y0 = int(round((row - margin - extra_top) * cell_h))
    y1 = int(round((row + 1 + margin) * cell_h))

    x0 = max(0, min(width - 1, x0))
    y0 = max(0, min(height - 1, y0))
    x1 = max(x0 + 1, min(width, x1))
    y1 = max(y0 + 1, min(height, y1))
    return x0, y0, x1, y1


def slice_squares_rgb(
    board_img: np.ndarray,
    margin: float = 0.2,
    extra_top: float = 0.0,
    tile_size: int = 64,
    white_side: str = "bottom",
    corner_order: Sequence[str] | None = DEFAULT_CORNER_ORDER,
) -> np.ndarray:
    """Cắt ảnh bàn cờ RGB thành 64 ô (64, tile_size, tile_size, 3) theo thứ tự chess.SQUARES."""
    del corner_order  # Giữ tham số để tương thích ngược, không còn sử dụng
    if board_img.ndim != 3 or board_img.shape[2] != 3:
        raise ValueError(f"board_img must have shape (H, W, 3), got {board_img.shape}")
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}")

    oriented = orient_board(board_img, white_side)
    h, w, _ = oriented.shape
    crops = np.empty((64, tile_size, tile_size, 3), dtype=oriented.dtype)

    for sq in chess.SQUARES:
        x0, y0, x1, y1 = square_crop_box(sq, w, h, margin=margin, extra_top=extra_top)
        crop = oriented[y0:y1, x0:x1]
        if crop.shape[0] != tile_size or crop.shape[1] != tile_size:
            crop = cv2.resize(crop, (tile_size, tile_size), interpolation=cv2.INTER_LINEAR)
        crops[sq] = crop

    return crops


def slice_squares(
    board_img: np.ndarray,
    margin: float = 0.2,
    extra_top: float = 0.0,
    tile_size: int = 64,
    white_side: str = "bottom",
    corner_order: Sequence[str] | None = DEFAULT_CORNER_ORDER,
) -> torch.Tensor:
    """Cắt 64 ô và trả về tensor CPU float32 dạng (64, 3, tile_size, tile_size) chuẩn hóa [0, 1]."""
    del corner_order  # Giữ tham số để tương thích ngược, không còn sử dụng
    crops = slice_squares_rgb(
        board_img,
        margin=margin,
        extra_top=extra_top,
        tile_size=tile_size,
        white_side=white_side,
    )
    if np.issubdtype(crops.dtype, np.integer):
        arr = crops.astype(np.float32) / 255.0
    else:
        arr = crops.astype(np.float32, copy=False)
        if float(arr.max(initial=0.0)) > 1.0:
            arr = arr / 255.0
    arr = np.clip(arr, np.float32(0.0), np.float32(1.0))
    arr = np.ascontiguousarray(np.transpose(arr, (0, 3, 1, 2)))
    return torch.from_numpy(arr)


# Alias tương thích với tên module trong AGENTS.md
squares = slice_squares
