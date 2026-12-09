from __future__ import annotations

import numpy as np
import torch
from torch import nn

try:
    import cv2
except ImportError:  # shortcut: fallback numpy khi môi trường chưa cài opencv-python
    cv2 = None

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "leaky_relu": nn.LeakyReLU,
    "mish": nn.Mish,
}


def _homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Tính ma trận homography 3x3 ánh xạ 4 điểm src -> dst."""
    a = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros(8, dtype=np.float64)
    for i in range(4):
        x, y = src[i]
        u, v = dst[i]
        a[2 * i] = [x, y, 1, 0, 0, 0, -u * x, -u * y]
        b[2 * i] = u
        a[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y]
        b[2 * i + 1] = v
    h = np.linalg.solve(a, b)
    return np.append(h, 1.0).reshape(3, 3)


def _warp_numpy(image: np.ndarray, src: np.ndarray, dst: np.ndarray, size: int) -> np.ndarray:
    h_inv = _homography(dst, src)
    xs, ys = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64))
    denom = h_inv[2, 0] * xs + h_inv[2, 1] * ys + h_inv[2, 2]
    sx = (h_inv[0, 0] * xs + h_inv[0, 1] * ys + h_inv[0, 2]) / denom
    sy = (h_inv[1, 0] * xs + h_inv[1, 1] * ys + h_inv[1, 2]) / denom

    h, w = image.shape[:2]
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    valid = (x0 >= 0) & (x0 < w) & (y0 >= 0) & (y0 < h)
    x0c = np.clip(x0, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)

    wx = (sx - x0)[..., None]
    wy = (sy - y0)[..., None]
    img_f = image.astype(np.float32)
    if img_f.ndim == 2:
        img_f = img_f[..., None]
    top = img_f[y0c, x0c] * (1 - wx) + img_f[y0c, x1] * wx
    bot = img_f[y1, x0c] * (1 - wx) + img_f[y1, x1] * wx
    out = np.where(valid[..., None], top * (1 - wy) + bot * wy, 0.0)
    if image.ndim == 2:
        out = out[..., 0]
    return np.clip(np.rint(out), 0, 255).astype(image.dtype)


def _resize_tile(tile: np.ndarray, tile_size: int) -> np.ndarray:
    if tile.shape[0] == tile_size and tile.shape[1] == tile_size:
        return tile
    if cv2 is not None:
        return cv2.resize(tile, (tile_size, tile_size), interpolation=cv2.INTER_LINEAR)
    # Nội suy song tuyến bằng numpy khi không có cv2
    h, w = tile.shape[:2]
    ys = np.linspace(0, h - 1, tile_size)
    xs = np.linspace(0, w - 1, tile_size)
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (xs - x0)[None, :, None]
    wy = (ys - y0)[:, None, None]
    t = tile.astype(np.float32)
    top = t[y0][:, x0] * (1 - wx) + t[y0][:, x1] * wx
    bot = t[y1][:, x0] * (1 - wx) + t[y1][:, x1] * wx
    return np.clip(np.rint(top * (1 - wy) + bot * wy), 0, 255).astype(tile.dtype)


def board_warp(image: np.ndarray, corners: np.ndarray, size: int = 512) -> np.ndarray:
    """Biến đổi phối cảnh từ 4 góc (TL, TR, BR, BL) sang ảnh vuông size x size."""
    pts = np.asarray(corners, dtype=np.float32)
    if pts.shape != (4, 2):
        raise ValueError(f"corners must have shape (4, 2), got {pts.shape}")
    if image.ndim not in (2, 3):
        raise ValueError(f"image must be 2D or 3D, got shape {image.shape}")

    dst = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
        dtype=np.float32,
    )
    if cv2 is not None:
        matrix = cv2.getPerspectiveTransform(pts, dst)
        return cv2.warpPerspective(image, matrix, (size, size))
    return _warp_numpy(image, pts, dst, size)


def squares(
    board_img: np.ndarray,
    margin: float = 0.0,
    extra_top: float = 0.0,
    tile_size: int = 64,
) -> np.ndarray:
    """Cắt ảnh bàn cờ thành 64 ô (64, 3, tile_size, tile_size) float32 theo thứ tự chess.SQUARES."""
    if board_img.ndim != 3 or board_img.shape[2] != 3:
        raise ValueError(f"board_img must have shape (H, W, 3), got {board_img.shape}")

    h, w, _ = board_img.shape
    cell_h, cell_w = h / 8.0, w / 8.0
    out = np.empty((64, 3, tile_size, tile_size), dtype=np.float32)

    for sq in range(64):
        rank, file_idx = divmod(sq, 8)  # a1=0 (hàng dưới, cột trái) .. h8=63
        row = 7 - rank
        x0 = int(round((file_idx - margin) * cell_w))
        x1 = int(round((file_idx + 1 + margin) * cell_w))
        y0 = int(round((row - margin - extra_top) * cell_h))
        y1 = int(round((row + 1 + margin) * cell_h))

        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, max(x0 + 1, x1)), min(h, max(y0 + 1, y1))
        tile = _resize_tile(board_img[y0:y1, x0:x1], tile_size)
        out[sq] = np.transpose(tile.astype(np.float32) / 255.0, (2, 0, 1))

    return out


class SquareNet(nn.Module):
    """CNN nhẹ phân loại mỗi ô 3x64x64 thành 3 lớp: 0=trống, 1=trắng, 2=đen."""

    def __init__(self, activation: str = "relu", num_classes: int = 3) -> None:
        super().__init__()
        if activation not in _ACTIVATIONS:
            raise ValueError(f"Unknown activation: {activation}")
        act = _ACTIVATIONS[activation]
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            act(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            act(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            act(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x).flatten(1))
