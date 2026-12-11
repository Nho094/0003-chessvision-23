from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

DEFAULT_CORNER_ORDER: tuple[str, str, str, str] = (
    "top_left",
    "top_right",
    "bottom_right",
    "bottom_left",
)
VALID_WHITE_SIDES: frozenset[str] = frozenset({"bottom", "top", "left", "right"})

# Ánh xạ thứ tự góc chuẩn (TL, TR, BR, BL) sang góc nguồn tương ứng để đưa quân trắng về cạnh dưới.
_WHITE_SIDE_INDEX_MAP: dict[str, tuple[int, int, int, int]] = {
    "bottom": (0, 1, 2, 3),  # 0 độ
    "left": (1, 2, 3, 0),    # xoay 90 độ ngược chiều kim đồng hồ
    "top": (2, 3, 0, 1),     # xoay 180 độ
    "right": (3, 0, 1, 2),   # xoay 90 độ cùng chiều kim đồng hồ
}


def validate_corner_order(corner_order: Sequence[str]) -> tuple[str, str, str, str]:
    """Kiểm tra corner_order là một hoán vị hợp lệ của 4 góc chuẩn."""
    order = tuple(corner_order)
    if len(order) != 4 or set(order) != set(DEFAULT_CORNER_ORDER):
        raise ValueError(
            f"corner_order must be a permutation of {list(DEFAULT_CORNER_ORDER)}, got {list(order)}"
        )
    return order  # type: ignore[return-value]


def validate_white_side(white_side: str) -> str:
    """Kiểm tra hướng cạnh quân trắng hợp lệ."""
    if white_side not in VALID_WHITE_SIDES:
        raise ValueError(
            f"white_side must be one of {sorted(VALID_WHITE_SIDES)}, got {white_side!r}"
        )
    return white_side


def normalize_corners(
    corners: np.ndarray | Sequence[Sequence[float]] | Mapping[str, Sequence[float]],
    corner_order: Sequence[str] = DEFAULT_CORNER_ORDER,
    white_side: str = "bottom",
) -> np.ndarray:
    """Chuẩn hóa 4 góc về dạng (4, 2) float32 theo thứ tự TL, TR, BR, BL với quân trắng ở dưới."""
    order = validate_corner_order(corner_order)
    side = validate_white_side(white_side)

    if isinstance(corners, Mapping):
        missing = [k for k in DEFAULT_CORNER_ORDER if k not in corners]
        if missing:
            raise ValueError(f"corners dict is missing keys: {missing}")
        canonical = np.asarray([corners[k] for k in DEFAULT_CORNER_ORDER], dtype=np.float32)
    else:
        pts = np.asarray(corners, dtype=np.float32)
        if pts.shape != (4, 2):
            raise ValueError(f"corners must have shape (4, 2), got {pts.shape}")
        idx_by_name = {name: idx for idx, name in enumerate(order)}
        canonical = np.stack([pts[idx_by_name[name]] for name in DEFAULT_CORNER_ORDER], axis=0)

    if canonical.shape != (4, 2):
        raise ValueError(f"normalized corners must have shape (4, 2), got {canonical.shape}")

    remap = _WHITE_SIDE_INDEX_MAP[side]
    return canonical[list(remap)].astype(np.float32, copy=False)


def compute_homography(
    corners: np.ndarray | Sequence[Sequence[float]] | Mapping[str, Sequence[float]],
    corner_order: Sequence[str] = DEFAULT_CORNER_ORDER,
    white_side: str = "bottom",
    size: int = 512,
) -> np.ndarray:
    """Tính ma trận homography 3x3 ánh xạ 4 góc bàn cờ sang ảnh vuông size x size."""
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")
    src = normalize_corners(corners, corner_order=corner_order, white_side=white_side)
    dst = np.array(
        [[0.0, 0.0], [size - 1.0, 0.0], [size - 1.0, size - 1.0], [0.0, size - 1.0]],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(src, dst)


def warp_board(
    image: np.ndarray,
    corners: np.ndarray | Sequence[Sequence[float]] | Mapping[str, Sequence[float]],
    corner_order: Sequence[str] = DEFAULT_CORNER_ORDER,
    white_side: str = "bottom",
    size: int = 512,
) -> np.ndarray:
    """Biến đổi phối cảnh ảnh bàn cờ sang ảnh vuông 512x512 chuẩn hóa hướng quân trắng ở dưới."""
    if image.ndim not in (2, 3):
        raise ValueError(f"image must be 2D or 3D, got shape {image.shape}")
    matrix = compute_homography(
        corners,
        corner_order=corner_order,
        white_side=white_side,
        size=size,
    )
    return cv2.warpPerspective(image, matrix, (size, size))


# Alias tương thích với tên module trong AGENTS.md
board_warp = warp_board


@dataclass(frozen=True)
class BoardCalibration:
    """Cấu hình hiệu chuẩn 4 góc bàn cờ và hướng hiển thị để lưu/đọc calibration.json."""

    corners: np.ndarray
    corner_order: tuple[str, str, str, str] = DEFAULT_CORNER_ORDER
    white_side: str = "bottom"
    size: int = 512

    def __post_init__(self) -> None:
        pts = np.asarray(self.corners, dtype=np.float32)
        if pts.shape != (4, 2):
            raise ValueError(f"corners must have shape (4, 2), got {pts.shape}")
        order = validate_corner_order(self.corner_order)
        side = validate_white_side(self.white_side)
        if self.size <= 0:
            raise ValueError(f"size must be positive, got {self.size}")
        object.__setattr__(self, "corners", pts)
        object.__setattr__(self, "corner_order", order)
        object.__setattr__(self, "white_side", side)

    def warp(self, image: np.ndarray) -> np.ndarray:
        """Warp ảnh theo thông số hiệu chuẩn hiện tại."""
        return warp_board(
            image,
            self.corners,
            corner_order=self.corner_order,
            white_side=self.white_side,
            size=self.size,
        )

    def to_dict(self) -> dict[str, Any]:
        """Chuyển cấu hình hiệu chuẩn sang dict để ghi JSON."""
        return {
            "corners": [[float(x), float(y)] for x, y in self.corners],
            "corner_order": list(self.corner_order),
            "white_side": self.white_side,
            "size": int(self.size),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BoardCalibration:
        """Tạo BoardCalibration từ dict đọc từ calibration.json."""
        if "corners" not in data:
            raise ValueError("calibration data missing required key: 'corners'")
        return cls(
            corners=np.asarray(data["corners"], dtype=np.float32),
            corner_order=tuple(data.get("corner_order", DEFAULT_CORNER_ORDER)),  # type: ignore[arg-type]
            white_side=str(data.get("white_side", "bottom")),
            size=int(data.get("size", 512)),
        )

    def save(self, path: str | Path) -> Path:
        """Lưu cấu hình hiệu chuẩn ra file JSON."""
        return save_calibration(self, path)

    @classmethod
    def load(cls, path: str | Path) -> BoardCalibration:
        """Đọc cấu hình hiệu chuẩn từ file JSON."""
        return load_calibration(path)


def save_calibration(calibration: BoardCalibration, path: str | Path) -> Path:
    """Ghi BoardCalibration ra file JSON (ví dụ calibration.json)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(calibration.to_dict(), indent=2), encoding="utf-8")
    return target


def load_calibration(path: str | Path) -> BoardCalibration:
    """Đọc BoardCalibration từ file JSON."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Calibration file not found: {source}")
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in calibration file {source}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise ValueError("calibration.json must contain a JSON object")
    return BoardCalibration.from_dict(data)
