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


def _order_quad_clockwise(pts: np.ndarray) -> np.ndarray:
    """Sắp xếp 4 điểm (4, 2) theo chiều kim đồng hồ bắt đầu từ đỉnh trên-trái."""
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = arr.mean(axis=0)
    angles = np.arctan2(arr[:, 1] - center[1], arr[:, 0] - center[0])
    ordered = arr[np.argsort(angles)]
    # Đảm bảo chiều kim đồng hồ trên hệ tọa độ ảnh (y hướng xuống -> diện tích có dấu > 0)
    x = ordered[:, 0]
    y = ordered[:, 1]
    signed_area = 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    if signed_area < 0:
        ordered = ordered[::-1]
    start_idx = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
    return np.roll(ordered, -start_idx, axis=0).astype(np.float32)


def _is_valid_board_quad(quad: np.ndarray, img_w: int, img_h: int, min_area_ratio: float = 0.04) -> bool:
    """Kiểm tra tứ giác lồi, nằm trong biên hợp lý và đủ diện tích."""
    if quad.shape != (4, 2) or not np.all(np.isfinite(quad)):
        return False
    margin_x = 0.2 * img_w
    margin_y = 0.2 * img_h
    if (
        np.any(quad[:, 0] < -margin_x)
        or np.any(quad[:, 0] > img_w + margin_x)
        or np.any(quad[:, 1] < -margin_y)
        or np.any(quad[:, 1] > img_h + margin_y)
    ):
        return False
    contour = quad.reshape(4, 1, 2).astype(np.float32)
    if not cv2.isContourConvex(contour):
        return False
    area = float(cv2.contourArea(contour))
    if area < min_area_ratio * float(img_w * img_h) or area > 0.98 * float(img_w * img_h):
        return False
    edges = [float(np.linalg.norm(quad[(i + 1) % 4] - quad[i])) for i in range(4)]
    if min(edges) < 24.0 or (max(edges) / max(min(edges), 1e-3)) > 4.0:
        return False
    return True


def _extrapolate_from_inner_corners(
    corners_img: np.ndarray,
    cols: int,
    rows: int,
    x_offset: float,
    y_offset: float,
    img_w: int,
    img_h: int,
) -> np.ndarray | None:
    """Ngoại suy 4 góc ngoài [0, 8]x[0, 8] từ lưới góc nội (cols x rows) của OpenCV."""
    pts_img = corners_img.reshape(-1, 2).astype(np.float32)
    if pts_img.shape[0] != cols * rows:
        return None
    gx, gy = np.meshgrid(
        np.arange(cols, dtype=np.float32) + x_offset,
        np.arange(rows, dtype=np.float32) + y_offset,
    )
    grid_pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    homography, _ = cv2.findHomography(grid_pts, pts_img, method=0)
    if homography is None:
        return None
    outer_grid = np.array(
        [[[0.0, 0.0]], [[8.0, 0.0]], [[8.0, 8.0]], [[0.0, 8.0]]],
        dtype=np.float32,
    )
    outer_img = cv2.perspectiveTransform(outer_grid, homography).reshape(4, 2)
    ordered = _order_quad_clockwise(outer_img)
    if not _is_valid_board_quad(ordered, img_w, img_h):
        return None
    return ordered


def _find_chessboard_pattern_quads(gray: np.ndarray) -> list[np.ndarray]:
    """Thu thập mọi ứng viên tứ giác ngoại suy từ lưới góc nội 7x7, 7x5, 5x7, 7x3, 3x7."""
    img_h, img_w = gray.shape[:2]
    patterns: tuple[tuple[int, int], ...] = (
        (7, 7),
        (7, 5),
        (5, 7),
        (7, 3),
        (3, 7),
    )
    has_sb = hasattr(cv2, "findChessboardCornersSB")
    std_flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK
    )

    quads: list[np.ndarray] = []
    for cols, rows in patterns:
        pts_list: list[np.ndarray] = []
        try:
            ok_std, pts_std = cv2.findChessboardCorners(gray, (cols, rows), flags=std_flags)
            if ok_std and pts_std is not None:
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
                pts_list.append(cv2.cornerSubPix(gray, pts_std, (5, 5), (-1, -1), criteria))
        except cv2.error:
            pass

        if has_sb and not pts_list and (cols == 3 or rows == 3 or cols == 5 or rows == 5):
            try:
                ok_sb, pts_sb = cv2.findChessboardCornersSB(gray, (cols, rows))
                if ok_sb and pts_sb is not None:
                    pts_list.append(pts_sb)
            except cv2.error:
                pass

        for pts in pts_list:
            for xo in range(1, 8 - cols + 1):
                for yo in range(1, 8 - rows + 1):
                    quad = _extrapolate_from_inner_corners(
                        pts, cols, rows, float(xo), float(yo), img_w, img_h
                    )
                    if quad is not None:
                        quads.append(quad)
    return quads


def _score_checkerboard_quad(gray: np.ndarray, quad: np.ndarray) -> float:
    """Chấm điểm mức độ giống bàn cờ 8x8 sau khi nắn phẳng tứ giác về 256x256."""
    warped = warp_board(gray, quad, size=256)
    cell = 32
    means = np.zeros((8, 8), dtype=np.float32)
    for r in range(8):
        for c in range(8):
            patch = warped[r * cell + 8 : r * cell + 24, c * cell + 8 : c * cell + 24]
            means[r, c] = float(patch.mean())

    # Tính độ luân phiên sáng/tối trên 4 hàng giữa (hoặc 4 cột giữa nếu bàn xoay ngang)
    def _band_alternation(sub: np.ndarray) -> float:
        idx_r, idx_c = np.indices(sub.shape)
        even = sub[(idx_r + idx_c) % 2 == 0]
        odd = sub[(idx_r + idx_c) % 2 == 1]
        contrast = abs(float(even.mean()) - float(odd.mean()))
        spread = 0.5 * (float(even.std()) + float(odd.std()))
        return contrast - 0.6 * spread

    alt_score = max(_band_alternation(means[2:6, :]), _band_alternation(means[:, 2:6]))

    # Điểm đường kẻ lưới tại các vạch chia 8x8 (32, 64, ..., 224)
    gx = np.abs(cv2.Sobel(warped, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(warped, cv2.CV_32F, 0, 1, ksize=3))
    grid_lines = [k * cell for k in range(1, 8)]
    mid_lines = [k * cell + cell // 2 for k in range(8)]
    v_grid = float(np.mean([gx[:, x - 1 : x + 2].mean() for x in grid_lines]))
    v_mid = float(np.mean([gx[:, x - 2 : x + 3].mean() for x in mid_lines])) + 1e-3
    h_grid = float(np.mean([gy[y - 1 : y + 2, :].mean() for y in grid_lines]))
    h_mid = float(np.mean([gy[y - 2 : y + 3, :].mean() for y in mid_lines])) + 1e-3
    line_bonus = 6.0 * (min(v_grid / v_mid, 3.0) + min(h_grid / h_mid, 3.0) - 2.0)

    return alt_score + line_bonus


def _find_contour_board_quad(gray: np.ndarray) -> np.ndarray | None:
    """Dự phòng: dò tứ giác bàn cờ qua biên Canny/AdaptiveThreshold và chấm điểm mẫu 8x8."""
    img_h, img_w = gray.shape[:2]
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    binary_maps = [
        cv2.morphologyEx(cv2.Canny(blurred, 40, 130), cv2.MORPH_CLOSE, kernel),
        cv2.morphologyEx(cv2.Canny(blurred, 70, 200), cv2.MORPH_CLOSE, kernel),
        cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 19, 3
        ),
    ]

    candidates: list[np.ndarray] = []
    for bmap in binary_maps:
        contours, _ = cv2.findContours(bmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]
        for cnt in contours:
            if cv2.contourArea(cnt) < 0.05 * img_w * img_h:
                break
            hull = cv2.convexHull(cnt)
            peri = cv2.arcLength(hull, True)
            if peri <= 0:
                continue
            for eps_ratio in (0.015, 0.025, 0.04, 0.06):
                approx = cv2.approxPolyDP(hull, eps_ratio * peri, True)
                if len(approx) == 4:
                    quad = _order_quad_clockwise(approx.reshape(4, 2))
                    if _is_valid_board_quad(quad, img_w, img_h):
                        candidates.append(quad)
                    break

    if not candidates:
        return None

    best_quad: np.ndarray | None = None
    best_score = 12.0  # Ngưỡng tối thiểu để tránh bắt nhầm mặt bàn không phải bàn cờ
    for quad in candidates:
        score = _score_checkerboard_quad(gray, quad)
        if score > best_score:
            best_score = score
            best_quad = quad
    return best_quad


def _orient_quad_white_bottom(
    image: np.ndarray,
    gray: np.ndarray,
    quad: np.ndarray,
    score_warped_fn: Any | None = None,
) -> np.ndarray:
    """Xoay thứ tự 4 góc (0/90/180/270 độ) sao cho quân Trắng nằm ở dưới và quân Đen ở trên."""
    best_rot = 0
    best_score = -1e9
    cell = 32

    for rot in range(4):
        cand = np.roll(quad, -rot, axis=0).astype(np.float32)
        if score_warped_fn is not None:
            warped_color = warp_board(image, cand, size=512)
            total = float(score_warped_fn(warped_color))
        else:
            warped = warp_board(gray, cand, size=256)
            grad = cv2.Laplacian(warped, cv2.CV_32F, ksize=3)
            means = np.zeros((8, 8), dtype=np.float32)
            tex = np.zeros((8, 8), dtype=np.float32)
            for r in range(8):
                for c in range(8):
                    patch = warped[r * cell + 6 : r * cell + 26, c * cell + 6 : c * cell + 26]
                    gpatch = grad[r * cell + 6 : r * cell + 26, c * cell + 6 : c * cell + 26]
                    means[r, c] = float(patch.mean())
                    tex[r, c] = float(np.abs(gpatch).mean()) + 0.5 * float(patch.std())

            # Khi có quân ở 2 đầu bàn: hàng (0,1,6,7) có độ gồ ghề (texture) cao hơn hẳn 4 hàng trống giữa (2..5)
            rank_occ = float(tex[[0, 1, 6, 7], :].mean() - tex[2:6, :].mean())
            # Màu ô cờ chuẩn trên 4 hàng giữa: (r+c)%2 == 0 (cùng màu a8/h1) phải là ô SÁNG
            mid = means[2:6, :]
            ir, ic = np.indices(mid.shape)
            parity_diff = float(mid[(ir + ic) % 2 == 0].mean() - mid[(ir + ic) % 2 == 1].mean())
            # Quân Trắng ở dưới (6,7) sáng hơn quân Đen ở trên (0,1)
            bot_dark = [means[r, c] for r in (6, 7) for c in range(8) if (r + c) % 2 == 1]
            top_dark = [means[r, c] for r in (0, 1) for c in range(8) if (r + c) % 2 == 1]
            piece_diff = float(np.mean(bot_dark) - np.mean(top_dark)) + 0.5 * float(
                means[6:8, :].mean() - means[0:2, :].mean()
            )
            total = 3.0 * rank_occ + 0.8 * parity_diff + 1.5 * piece_diff

        if total > best_score:
            best_score = total
            best_rot = rot

    return np.roll(quad, -best_rot, axis=0).astype(np.float32)


def auto_detect_board(
    image: np.ndarray,
    size: int = 512,
    score_warped_fn: Any | None = None,
) -> BoardCalibration | None:
    """Tự động phát hiện 4 góc ngoài của bàn cờ 8x8 bằng OpenCV và định hướng quân Trắng ở dưới."""
    if image is None or image.size == 0 or image.ndim not in (2, 3):
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    candidates = _find_chessboard_pattern_quads(gray)
    contour_quad = _find_contour_board_quad(gray)
    if contour_quad is not None:
        candidates.append(contour_quad)
    if not candidates:
        return None

    # Chọn ứng viên có điểm bàn cờ 8x8 cao nhất (lấy top-4 để xét cả hướng xoay bằng score_warped_fn nếu có)
    scored = sorted(
        ((_score_checkerboard_quad(gray, q), q) for q in candidates),
        key=lambda item: item[0],
        reverse=True,
    )
    shortlist = [q for _, q in scored[:4]]

    if score_warped_fn is not None:
        best_oriented: np.ndarray | None = None
        best_total = -1e9
        for q in shortlist:
            for rot in range(4):
                cand = np.roll(q, -rot, axis=0).astype(np.float32)
                sc = float(score_warped_fn(warp_board(image, cand, size=size)))
                if sc > best_total:
                    best_total = sc
                    best_oriented = cand
        assert best_oriented is not None
        oriented = best_oriented
    else:
        oriented = _orient_quad_white_bottom(image, gray, shortlist[0], score_warped_fn=None)

    return BoardCalibration(
        corners=oriented,
        corner_order=DEFAULT_CORNER_ORDER,
        white_side="bottom",
        size=size,
    )
