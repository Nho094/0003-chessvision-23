from __future__ import annotations

import itertools
from pathlib import Path

import cv2
import numpy as np
import pytest

from chessvision.board_warp import (
    DEFAULT_CORNER_ORDER,
    BoardCalibration,
    board_warp,
    compute_homography,
    load_calibration,
    normalize_corners,
    save_calibration,
    warp_board,
)


def _make_quadrant_board_image() -> tuple[np.ndarray, np.ndarray]:
    """Tạo ảnh tổng hợp chứa bàn cờ 4 góc có màu khác nhau rõ rệt."""
    img = np.zeros((400, 500, 3), dtype=np.uint8)
    # Vẽ hình chữ nhật bàn cờ từ (100, 60) đến (340, 300)
    # Chia 4 góc phần tư: TL=đỏ, TR=xanh lá, BR=xanh dương, BL=vàng
    cv2.rectangle(img, (100, 60), (219, 179), (255, 0, 0), -1)     # TL
    cv2.rectangle(img, (220, 60), (340, 179), (0, 255, 0), -1)     # TR
    cv2.rectangle(img, (220, 180), (340, 300), (0, 0, 255), -1)    # BR
    cv2.rectangle(img, (100, 180), (219, 300), (255, 255, 0), -1)  # BL
    corners = np.array(
        [[100, 60], [340, 60], [340, 300], [100, 300]],
        dtype=np.float32,
    )
    return img, corners


def test_warp_board_default_512x512() -> None:
    img, corners = _make_quadrant_board_image()
    warped = warp_board(img, corners)

    assert warped.shape == (512, 512, 3)
    assert warped.dtype == np.uint8
    # Kiểm tra tâm mỗi góc phần tư của ảnh 512x512
    assert tuple(int(c) for c in warped[128, 128]) == (255, 0, 0)    # TL
    assert tuple(int(c) for c in warped[128, 384]) == (0, 255, 0)    # TR
    assert tuple(int(c) for c in warped[384, 384]) == (0, 0, 255)    # BR
    assert tuple(int(c) for c in warped[384, 128]) == (255, 255, 0)  # BL
    assert np.array_equal(warped, board_warp(img, corners))


def test_warp_board_perspective_rectification_512x512() -> None:
    """Kiểm tra nắn phối cảnh (hình thang nghiêng) bàn cờ 8x8 tổng hợp về đúng 512x512."""
    canonical = np.zeros((512, 512, 3), dtype=np.uint8)
    for row in range(8):
        for col in range(8):
            color = (col * 32 + 10, row * 32 + 10, ((row * 8 + col) * 4) % 256)
            cv2.rectangle(
                canonical,
                (col * 64, row * 64),
                ((col + 1) * 64 - 1, (row + 1) * 64 - 1),
                color,
                -1,
            )

    src_quad = np.array([[0, 0], [511, 0], [511, 511], [0, 511]], dtype=np.float32)
    # Tọa độ 4 góc dạng hình thang nghiêng giả lập camera nhìn chéo
    dst_quad = np.array(
        [[140, 70], [490, 95], [560, 440], [75, 415]],
        dtype=np.float32,
    )
    proj = cv2.getPerspectiveTransform(src_quad, dst_quad)
    camera_frame = cv2.warpPerspective(canonical, proj, (640, 480))

    rectified = warp_board(camera_frame, dst_quad)
    assert rectified.shape == (512, 512, 3)
    assert rectified.dtype == np.uint8

    # Kiểm tra tâm cả 64 ô sau khi nắn phối cảnh khớp màu gốc
    for row in range(8):
        for col in range(8):
            expected = np.array(
                [col * 32 + 10, row * 32 + 10, ((row * 8 + col) * 4) % 256],
                dtype=np.int16,
            )
            actual = rectified[row * 64 + 32, col * 64 + 32].astype(np.int16)
            assert np.all(np.abs(actual - expected) <= 2), f"Mismatch at ({row}, {col})"


def test_warp_board_all_corner_orders_and_dict() -> None:
    img, corners = _make_quadrant_board_image()
    baseline = warp_board(img, corners)
    idx_by_name = {name: i for i, name in enumerate(DEFAULT_CORNER_ORDER)}

    for order in itertools.permutations(DEFAULT_CORNER_ORDER):
        reordered = np.array([corners[idx_by_name[name]] for name in order], dtype=np.float32)
        warped_custom = warp_board(img, reordered, corner_order=order)
        assert np.array_equal(warped_custom, baseline)

    corners_dict = {name: corners[i].tolist() for i, name in enumerate(DEFAULT_CORNER_ORDER)}
    warped_dict = warp_board(img, corners_dict)
    assert np.array_equal(warped_dict, baseline)


@pytest.mark.parametrize(
    ("white_side", "expected_tl", "expected_tr", "expected_br", "expected_bl"),
    [
        ("bottom", (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)),
        ("top", (0, 0, 255), (255, 255, 0), (255, 0, 0), (0, 255, 0)),
        ("left", (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 0)),
        ("right", (255, 255, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)),
    ],
)
def test_warp_board_white_side_orientation(
    white_side: str,
    expected_tl: tuple[int, int, int],
    expected_tr: tuple[int, int, int],
    expected_br: tuple[int, int, int],
    expected_bl: tuple[int, int, int],
) -> None:
    img, corners = _make_quadrant_board_image()
    warped = warp_board(img, corners, white_side=white_side)

    assert warped.shape == (512, 512, 3)
    assert tuple(int(c) for c in warped[128, 128]) == expected_tl
    assert tuple(int(c) for c in warped[128, 384]) == expected_tr
    assert tuple(int(c) for c in warped[384, 384]) == expected_br
    assert tuple(int(c) for c in warped[384, 128]) == expected_bl


def test_calibration_json_roundtrip_and_warp(tmp_path: Path) -> None:
    img, corners = _make_quadrant_board_image()
    custom_order = ("bottom_left", "top_left", "top_right", "bottom_right")
    reordered = np.array([corners[3], corners[0], corners[1], corners[2]], dtype=np.float32)
    cal = BoardCalibration(
        corners=reordered,
        corner_order=custom_order,
        white_side="top",
        size=512,
    )
    out_path = tmp_path / "nested" / "calibration.json"
    saved = save_calibration(cal, out_path)
    assert saved == out_path
    assert out_path.exists()

    loaded = load_calibration(out_path)
    assert loaded.corner_order == cal.corner_order
    assert loaded.white_side == "top"
    assert loaded.size == 512
    assert np.allclose(loaded.corners, reordered)
    assert np.array_equal(loaded.warp(img), warp_board(img, corners, white_side="top"))

    # Kiểm tra thêm phương thức instance .save() và classmethod .load()
    out_path2 = tmp_path / "calibration_method.json"
    cal.save(out_path2)
    loaded2 = BoardCalibration.load(out_path2)
    assert loaded2.to_dict() == cal.to_dict()


def test_validation_errors() -> None:
    img, corners = _make_quadrant_board_image()

    with pytest.raises(ValueError, match="shape"):
        normalize_corners(np.zeros((3, 2), dtype=np.float32))

    with pytest.raises(ValueError, match="corner_order"):
        normalize_corners(corners, corner_order=("top_left", "top_right"))

    with pytest.raises(ValueError, match="white_side"):
        compute_homography(corners, white_side="diagonal")

    with pytest.raises(ValueError, match="size"):
        compute_homography(corners, size=0)

    with pytest.raises(ValueError, match="corners"):
        BoardCalibration.from_dict({"white_side": "bottom"})

    with pytest.raises(ValueError, match="2D or 3D"):
        warp_board(np.zeros((10,), dtype=np.uint8), corners)
