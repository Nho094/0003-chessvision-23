from __future__ import annotations

import chess
import cv2
import numpy as np
import pytest
import torch

from chessvision.board_warp import warp_board
from chessvision.squares import (
    slice_squares,
    slice_squares_rgb,
    square_crop_box,
    squares,
)


def _make_indexed_board_512() -> np.ndarray:
    """Tạo ảnh bàn cờ 512x512 RGB với màu duy nhất theo (file, rank) ở hướng white_side='bottom'."""
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    for sq in chess.SQUARES:
        file_idx = chess.square_file(sq)
        rank_idx = chess.square_rank(sq)
        row = 7 - rank_idx
        col = file_idx
        color = (file_idx * 32, rank_idx * 32, (sq * 3) % 256)
        cv2.rectangle(
            img,
            (col * 64, row * 64),
            ((col + 1) * 64 - 1, (row + 1) * 64 - 1),
            color,
            -1,
        )
    return img


def test_slice_squares_contract_and_chess_squares_order() -> None:
    board = _make_indexed_board_512()
    tensor = slice_squares(board, margin=0.0, extra_top=0.0)

    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (64, 3, 64, 64)
    assert tensor.dtype == torch.float32
    assert tensor.device.type == "cpu"
    assert float(tensor.min()) >= 0.0
    assert float(tensor.max()) <= 1.0
    assert torch.equal(tensor, squares(board, margin=0.0, extra_top=0.0))

    # Kiểm tra đúng thứ tự chess.SQUARES cho toàn bộ 64 ô
    for sq in chess.SQUARES:
        file_idx = chess.square_file(sq)
        rank_idx = chess.square_rank(sq)
        expected = np.array([file_idx * 32, rank_idx * 32, (sq * 3) % 256], dtype=np.float32) / 255.0
        center_rgb = tensor[sq, :, 32, 32].numpy()
        assert np.allclose(center_rgb, expected, atol=1e-4), f"Mismatch at {chess.square_name(sq)}"


def test_margin_extra_top_and_boundary_clamping() -> None:
    # Kiểm tra kẹp biên an toàn ở 4 góc với margin lớn và extra_top > 0
    for sq in (chess.A1, chess.H1, chess.A8, chess.H8):
        x0, y0, x1, y1 = square_crop_box(sq, 512, 512, margin=0.5, extra_top=0.5)
        assert 0 <= x0 < x1 <= 512
        assert 0 <= y0 < y1 <= 512

    # Ô giữa bàn (e4): margin > 0 mở rộng cả 4 phía và thu được màu từ 4 ô kề
    x0_m0, y0_m0, x1_m0, y1_m0 = square_crop_box(chess.E4, 512, 512, margin=0.0, extra_top=0.0)
    x0_m2, y0_m2, x1_m2, y1_m2 = square_crop_box(chess.E4, 512, 512, margin=0.2, extra_top=0.0)
    assert x0_m2 < x0_m0 and x1_m2 > x1_m0
    assert y0_m2 < y0_m0 and y1_m2 > y1_m0

    # Vẽ màu xanh lá quanh e4 (để trống e4=0); margin=0.2 phải thấy màu ở cả 4 mép crop e4
    img_margin = np.full((512, 512, 3), (0, 255, 0), dtype=np.uint8)
    cv2.rectangle(img_margin, (x0_m0, y0_m0), (x1_m0 - 1, y1_m0 - 1), (0, 0, 0), -1)
    e4_no_margin = slice_squares_rgb(img_margin, margin=0.0, extra_top=0.0)[chess.E4]
    e4_with_margin = slice_squares_rgb(img_margin, margin=0.2, extra_top=0.0)[chess.E4]
    assert e4_no_margin.max() == 0
    assert e4_with_margin[0, 32, 1] == 255    # mép trên
    assert e4_with_margin[63, 32, 1] == 255   # mép dưới
    assert e4_with_margin[32, 0, 1] == 255    # mép trái
    assert e4_with_margin[32, 63, 1] == 255   # mép phải

    # Ô giữa bàn (e4): extra_top mở rộng vùng cắt lên phía trên (y0 nhỏ hơn)
    _, y0_base, _, y1_base = square_crop_box(chess.E4, 512, 512, margin=0.2, extra_top=0.0)
    _, y0_extra, _, y1_extra = square_crop_box(chess.E4, 512, 512, margin=0.2, extra_top=0.5)
    assert y0_extra < y0_base
    assert y1_extra == y1_base

    # Ảnh có dải màu đỏ ở ô e5 (ngay phía trên e4); extra_top=0.5 phải thu được màu đỏ ở mép trên crop e4
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    # e5 = file 4, rank 4 -> row 3, col 4 -> y in [192, 256), x in [256, 320)
    cv2.rectangle(img, (256, 192), (319, 255), (255, 0, 0), -1)
    crops_no_extra = slice_squares_rgb(img, margin=0.0, extra_top=0.0)
    crops_with_extra = slice_squares_rgb(img, margin=0.0, extra_top=0.5)

    assert crops_no_extra[chess.E4].max() == 0
    assert crops_with_extra[chess.E4][0, 32, 0] == 255


@pytest.mark.parametrize("white_side", ["bottom", "top", "left", "right"])
def test_orientation_matches_board_warp(white_side: str) -> None:
    canonical = _make_indexed_board_512()
    # Xoay ngược để tạo ảnh chưa chuẩn hóa có quân trắng nằm ở cạnh white_side
    if white_side == "bottom":
        rotated = canonical
    elif white_side == "left":
        rotated = cv2.rotate(canonical, cv2.ROTATE_90_CLOCKWISE)
    elif white_side == "top":
        rotated = cv2.rotate(canonical, cv2.ROTATE_180)
    else:
        rotated = cv2.rotate(canonical, cv2.ROTATE_90_COUNTERCLOCKWISE)

    # Cắt trực tiếp với white_side phải khớp với cắt sau khi warp_board chuẩn hóa về white_side='bottom'
    corners = np.array([[0, 0], [511, 0], [511, 511], [0, 511]], dtype=np.float32)
    warped = warp_board(rotated, corners, white_side=white_side, size=512)

    from_oriented = slice_squares(rotated, margin=0.0, white_side=white_side)
    from_warped = slice_squares(warped, margin=0.0, white_side="bottom")
    assert torch.allclose(from_oriented, from_warped, atol=1e-4)


def test_validation_errors() -> None:
    board = _make_indexed_board_512()

    with pytest.raises(ValueError, match="shape"):
        slice_squares(np.zeros((512, 512), dtype=np.uint8))

    with pytest.raises(ValueError, match="margin"):
        slice_squares(board, margin=-0.1)

    with pytest.raises(ValueError, match="extra_top"):
        slice_squares(board, extra_top=-0.2)

    with pytest.raises(ValueError, match="tile_size"):
        slice_squares(board, tile_size=0)

    with pytest.raises(ValueError, match="white_side"):
        slice_squares(board, white_side="invalid")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_float_image_normalization(dtype: np.dtype) -> None:
    board_u8 = _make_indexed_board_512()
    expected = slice_squares(board_u8, margin=0.0, extra_top=0.0)

    board_unit = (board_u8.astype(dtype) / 255.0)
    board_255 = board_u8.astype(dtype)

    out_unit = slice_squares(board_unit, margin=0.0, extra_top=0.0)
    out_255 = slice_squares(board_255, margin=0.0, extra_top=0.0)

    for out in (out_unit, out_255):
        assert out.dtype == torch.float32
        assert float(out.min()) >= 0.0
        assert float(out.max()) <= 1.0
        assert torch.allclose(out, expected, atol=1e-5)

    # Giá trị vượt biên được kẹp gọn vào [0, 1]
    board_oob = board_unit.copy()
    board_oob[0, 0, 0] = -0.5
    out_oob = slice_squares(board_oob, margin=0.0, extra_top=0.0)
    assert float(out_oob.min()) >= 0.0
    assert float(out_oob.max()) <= 1.0


def test_deprecated_corner_order_backward_compatible() -> None:
    board = _make_indexed_board_512()
    base_rgb = slice_squares_rgb(board, margin=0.0)
    base_tensor = slice_squares(board, margin=0.0)

    for corner_order in (("top_left", "top_right", "bottom_right", "bottom_left"), ("top_left", "top_right"), None):
        rgb = slice_squares_rgb(board, margin=0.0, corner_order=corner_order)
        tensor = slice_squares(board, margin=0.0, corner_order=corner_order)
        assert np.array_equal(rgb, base_rgb)
        assert torch.equal(tensor, base_tensor)
