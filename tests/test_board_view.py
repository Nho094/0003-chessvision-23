"""Kiểm thử nhanh trên CPU cho chessvision.board_view."""

from __future__ import annotations

from pathlib import Path

import chess
import cv2
import numpy as np
import pytest

from chessvision.board_view import (
    ARROW_COLOR,
    BLACK_PIECE_FILL,
    DARK_SQUARE,
    EVAL_BLACK_COLOR,
    EVAL_WHITE_COLOR,
    LAST_MOVE_COLOR,
    LIGHT_SQUARE,
    PIECE_KEYS,
    WHITE_PIECE_FILL,
    WRONG_MOVE_BORDER,
    load_piece_images,
    render_board_image,
    render_eval_bar,
)


def test_render_board_shape_and_colors() -> None:
    board = chess.Board(None)  # Bàn trống
    img = render_board_image(board, size=256)
    assert img.shape == (256, 256, 3)
    assert img.dtype == np.uint8

    # a8 ở góc trên trái (ô sáng), a1 ở góc dưới trái (ô tối)
    assert tuple(img[16, 16]) == LIGHT_SQUARE
    assert tuple(img[256 - 16, 16]) == DARK_SQUARE

    # Khi lật bàn, góc trên trái là h1 (ô sáng), góc dưới trái là h8 (ô tối)
    flipped_img = render_board_image(board, flipped=True, size=256)
    assert tuple(flipped_img[16, 16]) == LIGHT_SQUARE
    assert tuple(flipped_img[256 - 16, 16]) == DARK_SQUARE


def test_render_board_pieces_and_flip() -> None:
    board = chess.Board()
    img = render_board_image(board, size=512)
    assert img.shape == (512, 512, 3)

    # Ô a1 (rank 1, file a) có quân Trắng ở góc dưới trái; a8 có quân Đen ở góc trên trái
    a1_patch = img[512 - 64 : 512, 0:64]
    a8_patch = img[0:64, 0:64]
    assert np.any(np.all(a1_patch == WHITE_PIECE_FILL, axis=-1))
    assert np.any(np.all(a8_patch == BLACK_PIECE_FILL, axis=-1))

    # Lật bàn: góc trên trái là h1 (quân Trắng), góc dưới trái là h8 (quân Đen)
    flipped_img = render_board_image(board, flipped=True, size=512)
    top_left = flipped_img[0:64, 0:64]
    bottom_left = flipped_img[512 - 64 : 512, 0:64]
    assert np.any(np.all(top_left == WHITE_PIECE_FILL, axis=-1))
    assert np.any(np.all(bottom_left == BLACK_PIECE_FILL, axis=-1))


def test_render_board_last_move_highlight() -> None:
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")
    board.push(move)

    base = render_board_image(board, size=512)
    highlighted = render_board_image(board, last_move=move, size=512)

    # Góc của ô e2 (col=4, row=6) phải mang màu highlight
    assert tuple(highlighted[6 * 64 + 2, 4 * 64 + 2]) == LAST_MOVE_COLOR
    assert tuple(base[6 * 64 + 2, 4 * 64 + 2]) != LAST_MOVE_COLOR
    # Góc của ô e4 (col=4, row=4) cũng mang màu highlight
    assert tuple(highlighted[4 * 64 + 2, 4 * 64 + 2]) == LAST_MOVE_COLOR


def test_render_board_wrong_moves_red_border() -> None:
    board = chess.Board()
    move = chess.Move.from_uci("g1f3")
    board.push(move)

    img = render_board_image(board, wrong_moves=[move], size=512)
    # Viền trên của ô f3 (col=5, row=5) có pixel đỏ thuần BGR=(0, 0, 255)
    f3_patch = img[5 * 64 : 6 * 64, 5 * 64 : 6 * 64]
    assert np.any(np.all(f3_patch == WRONG_MOVE_BORDER, axis=-1))


def test_render_board_arrows() -> None:
    board = chess.Board(None)
    base = render_board_image(board, size=512)
    with_arrow = render_board_image(board, arrows=[chess.Move.from_uci("e2e4")], size=512)

    # Điểm giữa đoạn e2->e4 nằm trên ô e3 (col=4, row=5)
    mid_x = 4 * 64 + 32
    mid_y = 5 * 64 + 32
    assert tuple(with_arrow[mid_y, mid_x]) == ARROW_COLOR
    assert tuple(base[mid_y, mid_x]) != ARROW_COLOR


@pytest.mark.parametrize("win_pct", [0.0, 25.0, 50.0, 75.0, 100.0])
def test_render_eval_bar_ratios(win_pct: float) -> None:
    height = 200
    bar = render_eval_bar(win_pct, height=height, flipped=False)
    assert bar.shape[0] == height
    assert bar.shape[2] == 3
    assert bar.dtype == np.uint8

    white_rows = int(np.sum(np.all(bar[:, 0] == EVAL_WHITE_COLOR, axis=-1)))
    black_rows = int(np.sum(np.all(bar[:, 0] == EVAL_BLACK_COLOR, axis=-1)))
    expected_white = int(round(height * win_pct / 100.0))

    assert white_rows == expected_white
    assert black_rows == height - expected_white

    if 0 < expected_white < height:
        # Không lật: Đen ở trên, Trắng ở dưới
        assert tuple(bar[0, 0]) == EVAL_BLACK_COLOR
        assert tuple(bar[-1, 0]) == EVAL_WHITE_COLOR

    flipped_bar = render_eval_bar(win_pct, height=height, flipped=True)
    if 0 < expected_white < height:
        # Lật: Trắng ở trên, Đen ở dưới
        assert tuple(flipped_bar[0, 0]) == EVAL_WHITE_COLOR
        assert tuple(flipped_bar[-1, 0]) == EVAL_BLACK_COLOR


def test_render_eval_bar_clamps_out_of_range() -> None:
    bar_low = render_eval_bar(-20.0, height=100)
    bar_high = render_eval_bar(150.0, height=100)
    assert np.all(bar_low == EVAL_BLACK_COLOR)
    assert np.all(bar_high == EVAL_WHITE_COLOR)


def _write_sprite_set(
    folder: Path,
    with_alpha: bool = True,
    colors: dict[str, tuple[int, int, int]] | None = None,
) -> None:
    """Tạo đủ 12 file PNG giả lập trong thư mục tạm."""
    folder.mkdir(parents=True, exist_ok=True)
    for key in PIECE_KEYS:
        bgr = (colors or {}).get(key, (10, 200, 10) if key.startswith("w") else (200, 10, 10))
        if with_alpha:
            img = np.zeros((64, 64, 4), dtype=np.uint8)
            img[16:48, 16:48, :3] = bgr
            img[16:48, 16:48, 3] = 255
        else:
            # Nền gần trắng (252, 252, 252), phần giữa có màu
            img = np.full((64, 64, 3), 252, dtype=np.uint8)
            img[16:48, 16:48] = bgr
        assert cv2.imwrite(str(folder / f"{key}.png"), img)


def test_load_piece_images_alpha_and_size(tmp_path: Path) -> None:
    sprite_dir = tmp_path / "bgra_sprites"
    _write_sprite_set(sprite_dir, with_alpha=True, colors={"wK": (0, 220, 0)})

    sprites = load_piece_images(sprite_dir, size=512)
    assert sprites is not None
    assert set(sprites.keys()) == set(PIECE_KEYS)

    expected_side = int(round((512 / 8.0) * 0.85))
    assert sprites["wK"].shape == (expected_side, expected_side, 4)

    board = chess.Board(None)
    board.set_piece_at(chess.E4, chess.Piece(chess.KING, chess.WHITE))
    rendered = render_board_image(board, size=512, piece_images=sprites)

    # Ô e4: col=4, row=4 -> tâm (4*64+32, 4*64+32) mang màu xanh lá của sprite
    assert tuple(rendered[4 * 64 + 32, 4 * 64 + 32]) == (0, 220, 0)
    # Góc ô e4 (vùng trong suốt của sprite) vẫn giữ màu nền ô sáng
    assert tuple(rendered[4 * 64 + 2, 4 * 64 + 2]) == LIGHT_SQUARE


def test_load_piece_images_white_bg_transparency_fallback(tmp_path: Path) -> None:
    sprite_dir = tmp_path / "bgr_white_bg"
    _write_sprite_set(sprite_dir, with_alpha=False, colors={"bQ": (220, 30, 30)})

    sprites = load_piece_images(sprite_dir, size=512)
    assert sprites is not None
    assert sprites["bQ"].shape[2] == 4
    # Góc nền gần trắng phải có alpha = 0, tâm có alpha = 255
    assert sprites["bQ"][0, 0, 3] == 0
    mid = sprites["bQ"].shape[0] // 2
    assert sprites["bQ"][mid, mid, 3] == 255

    board = chess.Board(None)
    board.set_piece_at(chess.A1, chess.Piece(chess.QUEEN, chess.BLACK))
    rendered = render_board_image(board, size=512, piece_images=sprites)

    # Ô a1 (ô tối) ở góc dưới trái: tâm mang màu sprite, góc giữ màu DARK_SQUARE
    assert tuple(rendered[7 * 64 + 32, 32]) == (220, 30, 30)
    assert tuple(rendered[7 * 64 + 2, 2]) == DARK_SQUARE


def test_load_piece_images_caching(tmp_path: Path) -> None:
    sprite_dir = tmp_path / "cached_sprites"
    _write_sprite_set(sprite_dir, with_alpha=True)

    first = load_piece_images(sprite_dir, size=512)
    assert first is not None

    # Xóa một file sau lần nạp đầu: gọi lại cùng (folder, size) phải trả đúng bản cache
    (sprite_dir / "wP.png").unlink()
    second = load_piece_images(sprite_dir, size=512)
    assert second is first

    # Kích thước khác chưa được cache -> gặp file thiếu và trả None
    assert load_piece_images(sprite_dir, size=256) is None


def test_render_board_sprite_placement_and_flip(tmp_path: Path) -> None:
    sprite_dir = tmp_path / "placement_sprites"
    _write_sprite_set(
        sprite_dir,
        with_alpha=True,
        colors={"wR": (10, 240, 240), "bN": (240, 10, 240)},
    )
    sprites = load_piece_images(sprite_dir, size=256)
    assert sprites is not None

    board = chess.Board(None)
    board.set_piece_at(chess.A1, chess.Piece(chess.ROOK, chess.WHITE))
    board.set_piece_at(chess.H8, chess.Piece(chess.KNIGHT, chess.BLACK))

    normal = render_board_image(board, flipped=False, size=256, piece_images=sprites)
    # Bình thường: a1 ở góc dưới trái (col=0, row=7), h8 ở góc trên phải (col=7, row=0)
    assert tuple(normal[7 * 32 + 16, 16]) == (10, 240, 240)
    assert tuple(normal[16, 7 * 32 + 16]) == (240, 10, 240)

    flipped = render_board_image(board, flipped=True, size=256, piece_images=sprites)
    # Lật bàn: a1 ở góc trên phải (col=7, row=0), h8 ở góc dưới trái (col=0, row=7)
    assert tuple(flipped[16, 7 * 32 + 16]) == (10, 240, 240)
    assert tuple(flipped[7 * 32 + 16, 16]) == (240, 10, 240)


def test_load_piece_images_missing_and_fallback_rendering(tmp_path: Path) -> None:
    # Thư mục không tồn tại -> trả None, không báo lỗi
    assert load_piece_images(tmp_path / "does_not_exist", size=512) is None

    # Thiếu 1 trong 12 file -> trả None
    incomplete_dir = tmp_path / "incomplete"
    _write_sprite_set(incomplete_dir, with_alpha=True)
    (incomplete_dir / "bK.png").unlink()
    assert load_piece_images(incomplete_dir, size=512) is None

    # File hỏng không đọc được -> trả None
    corrupt_dir = tmp_path / "corrupt"
    _write_sprite_set(corrupt_dir, with_alpha=True)
    (corrupt_dir / "wQ.png").write_bytes(b"not a png")
    assert load_piece_images(corrupt_dir, size=512) is None

    # Khi piece_images là None hoặc thiếu khóa -> fallback về hình tròn + chữ cái
    board = chess.Board()
    baseline = render_board_image(board, size=256)
    fallback_none = render_board_image(board, size=256, piece_images=None)
    fallback_partial = render_board_image(board, size=256, piece_images={"wK": np.zeros((27, 27, 4), dtype=np.uint8)})
    assert np.array_equal(baseline, fallback_none)
    assert np.array_equal(baseline, fallback_partial)
