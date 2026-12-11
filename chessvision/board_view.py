"""Vẽ bàn cờ và thanh đánh giá bằng OpenCV/NumPy."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import chess
import cv2
import numpy as np

# Danh sách 12 khóa sprite quân cờ (w=Trắng, b=Đen)
PIECE_KEYS: tuple[str, ...] = (
    "wK", "wQ", "wR", "wB", "wN", "wP",
    "bK", "bQ", "bR", "bB", "bN", "bP",
)
_WHITE_BG_THRESHOLD = 245
_PIECE_CACHE: dict[tuple[str, int], dict[str, np.ndarray] | None] = {}

# Màu BGR cho bàn cờ, đánh dấu và thanh eval
LIGHT_SQUARE = (217, 238, 240)
DARK_SQUARE = (99, 138, 181)
LAST_MOVE_COLOR = (100, 220, 245)
WRONG_MOVE_BORDER = (0, 0, 255)
ARROW_COLOR = (60, 180, 60)
WHITE_PIECE_FILL = (250, 250, 250)
WHITE_PIECE_TEXT = (20, 20, 20)
BLACK_PIECE_FILL = (35, 35, 35)
BLACK_PIECE_TEXT = (245, 245, 245)
EVAL_WHITE_COLOR = (240, 240, 240)
EVAL_BLACK_COLOR = (40, 40, 40)


def _square_rect(square: int, size: int, flipped: bool) -> tuple[int, int, int, int]:
    """Trả về (x0, y0, x1, y1) của một ô cờ trên ảnh kích thước size x size."""
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)
    col = 7 - file_idx if flipped else file_idx
    row = rank_idx if flipped else 7 - rank_idx
    x0 = col * size // 8
    y0 = row * size // 8
    x1 = (col + 1) * size // 8
    y1 = (row + 1) * size // 8
    return x0, y0, x1, y1


def _square_center(square: int, size: int, flipped: bool) -> tuple[int, int]:
    """Trả về tâm (cx, cy) của một ô cờ."""
    x0, y0, x1, y1 = _square_rect(square, size, flipped)
    return (x0 + x1) // 2, (y0 + y1) // 2


def _parse_move(move: chess.Move | str) -> chess.Move:
    """Chuyển chuỗi UCI hoặc chess.Move thành chess.Move."""
    if isinstance(move, chess.Move):
        return move
    return chess.Move.from_uci(move)


def _parse_arrow(
    item: chess.Move | str | tuple,
) -> tuple[int, int, tuple[int, int, int]]:
    """Tách (from_sq, to_sq, bgr_color) từ phần tử trong danh sách arrows."""
    color = ARROW_COLOR
    if isinstance(item, (chess.Move, str)):
        mv = _parse_move(item)
        return mv.from_square, mv.to_square, color
    if isinstance(item, tuple) and len(item) == 2:
        first, second = item
        if isinstance(first, (chess.Move, str)) and isinstance(second, tuple) and len(second) == 3:
            mv = _parse_move(first)
            return mv.from_square, mv.to_square, second
        from_sq = chess.parse_square(first) if isinstance(first, str) else int(first)
        to_sq = chess.parse_square(second) if isinstance(second, str) else int(second)
        return from_sq, to_sq, color
    raise ValueError(f"Unsupported arrow specification: {item!r}")


def _piece_key(piece: chess.Piece) -> str:
    """Chuyển chess.Piece thành khóa sprite như 'wK' hoặc 'bP'."""
    prefix = "w" if piece.color == chess.WHITE else "b"
    return f"{prefix}{piece.symbol().upper()}"


def _to_bgra(raw: np.ndarray) -> np.ndarray | None:
    """Chuyển ảnh đọc từ OpenCV sang BGRA; coi nền gần trắng là trong suốt nếu thiếu kênh alpha."""
    if raw.ndim == 2:
        bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    elif raw.ndim == 3 and raw.shape[2] == 3:
        bgr = raw
    elif raw.ndim == 3 and raw.shape[2] == 4:
        return raw
    else:
        return None

    # Kênh alpha: pixel gần trắng thuần trở thành trong suốt
    is_white_bg = np.all(bgr >= _WHITE_BG_THRESHOLD, axis=-1)
    alpha = np.where(is_white_bg, 0, 255).astype(np.uint8)
    return np.dstack([bgr, alpha])


def load_piece_images(folder: str | Path, size: int = 512) -> dict[str, np.ndarray] | None:
    """Nạp và cache 12 sprite PNG quân cờ theo (folder, size), resize về ~85% cạnh ô."""
    if size < 8:
        return None

    folder_path = Path(folder)
    cache_key = (str(folder_path.resolve()), int(size))
    if cache_key in _PIECE_CACHE:
        return _PIECE_CACHE[cache_key]

    if not folder_path.is_dir():
        _PIECE_CACHE[cache_key] = None
        return None

    sprite_side = max(1, int(round((size / 8.0) * 0.85)))
    sprites: dict[str, np.ndarray] = {}
    for key in PIECE_KEYS:
        img_path = folder_path / f"{key}.png"
        if not img_path.is_file():
            _PIECE_CACHE[cache_key] = None
            return None
        raw = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.size == 0:
            _PIECE_CACHE[cache_key] = None
            return None
        bgra = _to_bgra(raw)
        if bgra is None:
            _PIECE_CACHE[cache_key] = None
            return None
        interp = cv2.INTER_AREA if bgra.shape[0] >= sprite_side else cv2.INTER_LINEAR
        sprites[key] = cv2.resize(bgra, (sprite_side, sprite_side), interpolation=interp)

    _PIECE_CACHE[cache_key] = sprites
    return sprites


def _blend_sprite(img: np.ndarray, sprite: np.ndarray, cx: int, cy: int) -> None:
    """Alpha-blend sprite BGRA vào ảnh BGR tại tâm (cx, cy)."""
    sh, sw = sprite.shape[:2]
    ih, iw = img.shape[:2]
    x0 = cx - sw // 2
    y0 = cy - sh // 2
    x1 = x0 + sw
    y1 = y0 + sh

    ix0, iy0 = max(0, x0), max(0, y0)
    ix1, iy1 = min(iw, x1), min(ih, y1)
    if ix0 >= ix1 or iy0 >= iy1:
        return

    sx0, sy0 = ix0 - x0, iy0 - y0
    sx1, sy1 = sx0 + (ix1 - ix0), sy0 + (iy1 - iy0)
    patch = sprite[sy0:sy1, sx0:sx1]

    alpha = patch[:, :, 3:4].astype(np.float32) / 255.0
    fg = patch[:, :, :3].astype(np.float32)
    bg = img[iy0:iy1, ix0:ix1].astype(np.float32)
    blended = fg * alpha + bg * (1.0 - alpha)
    img[iy0:iy1, ix0:ix1] = np.clip(np.round(blended), 0, 255).astype(np.uint8)


def render_board_image(
    board: chess.Board,
    last_move: chess.Move | str | None = None,
    flipped: bool = False,
    size: int = 512,
    wrong_moves: Iterable[chess.Move | str | int] | None = None,
    arrows: Iterable[chess.Move | str | tuple] | None = None,
    piece_images: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Vẽ bàn cờ BGR kích thước (size, size, 3) với quân cờ, highlight, viền đỏ và mũi tên."""
    if size < 8:
        raise ValueError("size must be at least 8")

    img = np.zeros((size, size, 3), dtype=np.uint8)

    # 1. Vẽ 64 ô sáng/tối
    for sq in chess.SQUARES:
        x0, y0, x1, y1 = _square_rect(sq, size, flipped)
        is_light = (chess.square_file(sq) + chess.square_rank(sq)) % 2 == 1
        img[y0:y1, x0:x1] = LIGHT_SQUARE if is_light else DARK_SQUARE

    # 2. Tô màu nước đi gần nhất
    if last_move is not None:
        mv = _parse_move(last_move)
        for sq in (mv.from_square, mv.to_square):
            x0, y0, x1, y1 = _square_rect(sq, size, flipped)
            img[y0:y1, x0:x1] = LAST_MOVE_COLOR

    # 3. Vẽ viền đỏ cho các nước sai
    sq_size = size / 8.0
    border_thick = max(2, int(round(sq_size * 0.08)))
    if wrong_moves is not None:
        wrong_squares: set[int] = set()
        for item in wrong_moves:
            if isinstance(item, int):
                wrong_squares.add(item)
            else:
                mv = _parse_move(item)
                wrong_squares.add(mv.from_square)
                wrong_squares.add(mv.to_square)
        for sq in wrong_squares:
            x0, y0, x1, y1 = _square_rect(sq, size, flipped)
            cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), WRONG_MOVE_BORDER, border_thick)

    # 4. Vẽ quân cờ (sprite PNG nếu đủ 12 ảnh, ngược lại hình tròn + chữ cái)
    use_sprites = piece_images is not None and all(k in piece_images for k in PIECE_KEYS)
    if use_sprites:
        assert piece_images is not None
        for sq, piece in board.piece_map().items():
            cx, cy = _square_center(sq, size, flipped)
            _blend_sprite(img, piece_images[_piece_key(piece)], cx, cy)
    else:
        radius = max(1, int(round(sq_size * 0.36)))
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.3, sq_size / 64.0 * 0.9)
        text_thick = max(1, int(round(sq_size / 32.0)))

        for sq, piece in board.piece_map().items():
            cx, cy = _square_center(sq, size, flipped)
            if piece.color == chess.WHITE:
                fill, outline, text_color = WHITE_PIECE_FILL, WHITE_PIECE_TEXT, WHITE_PIECE_TEXT
            else:
                fill, outline, text_color = BLACK_PIECE_FILL, BLACK_PIECE_TEXT, BLACK_PIECE_TEXT

            cv2.circle(img, (cx, cy), radius, fill, -1, lineType=cv2.LINE_AA)
            cv2.circle(img, (cx, cy), radius, outline, max(1, text_thick // 2), lineType=cv2.LINE_AA)

            label = piece.symbol().upper()
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, text_thick)
            cv2.putText(
                img,
                label,
                (cx - tw // 2, cy + th // 2),
                font,
                font_scale,
                text_color,
                text_thick,
                lineType=cv2.LINE_AA,
            )

    # 5. Vẽ mũi tên gợi ý nước đi
    if arrows is not None:
        arrow_thick = max(2, int(round(sq_size * 0.09)))
        for item in arrows:
            from_sq, to_sq, color = _parse_arrow(item)
            pt1 = _square_center(from_sq, size, flipped)
            pt2 = _square_center(to_sq, size, flipped)
            cv2.arrowedLine(img, pt1, pt2, color, arrow_thick, tipLength=0.25, line_type=cv2.LINE_AA)

    return img


def render_eval_bar(
    win_pct: float,
    height: int = 512,
    flipped: bool = False,
    width: int = 32,
) -> np.ndarray:
    """Vẽ thanh đánh giá dọc BGR chia tỉ lệ theo phần trăm thắng của Trắng (0..100)."""
    if height < 1 or width < 1:
        raise ValueError("height and width must be positive")

    clamped = max(0.0, min(100.0, float(win_pct)))
    white_h = int(round(height * clamped / 100.0))

    bar = np.zeros((height, width, 3), dtype=np.uint8)
    if flipped:
        # Trắng ở trên, Đen ở dưới
        bar[:white_h, :] = EVAL_WHITE_COLOR
        bar[white_h:, :] = EVAL_BLACK_COLOR
    else:
        # Đen ở trên, Trắng ở dưới
        black_h = height - white_h
        bar[:black_h, :] = EVAL_BLACK_COLOR
        bar[black_h:, :] = EVAL_WHITE_COLOR

    return bar
