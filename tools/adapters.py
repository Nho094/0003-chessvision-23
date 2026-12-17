#AI!: Giải thích code dưới đây;
"""Bộ đọc dữ liệu ChessReD và chuyển đổi FEN sang nhãn 3 lớp."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

DEFAULT_CORNER_ORDER: tuple[str, str, str, str] = (
    "top_left",
    "top_right",
    "bottom_right",
    "bottom_left",
)
REQUIRED_CORNER_KEYS: frozenset[str] = frozenset(DEFAULT_CORNER_ORDER)

_CATEGORY_TO_FEN_SYMBOL: dict[str, str] = {
    "white-pawn": "P",
    "white-rook": "R",
    "white-knight": "N",
    "white-bishop": "B",
    "white-queen": "Q",
    "white-king": "K",
    "black-pawn": "p",
    "black-rook": "r",
    "black-knight": "n",
    "black-bishop": "b",
    "black-queen": "q",
    "black-king": "k",
}

_VALID_FEN_PIECES: frozenset[str] = frozenset(_CATEGORY_TO_FEN_SYMBOL.values())


@dataclass(frozen=True)
class ChessReDSample:
    """Một mẫu ảnh ChessReD đã liên kết FEN, mã ván và 4 góc bàn (nếu có)."""

    image_id: int
    image_path: Path
    fen: str
    game_id: int
    corners: np.ndarray | None  # shape (4, 2) float32 theo corner_order, hoặc None
    split: str | None = None
    move_index: int | None = None


_MOVE_INDEX_RE = re.compile(r"IMG(\d+)")


def _parse_move_index(image_path: str | Path) -> int | None:
    """Tách chỉ số nước đi từ số nguyên ngay sau 'IMG' trong tên file ảnh."""
    match = _MOVE_INDEX_RE.search(Path(image_path).stem)
    if match is None:
        return None
    return int(match.group(1))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require_dict(obj: Any, context: str) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object in {context}, got {type(obj).__name__}")
    return obj


def _require_list(obj: Any, context: str) -> list[Any]:
    if not isinstance(obj, list):
        raise ValueError(f"Expected JSON list in {context}, got {type(obj).__name__}")
    return obj


def _require_keys(obj: dict[str, Any], keys: Sequence[str], context: str) -> None:
    missing = [k for k in keys if k not in obj]
    if missing:
        raise ValueError(f"Missing required keys in {context}: {', '.join(missing)}")


def _validate_corner_order(corner_order: Sequence[str]) -> tuple[str, ...]:
    order = tuple(corner_order)
    if len(order) != 4 or set(order) != REQUIRED_CORNER_KEYS:
        raise ValueError(
            f"corner_order must be a permutation of {sorted(REQUIRED_CORNER_KEYS)}, got {list(order)}"
        )
    return order


def _parse_corners(raw: Any, corner_order: tuple[str, ...], context: str) -> np.ndarray:
    corners_obj = _require_dict(raw, context)
    _require_keys(corners_obj, corner_order, context)

    pts: list[list[float]] = []
    for key in corner_order:
        coord = corners_obj[key]
        if not isinstance(coord, (list, tuple)) or len(coord) != 2:
            raise ValueError(f"Corner '{key}' in {context} must be a [x, y] pair")
        x, y = coord[0], coord[1]
        if not (_is_number(x) and _is_number(y)):
            raise ValueError(f"Corner '{key}' in {context} must contain finite numeric coordinates")
        pts.append([float(x), float(y)])
    return np.asarray(pts, dtype=np.float32)


def _parse_categories(raw_categories: Any) -> dict[int, str]:
    items = _require_list(raw_categories, "categories")
    if not items:
        raise ValueError("categories must not be empty")

    cat_by_id: dict[int, str] = {}
    for idx, item in enumerate(items):
        ctx = f"categories[{idx}]"
        obj = _require_dict(item, ctx)
        _require_keys(obj, ("id", "name"), ctx)
        cat_id = obj["id"]
        name = obj["name"]
        if not _is_int(cat_id):
            raise ValueError(f"Invalid integer 'id' in {ctx}: {cat_id!r}")
        if not isinstance(name, str) or (name != "empty" and name not in _CATEGORY_TO_FEN_SYMBOL):
            raise ValueError(f"Unknown category 'name' in {ctx}: {name!r}")
        if cat_id in cat_by_id:
            raise ValueError(f"Duplicate category id {cat_id} in {ctx}")
        cat_by_id[cat_id] = name
    return cat_by_id


_FILES: str = "abcdefgh"
_RANKS: str = "12345678"


def _square_index(file_idx: int, rank: int) -> int:
    """Chỉ số ô 0..63 theo thứ tự chess.SQUARES (a1=0 .. h8=63)."""
    return rank * 8 + file_idx


def _square_name(sq: int) -> str:
    return f"{_FILES[sq % 8]}{_RANKS[sq // 8]}"


def _parse_square_name(pos: Any, context: str) -> int:
    if not isinstance(pos, str) or len(pos) != 2:
        raise ValueError(f"Invalid chessboard_position in {context}: {pos!r}")
    file_idx = _FILES.find(pos[0])
    rank_idx = _RANKS.find(pos[1])
    if file_idx < 0 or rank_idx < 0:
        raise ValueError(f"Invalid chessboard_position in {context}: {pos!r}")
    return _square_index(file_idx, rank_idx)


def _pieces_to_fen(
    pieces: Sequence[dict[str, Any]],
    cat_by_id: dict[int, str],
    image_id: int,
) -> str:
    """Chuyển danh sách quân của một ảnh sang chuỗi FEN (phần bố trí bàn cờ)."""
    board_grid: list[str] = [""] * 64
    seen_squares: set[int] = set()

    for idx, item in enumerate(pieces):
        ctx = f"annotations.pieces[image_id={image_id}, index={idx}]"
        cat_id = item["category_id"]
        if not _is_int(cat_id) or cat_id not in cat_by_id:
            raise ValueError(f"Unknown category_id in {ctx}: {cat_id!r}")
        sq = _parse_square_name(item["chessboard_position"], ctx)
        if sq in seen_squares:
            raise ValueError(
                f"Duplicate piece annotation on square '{_square_name(sq)}' in {ctx}"
            )
        seen_squares.add(sq)

        name = cat_by_id[cat_id]
        if name != "empty":
            board_grid[sq] = _CATEGORY_TO_FEN_SYMBOL[name]

    ranks: list[str] = []
    for rank in range(7, -1, -1):
        row_parts: list[str] = []
        empty_run = 0
        for file_idx in range(8):
            sym = board_grid[_square_index(file_idx, rank)]
            if not sym:
                empty_run += 1
            else:
                if empty_run:
                    row_parts.append(str(empty_run))
                    empty_run = 0
                row_parts.append(sym)
        if empty_run:
            row_parts.append(str(empty_run))
        ranks.append("".join(row_parts))
    return "/".join(ranks)


def _extract_split_map(
    raw_splits: Any,
    use_chessred2k_splits: bool,
) -> dict[int, str]:
    """Đọc ánh xạ image_id -> tên tập (train/val/test) từ khóa splits nếu có."""
    splits_obj = _require_dict(raw_splits, "splits")
    target: dict[str, Any]
    if use_chessred2k_splits and "chessred2k" in splits_obj:
        target = _require_dict(splits_obj["chessred2k"], "splits.chessred2k")
    else:
        target = splits_obj

    split_map: dict[int, str] = {}
    for split_name in ("train", "val", "test"):
        if split_name not in target:
            continue
        entry = target[split_name]
        if isinstance(entry, dict):
            _require_keys(entry, ("image_ids",), f"splits.{split_name}")
            ids_raw = _require_list(entry["image_ids"], f"splits.{split_name}.image_ids")
        else:
            ids_raw = _require_list(entry, f"splits.{split_name}")
        for idx, img_id in enumerate(ids_raw):
            if not _is_int(img_id):
                raise ValueError(
                    f"Invalid image_id in splits.{split_name}[{idx}]: {img_id!r}"
                )
            split_map[img_id] = split_name
    return split_map


def fen_to_labels(fen: str) -> np.ndarray:
    """Chuyển FEN sang mảng uint8 (64,) theo thứ tự chess.SQUARES (0=trống, 1=trắng, 2=đen)."""
    if not isinstance(fen, str) or not fen.strip():
        raise ValueError("FEN must be a non-empty string")

    parts = fen.strip().split()
    if len(parts) not in (1, 6):
        raise ValueError(f"Invalid FEN format (expected 1 or 6 fields): {fen!r}")

    if len(parts) == 6:
        turn, castling, ep, halfmove, fullmove = parts[1:]
        if turn not in ("w", "b"):
            raise ValueError(f"Invalid FEN side to move: {fen!r}")
        if castling != "-" and (
            not castling or any(c not in "KQkq" for c in castling) or len(set(castling)) != len(castling)
        ):
            raise ValueError(f"Invalid FEN castling rights: {fen!r}")
        if ep != "-" and (len(ep) != 2 or ep[0] not in _FILES or ep[1] not in ("3", "6")):
            raise ValueError(f"Invalid FEN en passant square: {fen!r}")
        if not halfmove.isdigit() or not fullmove.isdigit() or int(fullmove) < 1:
            raise ValueError(f"Invalid FEN move counters: {fen!r}")

    placement = parts[0]
    rank_strs = placement.split("/")
    if len(rank_strs) != 8:
        raise ValueError(f"Invalid FEN board placement (expected 8 ranks): {fen!r}")

    labels = np.zeros(64, dtype=np.uint8)
    for fen_rank_idx, rank_str in enumerate(rank_strs):
        if not rank_str:
            raise ValueError(f"Empty rank in FEN: {fen!r}")
        rank = 7 - fen_rank_idx
        file_idx = 0
        prev_was_digit = False
        for ch in rank_str:
            if ch in "12345678":
                if prev_was_digit:
                    raise ValueError(f"Consecutive digits in FEN rank '{rank_str}': {fen!r}")
                file_idx += int(ch)
                prev_was_digit = True
            elif ch in _VALID_FEN_PIECES:
                if file_idx >= 8:
                    raise ValueError(f"Rank '{rank_str}' exceeds 8 squares in FEN: {fen!r}")
                sq = _square_index(file_idx, rank)
                labels[sq] = 1 if ch.isupper() else 2
                file_idx += 1
                prev_was_digit = False
            else:
                raise ValueError(f"Invalid character '{ch}' in FEN: {fen!r}")
        if file_idx != 8:
            raise ValueError(
                f"Rank '{rank_str}' has {file_idx} squares instead of 8 in FEN: {fen!r}"
            )
    return labels


def load_chessred(
    root: str | os.PathLike[str] | None = None,
    *,
    annotations_file: str = "annotations.json",
    corner_order: Sequence[str] = DEFAULT_CORNER_ORDER,
    only_with_corners: bool = False,
    use_chessred2k_splits: bool = True,
) -> list[ChessReDSample]:
    """Đọc tập ChessReD theo lược đồ docs/chessred_format.md.

    Args:
        root: Thư mục gốc dataset; nếu None sẽ đọc biến môi trường CHESSRED_DIR.
        annotations_file: Tên file JSON annotation trong thư mục gốc.
        corner_order: Thứ tự 4 góc đầu ra (mặc định top_left, top_right, bottom_right, bottom_left).
        only_with_corners: Nếu True, chỉ trả về các ảnh có đủ 4 góc (tập con ChessReD2K).
        use_chessred2k_splits: Ưu tiên nhánh splits.chessred2k nếu tồn tại trong JSON.
    """
    order = _validate_corner_order(corner_order)

    if root is None:
        env_root = os.environ.get("CHESSRED_DIR")
        if not env_root:
            raise ValueError("ChessReD root not provided and CHESSRED_DIR is not set")
        root_path = Path(env_root)
    else:
        root_path = Path(root)

    ann_path = root_path / annotations_file
    if not ann_path.is_file():
        raise FileNotFoundError(f"ChessReD annotations file not found: {ann_path}")

    with ann_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    root_obj = _require_dict(data, "annotations.json")
    _require_keys(root_obj, ("images", "annotations", "categories"), "annotations.json")

    cat_by_id = _parse_categories(root_obj["categories"])

    annotations_obj = _require_dict(root_obj["annotations"], "annotations")
    _require_keys(annotations_obj, ("pieces", "corners"), "annotations")
    raw_pieces = _require_list(annotations_obj["pieces"], "annotations.pieces")
    raw_corners = _require_list(annotations_obj["corners"], "annotations.corners")

    pieces_by_image: dict[int, list[dict[str, Any]]] = {}
    for idx, item in enumerate(raw_pieces):
        ctx = f"annotations.pieces[{idx}]"
        obj = _require_dict(item, ctx)
        _require_keys(obj, ("image_id", "category_id", "chessboard_position"), ctx)
        img_id = obj["image_id"]
        if not _is_int(img_id):
            raise ValueError(f"Invalid integer 'image_id' in {ctx}: {img_id!r}")
        pieces_by_image.setdefault(img_id, []).append(obj)

    corners_by_image: dict[int, np.ndarray] = {}
    for idx, item in enumerate(raw_corners):
        ctx = f"annotations.corners[{idx}]"
        obj = _require_dict(item, ctx)
        _require_keys(obj, ("image_id", "corners"), ctx)
        img_id = obj["image_id"]
        if not _is_int(img_id):
            raise ValueError(f"Invalid integer 'image_id' in {ctx}: {img_id!r}")
        if img_id in corners_by_image:
            raise ValueError(f"Duplicate corners annotation for image_id={img_id} in {ctx}")
        corners_by_image[img_id] = _parse_corners(obj["corners"], order, f"{ctx}.corners")

    split_map: dict[int, str] = {}
    if "splits" in root_obj:
        split_map = _extract_split_map(root_obj["splits"], use_chessred2k_splits)

    raw_images = _require_list(root_obj["images"], "images")
    samples: list[ChessReDSample] = []
    seen_image_ids: set[int] = set()

    for idx, item in enumerate(raw_images):
        ctx = f"images[{idx}]"
        obj = _require_dict(item, ctx)
        _require_keys(obj, ("id", "path", "game_id"), ctx)

        img_id = obj["id"]
        rel_path = obj["path"]
        game_id = obj["game_id"]

        if not _is_int(img_id):
            raise ValueError(f"Invalid integer 'id' in {ctx}: {img_id!r}")
        if img_id in seen_image_ids:
            raise ValueError(f"Duplicate image id {img_id} in {ctx}")
        seen_image_ids.add(img_id)

        if not isinstance(rel_path, str) or not rel_path.strip():
            raise ValueError(f"Invalid 'path' in {ctx}: {rel_path!r}")
        if not _is_int(game_id):
            raise ValueError(f"Invalid integer 'game_id' in {ctx}: {game_id!r}")

        corners = corners_by_image.get(img_id)
        if only_with_corners and corners is None:
            continue

        fen = _pieces_to_fen(pieces_by_image.get(img_id, ()), cat_by_id, img_id)
        samples.append(
            ChessReDSample(
                image_id=img_id,
                image_path=root_path / rel_path,
                fen=fen,
                game_id=game_id,
                corners=corners,
                split=split_map.get(img_id),
                move_index=_parse_move_index(rel_path),
            )
        )

    return samples
