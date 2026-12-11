"""Tạo ảnh xem trước bàn cờ đã warp kèm lưới 8x8, nhãn a1/h8 và đánh dấu quân P/p theo FEN."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from chessvision.board_warp import (
    DEFAULT_CORNER_ORDER,
    validate_corner_order,
    validate_white_side,
    warp_board,
)
from tools.adapters import ChessReDSample, fen_to_labels, load_chessred


def _evenly_spaced_indices(total: int, k: int) -> list[int]:
    """Chọn k chỉ số phân bố đều trong khoảng [0, total - 1]."""
    if k <= 0 or total <= 0:
        return []
    if k >= total:
        return list(range(total))
    if k == 1:
        return [0]
    return [round(i * (total - 1) / (k - 1)) for i in range(k)]


def select_evenly_across_games(
    samples: Sequence[ChessReDSample],
    count: int = 6,
) -> list[ChessReDSample]:
    """Chọn tối đa `count` mẫu phân bố đều giữa các ván (game_id)."""
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")
    if not samples:
        return []

    by_game: dict[int, list[ChessReDSample]] = {}
    for sample in samples:
        by_game.setdefault(sample.game_id, []).append(sample)

    game_ids = sorted(by_game)
    for gid in game_ids:
        by_game[gid].sort(
            key=lambda s: (s.move_index if s.move_index is not None else -1, s.image_id)
        )

    target = min(count, len(samples))
    num_games = len(game_ids)

    if num_games >= target:
        chosen_games = [game_ids[i] for i in _evenly_spaced_indices(num_games, target)]
        return [by_game[gid][0] for gid in chosen_games]

    # Phân bổ số lượng mẫu đều giữa các ván khi số ván ít hơn target.
    quotas: dict[int, int] = {gid: 0 for gid in game_ids}
    remaining = target
    while remaining > 0:
        progressed = False
        for gid in game_ids:
            if remaining == 0:
                break
            if quotas[gid] < len(by_game[gid]):
                quotas[gid] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break

    selected: list[ChessReDSample] = []
    for gid in game_ids:
        k = quotas[gid]
        if k > 0:
            group = by_game[gid]
            for idx in _evenly_spaced_indices(len(group), k):
                selected.append(group[idx])
    return selected


def draw_warp_overlay(warped: np.ndarray, fen: str) -> np.ndarray:
    """Vẽ lưới 8x8, nhãn a1/h8 và ký hiệu P (trắng) / p (đen) theo FEN lên ảnh đã warp."""
    if warped.ndim == 2:
        canvas = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
    elif warped.ndim == 3:
        canvas = warped.copy()
    else:
        raise ValueError(f"warped image must be 2D or 3D, got shape {warped.shape}")

    height, width = canvas.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError(f"warped image has invalid dimensions: {(height, width)}")

    labels = fen_to_labels(fen)
    cell_w = width / 8.0
    cell_h = height / 8.0

    # Vẽ lưới 8x8.
    grid_color = (0, 255, 0)
    for i in range(9):
        x = min(width - 1, int(round(i * cell_w)))
        y = min(height - 1, int(round(i * cell_h)))
        cv2.line(canvas, (x, 0), (x, height - 1), grid_color, 1, cv2.LINE_8)
        cv2.line(canvas, (0, y), (width - 1, y), grid_color, 1, cv2.LINE_8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale_marker = max(0.35, min(cell_w, cell_h) / 90.0)
    scale_corner = max(0.35, min(cell_w, cell_h) / 110.0)

    # Đánh dấu P (trắng) và p (đen) trên các ô có quân (chess.SQUARES: a1=0 .. h8=63).
    for sq in range(64):
        state = int(labels[sq])
        if state == 0:
            continue
        file_idx = sq % 8
        rank_idx = sq // 8
        row = 7 - rank_idx
        col = file_idx

        marker = "P" if state == 1 else "p"
        color = (255, 255, 255) if state == 1 else (0, 0, 255)
        (tw, th), _ = cv2.getTextSize(marker, font, scale_marker, 2)
        cx = int(round((col + 0.5) * cell_w - tw / 2.0))
        cy = int(round((row + 0.5) * cell_h + th / 2.0))
        cv2.putText(canvas, marker, (cx, cy), font, scale_marker, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, marker, (cx, cy), font, scale_marker, color, 1, cv2.LINE_AA)

    # Ghi nhãn a1 (góc dưới-trái: col=0, row=7) và h8 (góc trên-phải: col=7, row=0).
    corner_specs = (
        ("a1", 0, 7),
        ("h8", 7, 0),
    )
    for text, col, row in corner_specs:
        x0 = int(round(col * cell_w)) + 4
        y0 = int(round((row + 1) * cell_h)) - 6
        cv2.putText(canvas, text, (x0, y0), font, scale_corner, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, text, (x0, y0), font, scale_corner, (0, 255, 255), 1, cv2.LINE_AA)

    return canvas


def generate_previews(
    *,
    root: str | os.PathLike[str] | None = None,
    annotations_file: str = "annotations.json",
    output_dir: str | os.PathLike[str] = "previews",
    count: int = 6,
    corner_order: Sequence[str] = DEFAULT_CORNER_ORDER,
    white_side: str = "bottom",
    size: int = 512,
) -> list[Path]:
    """Đọc annotation, chọn ảnh đều giữa các ván, warp, vẽ lưới/FEN và lưu PNG vào output_dir."""
    order = validate_corner_order(corner_order)
    side = validate_white_side(white_side)
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")

    samples = load_chessred(
        root=root,
        annotations_file=annotations_file,
        corner_order=order,
        only_with_corners=True,
    )
    selected = select_evenly_across_games(samples, count=count)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for sample in selected:
        if sample.corners is None:
            continue
        image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {sample.image_path}")

        warped = warp_board(
            image,
            sample.corners,
            corner_order=order,
            white_side=side,
            size=size,
        )
        overlay = draw_warp_overlay(warped, sample.fen)
        target = out_path / f"game{sample.game_id:03d}_img{sample.image_id:05d}.png"
        if not cv2.imwrite(str(target), overlay):
            raise OSError(f"Failed to write preview image: {target}")
        written.append(target)

    return written


def build_parser() -> argparse.ArgumentParser:
    """Tạo bộ phân tích tham số dòng lệnh cho tools/preview_warp.py."""
    parser = argparse.ArgumentParser(
        description="Generate warped board previews with 8x8 grid, a1/h8 labels, and FEN markers."
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Dataset root directory (defaults to CHESSRED_DIR).",
    )
    parser.add_argument(
        "--annotations",
        default="annotations.json",
        help="Annotations JSON filename inside root (default: annotations.json).",
    )
    parser.add_argument(
        "--output-dir",
        default="previews",
        help="Directory to write PNG previews (default: previews).",
    )
    parser.add_argument(
        "-n",
        "--count",
        type=int,
        default=6,
        help="Number of preview images to generate (default: 6).",
    )
    parser.add_argument(
        "--corner-order",
        nargs=4,
        default=list(DEFAULT_CORNER_ORDER),
        help="Corner order permutation of top_left top_right bottom_right bottom_left.",
    )
    parser.add_argument(
        "--white-side",
        default="bottom",
        choices=("bottom", "top", "left", "right"),
        help="Side of the board where white pieces start (default: bottom).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=512,
        help="Warped square output size in pixels (default: 512).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Điểm vào CLI cho python -m tools.preview_warp."""
    args = build_parser().parse_args(argv)
    written = generate_previews(
        root=args.root,
        annotations_file=args.annotations,
        output_dir=args.output_dir,
        count=args.count,
        corner_order=args.corner_order,
        white_side=args.white_side,
        size=args.size,
    )
    print(f"Wrote {len(written)} preview(s) to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
