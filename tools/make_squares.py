"""Tạo tập dữ liệu ô cờ dạng numpy memmap (uint8 NHWC) từ ChessReD2K hoặc nguồn tự chụp."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from numpy.lib.format import open_memmap
import yaml

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from chessvision.board_warp import (
    DEFAULT_CORNER_ORDER,
    validate_corner_order,
    validate_white_side,
    warp_board,
)
from chessvision.squares import slice_squares_rgb
from tools.adapters import ChessReDSample, fen_to_labels, load_chessred

SPLITS: tuple[str, str, str] = ("train", "val", "test")
VALID_SPLITS: frozenset[str] = frozenset(SPLITS)


def default_output_dir() -> Path:
    """Trả về thư mục ghi ô đã cắt từ CHESS_SQUARES_DIR hoặc mặc định data/squares."""
    return Path(os.environ.get("CHESS_SQUARES_DIR") or "data/squares")


def load_own_samples(
    root: str | os.PathLike[str],
    *,
    annotations_file: str = "annotations.json",
    corner_order: Sequence[str] = DEFAULT_CORNER_ORDER,
) -> list[ChessReDSample]:
    """Đọc nguồn ảnh tự chụp (own) từ file JSON danh sách mẫu."""
    order = validate_corner_order(corner_order)
    root_path = Path(root)
    ann_path = root_path / annotations_file
    if not ann_path.is_file():
        raise FileNotFoundError(f"Own dataset annotations file not found: {ann_path}")

    raw = json.loads(ann_path.read_text(encoding="utf-8"))
    items = raw["samples"] if isinstance(raw, dict) and "samples" in raw else raw
    if not isinstance(items, list):
        raise ValueError("Own annotations must be a JSON list or an object with 'samples' list")

    samples: list[ChessReDSample] = []
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"samples[{idx}] must be a JSON object")
        missing = [k for k in ("image_id", "path", "fen", "game_id", "corners") if k not in item]
        if missing:
            raise ValueError(f"samples[{idx}] missing required keys: {', '.join(missing)}")

        raw_corners = item["corners"]
        if isinstance(raw_corners, Mapping):
            missing_c = [k for k in order if k not in raw_corners]
            if missing_c:
                raise ValueError(f"samples[{idx}].corners missing keys: {', '.join(missing_c)}")
            corners = np.asarray([raw_corners[k] for k in order], dtype=np.float32)
        else:
            corners = np.asarray(raw_corners, dtype=np.float32)
        if corners.shape != (4, 2):
            raise ValueError(f"samples[{idx}].corners must have shape (4, 2), got {corners.shape}")

        split = item.get("split")
        if split is not None and split not in VALID_SPLITS:
            raise ValueError(f"samples[{idx}].split must be one of {SPLITS}, got {split!r}")

        raw_move_index = item.get("move_index")
        move_index: int | None = None
        if raw_move_index is not None:
            if isinstance(raw_move_index, bool) or not isinstance(raw_move_index, int):
                raise ValueError(
                    f"samples[{idx}].move_index must be an integer or null, got {raw_move_index!r}"
                )
            move_index = raw_move_index

        samples.append(
            ChessReDSample(
                image_id=int(item["image_id"]),
                image_path=root_path / str(item["path"]),
                fen=str(item["fen"]),
                game_id=int(item["game_id"]),
                corners=corners,
                split=split,
                move_index=move_index,
            )
        )
    return samples


def partition_by_game(
    samples: Sequence[ChessReDSample],
    *,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    use_official_splits: bool = True,
) -> dict[str, list[ChessReDSample]]:
    """Chia danh sách mẫu vào train/val/test theo mã ván, đảm bảo không rò rỉ ván giữa các tập."""
    if len(ratios) != 3 or any(r < 0.0 for r in ratios) or sum(ratios) <= 0.0:
        raise ValueError(f"ratios must be 3 non-negative numbers with positive sum, got {ratios}")

    buckets: dict[str, list[ChessReDSample]] = {s: [] for s in SPLITS}
    if not samples:
        return buckets

    all_have_official = use_official_splits and all(
        sample.split in VALID_SPLITS for sample in samples
    )
    if all_have_official:
        game_to_split: dict[int, str] = {}
        for sample in samples:
            assert sample.split is not None
            prev = game_to_split.get(sample.game_id)
            if prev is not None and prev != sample.split:
                raise ValueError(
                    f"Game {sample.game_id} appears in multiple official splits: {prev} and {sample.split}"
                )
            game_to_split[sample.game_id] = sample.split
            buckets[sample.split].append(sample)
        return buckets

    game_ids = sorted({sample.game_id for sample in samples})
    rng = random.Random(seed)
    rng.shuffle(game_ids)

    n_games = len(game_ids)
    total_ratio = sum(ratios)
    norm_ratios = [r / total_ratio for r in ratios]

    counts = [int(n_games * r) for r in norm_ratios]
    remainder = n_games - sum(counts)
    # Phân bổ phần dư theo thứ tự phần thập phân lớn nhất
    fracs = sorted(
        range(3),
        key=lambda i: (n_games * norm_ratios[i] - counts[i], norm_ratios[i]),
        reverse=True,
    )
    for i in range(remainder):
        counts[fracs[i]] += 1

    # Với >= 3 ván và tỷ lệ dương, đảm bảo mỗi tập có ít nhất 1 ván
    if n_games >= 3 and all(r > 0.0 for r in norm_ratios):
        for idx in range(3):
            if counts[idx] == 0:
                donor = max(range(3), key=lambda i: counts[i])
                counts[donor] -= 1
                counts[idx] += 1

    game_to_split = {}
    cursor = 0
    for split_name, count in zip(SPLITS, counts):
        for gid in game_ids[cursor : cursor + count]:
            game_to_split[gid] = split_name
        cursor += count

    for sample in samples:
        buckets[game_to_split[sample.game_id]].append(sample)
    return buckets


def _write_split(
    split_name: str,
    split_samples: Sequence[ChessReDSample],
    output_dir: Path,
    *,
    corner_order: tuple[str, str, str, str],
    white_side: str,
    margin: float,
    extra_top: float,
    tile_size: int,
    board_size: int,
) -> dict[str, Any]:
    """Warp, cắt 64 ô và ghi x_{split}.npy, y_{split}.npy, meta_{split}.json."""
    n_images = len(split_samples)
    n_squares = n_images * 64

    x_path = output_dir / f"x_{split_name}.npy"
    y_path = output_dir / f"y_{split_name}.npy"
    meta_path = output_dir / f"meta_{split_name}.json"

    x_mm = open_memmap(
        x_path,
        mode="w+",
        dtype=np.uint8,
        shape=(n_squares, tile_size, tile_size, 3),
    )
    y_mm = open_memmap(
        y_path,
        mode="w+",
        dtype=np.uint8,
        shape=(n_squares,),
    )

    images: list[dict[str, Any]] = []
    records: list[dict[str, int]] = []
    class_counts = [0, 0, 0]
    game_ids: set[int] = set()

    for img_idx, sample in enumerate(split_samples):
        if sample.corners is None:
            raise ValueError(f"Sample image_id={sample.image_id} has no 4-corner annotation")
        bgr = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Unable to read image: {sample.image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        warped = warp_board(
            rgb,
            sample.corners,
            corner_order=corner_order,
            white_side=white_side,
            size=board_size,
        )
        # warp_board đã chuẩn hóa quân trắng về cạnh dưới nên giữ white_side="bottom"
        crops = slice_squares_rgb(
            warped,
            margin=margin,
            extra_top=extra_top,
            tile_size=tile_size,
            white_side="bottom",
            corner_order=DEFAULT_CORNER_ORDER,
        )
        labels = fen_to_labels(sample.fen)

        start = img_idx * 64
        end = start + 64
        x_mm[start:end] = crops
        y_mm[start:end] = labels

        bincount = np.bincount(labels, minlength=3)
        for cls_idx in range(3):
            class_counts[cls_idx] += int(bincount[cls_idx])

        game_ids.add(sample.game_id)
        images.append(
            {
                "image_id": int(sample.image_id),
                "game_id": int(sample.game_id),
                "move_index": None if sample.move_index is None else int(sample.move_index),
                "fen": str(sample.fen),
                "start_index": int(start),
            }
        )
        for sq in range(64):
            records.append(
                {
                    "image_id": int(sample.image_id),
                    "game_id": int(sample.game_id),
                    "square": sq,
                }
            )

    x_mm.flush()
    y_mm.flush()
    del x_mm, y_mm

    meta: dict[str, Any] = {
        "split": split_name,
        "num_images": n_images,
        "num_squares": n_squares,
        "game_ids": sorted(game_ids),
        "class_counts": {str(i): class_counts[i] for i in range(3)},
        "layout": "NHWC",
        "tile_size": int(tile_size),
        "margin": float(margin),
        "extra_top": float(extra_top),
        "white_side": white_side,
        "corner_order": list(corner_order),
        "images": images,
        "records": records,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def validate_dataset(output_dir: str | os.PathLike[str]) -> dict[str, dict[str, Any]]:
    """Kiểm tra tính nhất quán về số mẫu, nhãn 3 lớp và tách biệt mã ván trên cả 3 tập."""
    out_path = Path(output_dir)
    metas: dict[str, dict[str, Any]] = {}
    seen_games: dict[int, str] = {}

    for split_name in SPLITS:
        meta_path = out_path / f"meta_{split_name}.json"
        x_path = out_path / f"x_{split_name}.npy"
        y_path = out_path / f"y_{split_name}.npy"
        for required in (meta_path, x_path, y_path):
            if not required.is_file():
                raise FileNotFoundError(f"Missing dataset file: {required}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        tile_size = int(meta["tile_size"])
        num_images = int(meta["num_images"])
        num_squares = int(meta["num_squares"])

        if num_squares != num_images * 64:
            raise ValueError(
                f"{split_name}: num_squares ({num_squares}) != num_images * 64 ({num_images * 64})"
            )
        if len(meta["records"]) != num_squares:
            raise ValueError(
                f"{split_name}: records length ({len(meta['records'])}) != num_squares ({num_squares})"
            )
        if "images" in meta and len(meta["images"]) != num_images:
            raise ValueError(
                f"{split_name}: images length ({len(meta['images'])}) != num_images ({num_images})"
            )

        x_mm = np.load(x_path, mmap_mode="r")
        y_mm = np.load(y_path, mmap_mode="r")

        expected_x_shape = (num_squares, tile_size, tile_size, 3)
        if x_mm.shape != expected_x_shape or x_mm.dtype != np.uint8:
            raise ValueError(
                f"{split_name}: invalid x shape/dtype {x_mm.shape}/{x_mm.dtype}, expected {expected_x_shape}/uint8"
            )
        if y_mm.shape != (num_squares,) or y_mm.dtype != np.uint8:
            raise ValueError(
                f"{split_name}: invalid y shape/dtype {y_mm.shape}/{y_mm.dtype}, expected ({num_squares},)/uint8"
            )

        if num_squares > 0 and int(y_mm.max()) > 2:
            raise ValueError(f"{split_name}: y contains class label > 2")

        actual_counts = np.bincount(y_mm, minlength=3) if num_squares > 0 else np.zeros(3, dtype=np.int64)
        for cls_idx in range(3):
            expected_c = int(meta["class_counts"][str(cls_idx)])
            if int(actual_counts[cls_idx]) != expected_c:
                raise ValueError(
                    f"{split_name}: class {cls_idx} count mismatch ({actual_counts[cls_idx]} != {expected_c})"
                )

        for gid in meta["game_ids"]:
            if gid in seen_games:
                raise ValueError(
                    f"Game leakage detected: game_id={gid} in both {seen_games[gid]} and {split_name}"
                )
            seen_games[gid] = split_name

        metas[split_name] = meta

    return metas


def build_square_dataset(
    samples: Sequence[ChessReDSample],
    output_dir: str | os.PathLike[str] | None = None,
    *,
    corner_order: Sequence[str] = DEFAULT_CORNER_ORDER,
    white_side: str = "bottom",
    margin: float = 0.2,
    extra_top: float = 0.0,
    tile_size: int = 64,
    board_size: int = 512,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    use_official_splits: bool = True,
) -> dict[str, dict[str, Any]]:
    """Tạo đầy đủ các file memmap và metadata cho train/val/test rồi kiểm tra hợp lệ."""
    order = validate_corner_order(corner_order)
    side = validate_white_side(white_side)
    out_path = Path(output_dir) if output_dir is not None else default_output_dir()
    out_path.mkdir(parents=True, exist_ok=True)

    buckets = partition_by_game(
        samples,
        seed=seed,
        ratios=ratios,
        use_official_splits=use_official_splits,
    )
    for split_name in SPLITS:
        _write_split(
            split_name,
            buckets[split_name],
            out_path,
            corner_order=order,
            white_side=side,
            margin=margin,
            extra_top=extra_top,
            tile_size=tile_size,
            board_size=board_size,
        )
    return validate_dataset(out_path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build uint8 NHWC memmap 64-square datasets from ChessReD2K or own sources."
    )
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config file")
    parser.add_argument("--source", choices=("chessred", "own"), default=None)
    parser.add_argument("--root", type=str, default=None, help="Dataset root (default: CHESSRED_DIR)")
    parser.add_argument("--annotations-file", type=str, default=None)
    parser.add_argument(
        "--output-dir",
        "--out_dir",
        dest="output_dir",
        type=str,
        default=None,
        help="Output directory (default: CHESS_SQUARES_DIR or data/squares)",
    )
    parser.add_argument(
        "--corner-order",
        nargs=4,
        default=None,
        help="4 corner names in input order",
    )
    parser.add_argument(
        "--white-side",
        choices=("bottom", "top", "left", "right"),
        default=None,
    )
    parser.add_argument("--margin", type=float, default=None)
    parser.add_argument("--extra-top", "--extra_top", dest="extra_top", type=float, default=None)
    parser.add_argument("--tile-size", type=int, default=None)
    parser.add_argument("--board-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--ratios", nargs=3, type=float, default=None)
    parser.add_argument("--ignore-official-splits", action="store_true")
    return parser.parse_args(argv)


def _load_config(config_path: str | None) -> dict[str, Any]:
    """Đọc file YAML cấu hình nếu có."""
    if not config_path:
        return {}
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"Config file must contain a YAML mapping: {config_path}")
    return dict(raw)


def main(argv: Sequence[str] | None = None) -> dict[str, dict[str, Any]]:
    args = parse_args(argv)
    cfg = _load_config(args.config)
    data_cfg = cfg.get("data", cfg) if isinstance(cfg.get("data", cfg), Mapping) else {}

    source = args.source if args.source is not None else str(data_cfg.get("source", "chessred"))
    if source not in ("chessred", "own"):
        raise ValueError(f"Unsupported source: {source!r}")

    annotations_file = (
        args.annotations_file
        if args.annotations_file is not None
        else str(data_cfg.get("annotations_file", "annotations.json"))
    )
    corner_order = (
        args.corner_order
        if args.corner_order is not None
        else list(data_cfg.get("corner_order", DEFAULT_CORNER_ORDER))
    )
    white_side = (
        args.white_side
        if args.white_side is not None
        else str(data_cfg.get("white_side", "bottom"))
    )
    margin = float(args.margin if args.margin is not None else data_cfg.get("margin", 0.2))
    extra_top = float(
        args.extra_top if args.extra_top is not None else data_cfg.get("extra_top", 0.0)
    )
    tile_size = int(args.tile_size if args.tile_size is not None else data_cfg.get("tile_size", 64))
    board_size = int(
        args.board_size if args.board_size is not None else data_cfg.get("board_size", 512)
    )
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    raw_ratios = (
        args.ratios
        if args.ratios is not None
        else data_cfg.get("split_ratios", data_cfg.get("ratios", [0.7, 0.15, 0.15]))
    )
    ratios = (float(raw_ratios[0]), float(raw_ratios[1]), float(raw_ratios[2]))

    output_dir: str | None = args.output_dir
    if output_dir is None:
        cfg_out = data_cfg.get("squares_dir") or data_cfg.get("out_dir")
        if cfg_out is not None:
            output_dir = os.path.expandvars(str(cfg_out))

    root: str | None = args.root
    if root is None:
        if data_cfg.get("root") is not None:
            root = os.path.expandvars(str(data_cfg["root"]))
        elif source == "chessred" and data_cfg.get("root_env"):
            root = os.environ.get(str(data_cfg["root_env"]))

    if source == "chessred":
        samples = load_chessred(
            root=root,
            annotations_file=annotations_file,
            corner_order=corner_order,
            only_with_corners=True,
        )
    else:
        if root is None:
            raise ValueError("--root is required when --source=own")
        samples = load_own_samples(
            root=root,
            annotations_file=annotations_file,
            corner_order=corner_order,
        )

    metas = build_square_dataset(
        samples,
        output_dir=output_dir,
        corner_order=corner_order,
        white_side=white_side,
        margin=margin,
        extra_top=extra_top,
        tile_size=tile_size,
        board_size=board_size,
        seed=seed,
        ratios=ratios,
        use_official_splits=not args.ignore_official_splits,
    )
    for split_name in SPLITS:
        m = metas[split_name]
        print(
            f"{split_name}: images={m['num_images']} squares={m['num_squares']} "
            f"games={m['game_ids']} classes={m['class_counts']}"
        )
    return metas


if __name__ == "__main__":
    main()
