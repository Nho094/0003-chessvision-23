"""Kiểm thử tools/make_squares.py với sample_data và ảnh tổng hợp."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tools.adapters import ChessReDSample, load_chessred
from tools.make_squares import (
    SPLITS,
    build_square_dataset,
    load_own_samples,
    main,
    partition_by_game,
    validate_dataset,
)

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"


def _make_synthetic_board(path: Path, color: tuple[int, int, int] = (40, 120, 200)) -> np.ndarray:
    img = np.full((128, 128, 3), color, dtype=np.uint8)
    cv2.imwrite(str(path), img)
    return np.array([[0, 0], [127, 0], [127, 127], [0, 127]], dtype=np.float32)


def test_build_from_sample_data(tmp_path: Path) -> None:
    raw_samples = load_chessred(
        root=SAMPLE_DIR,
        annotations_file="annotations_sample.json",
        only_with_corners=True,
    )
    assert len(raw_samples) > 0

    # annotations_sample.json giữ đường dẫn ChessReD gốc; dùng ảnh mẫu tổng hợp để test nhanh trên CPU
    img_path = tmp_path / "sample_board.png"
    _make_synthetic_board(img_path)
    samples = [replace(s, image_path=img_path) for s in raw_samples]

    out_dir = tmp_path / "squares_out"
    metas = build_square_dataset(samples, output_dir=out_dir, seed=42)

    total_images = 0
    seen_games: set[int] = set()
    for split in SPLITS:
        meta = metas[split]
        x = np.load(out_dir / f"x_{split}.npy", mmap_mode="r")
        y = np.load(out_dir / f"y_{split}.npy", mmap_mode="r")

        assert x.dtype == np.uint8
        assert y.dtype == np.uint8
        assert x.shape == (meta["num_squares"], 64, 64, 3)
        assert y.shape == (meta["num_squares"],)
        assert meta["num_squares"] == meta["num_images"] * 64
        assert sum(meta["class_counts"].values()) == meta["num_squares"]
        assert seen_games.isdisjoint(meta["game_ids"])
        seen_games.update(meta["game_ids"])
        total_images += meta["num_images"]

    assert total_images == len(samples)
    validated = validate_dataset(out_dir)
    assert set(validated.keys()) == set(SPLITS)


def test_partition_by_game_seeded_and_no_leakage(tmp_path: Path) -> None:
    img_path = tmp_path / "board.png"
    corners = _make_synthetic_board(img_path)

    samples = [
        ChessReDSample(
            image_id=game_id * 10 + k,
            image_path=img_path,
            fen=START_FEN,
            game_id=game_id,
            corners=corners,
            split=None,
        )
        for game_id in range(1, 7)
        for k in range(2)
    ]

    p1 = partition_by_game(samples, seed=123, use_official_splits=False)
    p2 = partition_by_game(samples, seed=123, use_official_splits=False)
    assert {s: [x.image_id for x in p1[s]] for s in SPLITS} == {
        s: [x.image_id for x in p2[s]] for s in SPLITS
    }

    split_games = [{x.game_id for x in p1[s]} for s in SPLITS]
    assert all(len(g) >= 1 for g in split_games)
    assert len(set().union(*split_games)) == 6
    assert sum(len(g) for g in split_games) == 6


def test_partition_official_split_leakage_raises(tmp_path: Path) -> None:
    img_path = tmp_path / "board.png"
    corners = _make_synthetic_board(img_path)
    bad_samples = [
        ChessReDSample(1, img_path, START_FEN, game_id=10, corners=corners, split="train"),
        ChessReDSample(2, img_path, START_FEN, game_id=10, corners=corners, split="val"),
    ]
    with pytest.raises(ValueError, match="multiple official splits"):
        partition_by_game(bad_samples, use_official_splits=True)


def test_own_source_and_cli(tmp_path: Path) -> None:
    src_dir = tmp_path / "own_src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    records = []
    for idx, (gid, split) in enumerate([(1, "train"), (2, "val"), (3, "test")], start=1):
        img_name = f"img_{idx}.png"
        _make_synthetic_board(src_dir / img_name)
        records.append(
            {
                "image_id": idx,
                "path": img_name,
                "fen": START_FEN,
                "game_id": gid,
                "corners": [[0, 0], [127, 0], [127, 127], [0, 127]],
                "split": split,
            }
        )
    (src_dir / "annotations.json").write_text(json.dumps({"samples": records}), encoding="utf-8")

    loaded = load_own_samples(src_dir)
    assert len(loaded) == 3

    metas = main(
        [
            "--source",
            "own",
            "--root",
            str(src_dir),
            "--output-dir",
            str(out_dir),
            "--tile-size",
            "64",
        ]
    )
    for split in SPLITS:
        assert metas[split]["num_images"] == 1
        assert metas[split]["class_counts"] == {"0": 32, "1": 16, "2": 16}
