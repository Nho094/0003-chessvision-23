"""Kiểm thử tools/make_squares.py với sample_data và ảnh tổng hợp."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from chessvision.train import (
    SquareMemmapDataset,
    resolve_square_layout,
    square_to_nchw_float,
)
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


def test_train_memmap_dataset_consistent_tensor_loading(tmp_path: Path) -> None:
    # Vẽ bàn cờ tổng hợp có 3 kênh màu khác nhau để kiểm tra chuẩn HWC -> CHW
    img_path = tmp_path / "chessboard.png"
    corners = _make_synthetic_board(img_path, color=(30, 90, 210))
    endgame_fen = "4k3/8/8/8/8/8/4P3/4K3"  # 61 trống, 2 trắng, 1 đen

    samples = [
        ChessReDSample(1, img_path, START_FEN, game_id=101, corners=corners, split="train"),
        ChessReDSample(2, img_path, endgame_fen, game_id=101, corners=corners, split="train"),
        ChessReDSample(3, img_path, endgame_fen, game_id=202, corners=corners, split="val"),
        ChessReDSample(4, img_path, START_FEN, game_id=303, corners=corners, split="test"),
    ]
    out_dir = tmp_path / "squares_train_check"
    metas = build_square_dataset(samples, output_dir=out_dir, use_official_splits=True)

    assert metas["train"]["class_counts"] == {"0": 93, "1": 18, "2": 17}
    assert metas["val"]["class_counts"] == {"0": 61, "1": 2, "2": 1}
    assert metas["test"]["class_counts"] == {"0": 32, "1": 16, "2": 16}

    for split in SPLITS:
        meta = json.loads((out_dir / f"meta_{split}.json").read_text(encoding="utf-8"))
        assert meta["layout"] == "NHWC"
        assert len(meta["records"]) == meta["num_squares"]
        assert [r["square"] for r in meta["records"][:64]] == list(range(64))

        x_mm = np.load(out_dir / f"x_{split}.npy", mmap_mode="r")
        y_mm = np.load(out_dir / f"y_{split}.npy", mmap_mode="r")
        assert x_mm.dtype == np.uint8 and y_mm.dtype == np.uint8
        assert resolve_square_layout(tuple(x_mm.shape), meta) == "NHWC"

        ds = SquareMemmapDataset(out_dir, split, augment=False)
        assert ds.layout == "NHWC"
        assert len(ds) == meta["num_squares"]

        img_t, label_t = ds[0]
        assert img_t.shape == (3, 64, 64)
        assert img_t.dtype == torch.float32
        assert 0.0 <= float(img_t.min()) <= float(img_t.max()) <= 1.0
        assert label_t.dtype == torch.long
        assert int(label_t.item()) == int(y_mm[0])

        expected = torch.from_numpy(np.array(x_mm[0], copy=True)).permute(2, 0, 1).float() / 255.0
        assert torch.allclose(img_t, expected)

        # Kiểm tra nhất quán giữa NHWC và NCHW trong train.py
        chw_arr = np.transpose(np.array(x_mm[0], copy=True), (2, 0, 1))
        assert resolve_square_layout((1, 3, 64, 64), {"layout": "NCHW"}) == "NCHW"
        assert torch.allclose(square_to_nchw_float(chw_arr, "NCHW"), img_t)


def test_own_move_index_and_meta_images(tmp_path: Path) -> None:
    src_dir = tmp_path / "own_moves"
    out_dir = tmp_path / "out_moves"
    src_dir.mkdir()

    endgame_fen = "4k3/8/8/8/8/8/4P3/4K3"
    img_paths = [src_dir / f"m{i}.png" for i in range(3)]
    for p in img_paths:
        _make_synthetic_board(p)

    records = [
        {
            "image_id": 10,
            "path": "m0.png",
            "fen": START_FEN,
            "game_id": 7,
            "corners": [[0, 0], [127, 0], [127, 127], [0, 127]],
            "split": "train",
            "move_index": 0,
        },
        {
            "image_id": 11,
            "path": "m1.png",
            "fen": endgame_fen,
            "game_id": 7,
            "corners": [[0, 0], [127, 0], [127, 127], [0, 127]],
            "split": "train",
            "move_index": 5,
        },
        {
            "image_id": 12,
            "path": "m2.png",
            "fen": START_FEN,
            "game_id": 8,
            "corners": [[0, 0], [127, 0], [127, 127], [0, 127]],
            "split": "val",
        },
    ]
    (src_dir / "annotations.json").write_text(json.dumps({"samples": records}), encoding="utf-8")

    loaded = load_own_samples(src_dir)
    assert [s.move_index for s in loaded] == [0, 5, None]

    metas = build_square_dataset(loaded, output_dir=out_dir, use_official_splits=True)
    assert metas["train"]["images"] == [
        {
            "image_id": 10,
            "game_id": 7,
            "move_index": 0,
            "fen": START_FEN,
            "start_index": 0,
        },
        {
            "image_id": 11,
            "game_id": 7,
            "move_index": 5,
            "fen": endgame_fen,
            "start_index": 64,
        },
    ]
    assert metas["val"]["images"] == [
        {
            "image_id": 12,
            "game_id": 8,
            "move_index": None,
            "fen": START_FEN,
            "start_index": 0,
        }
    ]
    assert metas["test"]["images"] == []

    # Kiểm tra báo lỗi khi move_index sai kiểu
    bad_dir = tmp_path / "own_bad"
    bad_dir.mkdir()
    bad_rec = dict(records[0], move_index="not-an-int")
    (bad_dir / "annotations.json").write_text(json.dumps([bad_rec]), encoding="utf-8")
    with pytest.raises(ValueError, match="move_index"):
        load_own_samples(bad_dir)


def test_cli_overrides_config_values(tmp_path: Path) -> None:
    src_dir = tmp_path / "own_cfg_src"
    cfg_out_dir = tmp_path / "cfg_out"
    cli_out_dir = tmp_path / "cli_out"
    src_dir.mkdir()

    _make_synthetic_board(src_dir / "img_1.png")
    records = [
        {
            "image_id": 1,
            "path": "img_1.png",
            "fen": START_FEN,
            "game_id": 1,
            "corners": [[0, 0], [127, 0], [127, 127], [0, 127]],
            "split": "train",
            "move_index": 2,
        }
    ]
    (src_dir / "annotations.json").write_text(json.dumps(records), encoding="utf-8")

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "seed: 7",
                "data:",
                "  source: chessred",
                f"  squares_dir: {cfg_out_dir}",
                "  margin: 0.1",
                "  extra_top: 0.05",
                "  tile_size: 64",
            ]
        ),
        encoding="utf-8",
    )

    metas = main(
        [
            "--config",
            str(cfg_path),
            "--source",
            "own",
            "--root",
            str(src_dir),
            "--out_dir",
            str(cli_out_dir),
            "--margin",
            "0.25",
            "--extra_top",
            "0.35",
        ]
    )

    assert not cfg_out_dir.exists()
    assert (cli_out_dir / "meta_train.json").is_file()
    train_meta = json.loads((cli_out_dir / "meta_train.json").read_text(encoding="utf-8"))
    assert train_meta["margin"] == pytest.approx(0.25)
    assert train_meta["extra_top"] == pytest.approx(0.35)
    assert train_meta["images"][0]["move_index"] == 2
    assert train_meta["images"][0]["start_index"] == 0
    assert metas["train"]["extra_top"] == pytest.approx(0.35)
