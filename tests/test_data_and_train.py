from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from tools.data_and_train import (
    SquareMemmapDataset,
    _build_loss,
    fen_to_labels,
    load_chessred,
    load_own,
    make_squares,
    split_by_game,
    train,
)


def test_load_chessred_sample_data() -> None:
    samples = load_chessred("sample_data", annotations_file="annotations_sample.json")
    assert len(samples) == 3
    s0 = samples[0]
    assert s0.corners.shape == (4, 2)
    assert s0.game_id == 0
    labels = fen_to_labels(s0.fen)
    assert labels.shape == (64,)
    assert labels.dtype == np.uint8
    assert int((labels == 1).sum()) == 16
    assert int((labels == 2).sum()) == 16
    assert int((labels == 0).sum()) == 32


def test_load_own_and_make_squares(tmp_path: Path) -> None:
    img = np.full((128, 128, 3), 180, dtype=np.uint8)
    img_path = tmp_path / "board.npy"
    np.save(img_path, img)

    ann = [
        {
            "id": 1,
            "path": "board.npy",
            "fen": "8/8/8/8/8/8/8/R6k",
            "corners": [[0, 0], [127, 0], [127, 127], [0, 127]],
            "game_id": "g1",
        },
        {
            "id": 2,
            "path": "board.npy",
            "fen": "8/8/8/8/8/8/8/R6k",
            "corners": [[0, 0], [127, 0], [127, 127], [0, 127]],
            "game_id": "g2",
        },
    ]
    (tmp_path / "annotations.json").write_text(json.dumps(ann), encoding="utf-8")

    samples = load_own(tmp_path)
    assert len(samples) == 2

    splits = split_by_game(samples, ratios=(0.5, 0.5, 0.0), seed=0)
    train_games = {s.game_id for s in splits["train"]}
    val_games = {s.game_id for s in splits["val"]}
    assert train_games.isdisjoint(val_games)

    out_dir = tmp_path / "squares"
    counts = make_squares(samples, out_dir=out_dir, board_size=128, tile_size=64, seed=0)
    assert sum(counts.values()) == 128
    x = np.load(out_dir / "x_train.npy", mmap_mode="r")
    y = np.load(out_dir / "y_train.npy", mmap_mode="r")
    assert x.dtype == np.uint8 and x.shape[1:] == (64, 64, 3)
    assert y.dtype == np.uint8 and y.shape == (x.shape[0],)
    # a1=0 (White Rook -> 1), h1=7 (Black King -> 2)
    assert int(y[0]) == 1 and int(y[7]) == 2

    ds = SquareMemmapDataset(out_dir, "train", augment=True)
    xi, yi = ds[0]
    assert xi.shape == (3, 64, 64) and xi.dtype == torch.float32
    assert int(yi) == 1


def test_default_yaml_and_losses() -> None:
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    assert cfg["data"]["source"] == "chessred"
    assert cfg["data"]["white_side"] == "bottom"
    assert cfg["model"]["backbone"] == "small_cnn"
    assert cfg["model"]["freeze"] == "none"
    assert cfg["model"]["freeze_n"] == 0
    assert cfg["train"]["epochs"] == 20
    assert cfg["train"]["focal_gamma"] == 2.0
    device = torch.device("cpu")
    logits = torch.randn(4, 3)
    target = torch.tensor([0, 1, 2, 0])
    for loss_name in ("ce", "label_smoothing", "weighted_ce", "focal"):
        crit = _build_loss({"loss": loss_name, "class_weights": [1.0, 1.0, 1.0]}, device)
        val = crit(logits, target)
        assert val.ndim == 0 and torch.isfinite(val)


def test_train_pipeline_smoke(tmp_path: Path, monkeypatch) -> None:
    img = np.full((128, 128, 3), 120, dtype=np.uint8)
    np.save(tmp_path / "board.npy", img)
    ann = [
        {
            "id": 1,
            "path": "board.npy",
            "fen": "8/8/8/8/8/8/8/R6k",
            "corners": [[0, 0], [127, 0], [127, 127], [0, 127]],
            "game_id": "g1",
        },
        {
            "id": 2,
            "path": "board.npy",
            "fen": "8/8/8/8/8/8/8/R6k",
            "corners": [[0, 0], [127, 0], [127, 127], [0, 127]],
            "game_id": "g2",
        },
    ]
    (tmp_path / "annotations.json").write_text(json.dumps(ann), encoding="utf-8")
    squares_dir = tmp_path / "squares"
    make_squares(load_own(tmp_path), out_dir=squares_dir, board_size=128, tile_size=64, seed=0)

    monkeypatch.delenv("CHESS_SQUARES_DIR", raising=False)
    out_dir = tmp_path / "run"
    cfg_path = tmp_path / "cfg.yaml"
    cfg = {
        "name": "smoke",
        "seed": 7,
        "device": "cpu",
        "data": {"squares_dir": str(squares_dir)},
        "model": {"backbone": "small_cnn", "activation": "relu", "freeze": "all_but_head", "freeze_n": 0},
        "train": {
            "epochs": 1,
            "batch_size": 64,
            "lr": 1e-3,
            "loss": "ce",
            "augment": False,
            "num_workers": 0,
            "out_dir": str(out_dir),
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    metrics = train(cfg_path)
    assert (out_dir / "model.pt").is_file()
    assert (out_dir / "metrics.json").is_file()
    for key in (
        "config_name",
        "seed",
        "num_params",
        "ms_per_square",
        "class_accuracy",
        "confusion_matrix",
        "per_square_error",
    ):
        assert key in metrics
    assert metrics["config_name"] == "smoke"
    assert metrics["seed"] == 7
    assert len(metrics["class_accuracy"]) == 3
    assert len(metrics["confusion_matrix"]) == 3
