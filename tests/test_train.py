from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml
from numpy.lib.format import open_memmap

from chessvision.train import SquareMemmapDataset, resolve_square_layout, train
from tools.adapters import ChessReDSample
from tools.make_squares import build_square_dataset


def _make_synthetic_image(path: Path, value: int = 150) -> None:
    img = np.full((128, 128, 3), value, dtype=np.uint8)
    img[:, :64, 0] = 200
    cv2.imwrite(str(path), img)


def test_train_aligns_with_make_squares_nhwc_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_path = tmp_path / "board.png"
    _make_synthetic_image(img_path)
    corners = np.array([[0, 0], [127, 0], [127, 127], [0, 127]], dtype=np.float32)

    samples = [
        ChessReDSample(
            image_id=1,
            image_path=img_path,
            fen="8/8/8/8/8/8/8/R6k",
            game_id=1,
            corners=corners,
            split="train",
        ),
        ChessReDSample(
            image_id=2,
            image_path=img_path,
            fen="8/8/8/8/8/8/8/R6k",
            game_id=2,
            corners=corners,
            split="val",
        ),
    ]
    squares_dir = tmp_path / "squares"
    build_square_dataset(samples, output_dir=squares_dir, board_size=128, tile_size=64)

    ds = SquareMemmapDataset(squares_dir, "train", augment=False)
    assert ds.layout == "NHWC"
    x0, y0 = ds[0]
    assert x0.shape == (3, 64, 64)
    assert x0.dtype == torch.float32
    assert float(x0.min()) >= 0.0 and float(x0.max()) <= 1.0
    assert int(y0) == 1  # a1 = White Rook

    monkeypatch.delenv("CHESS_SQUARES_DIR", raising=False)
    out_dir = tmp_path / "run"
    cfg_path = tmp_path / "cfg.yaml"
    cfg = {
        "name": "nhwc_smoke",
        "seed": 11,
        "device": "cpu",
        "data": {"squares_dir": str(squares_dir)},
        "model": {"backbone": "small_cnn", "activation": "relu", "freeze": "none", "freeze_n": 0},
        "train": {
            "epochs": 1,
            "batch_size": 32,
            "lr": 1e-3,
            "loss": "ce",
            "augment": False,
            "num_workers": 0,
            "out_dir": str(out_dir),
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    metrics = train(cfg_path)
    assert metrics["layout"] == "NHWC"
    assert len(metrics["per_square_error"]) == 64
    assert (out_dir / "model.pt").is_file()
    assert (out_dir / "metrics.json").is_file()


def test_nchw_and_nhwc_memmaps_produce_identical_tensors(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    raw_nhwc = rng.integers(0, 256, size=(4, 64, 64, 3), dtype=np.uint8)
    raw_nchw = np.transpose(raw_nhwc, (0, 3, 1, 2))
    labels = np.array([0, 1, 2, 1], dtype=np.uint8)

    nhwc_dir = tmp_path / "nhwc"
    nchw_dir = tmp_path / "nchw"
    nhwc_dir.mkdir()
    nchw_dir.mkdir()

    for directory, data, layout in (
        (nhwc_dir, raw_nhwc, "NHWC"),
        (nchw_dir, raw_nchw, "NCHW"),
    ):
        x_mm = open_memmap(directory / "x_train.npy", mode="w+", dtype=np.uint8, shape=data.shape)
        x_mm[:] = data
        x_mm.flush()
        y_mm = open_memmap(directory / "y_train.npy", mode="w+", dtype=np.uint8, shape=labels.shape)
        y_mm[:] = labels
        y_mm.flush()
        meta = {
            "split": "train",
            "layout": layout,
            "records": [{"square": i} for i in range(len(labels))],
        }
        (directory / "meta_train.json").write_text(json.dumps(meta), encoding="utf-8")

    ds_nhwc = SquareMemmapDataset(nhwc_dir, "train", augment=False)
    ds_nchw = SquareMemmapDataset(nchw_dir, "train", augment=False)
    assert ds_nhwc.layout == "NHWC"
    assert ds_nchw.layout == "NCHW"

    for i in range(len(labels)):
        t_nhwc, y_nhwc = ds_nhwc[i]
        t_nchw, y_nchw = ds_nchw[i]
        assert t_nhwc.shape == (3, 64, 64)
        assert t_nchw.shape == (3, 64, 64)
        assert t_nhwc.dtype == torch.float32
        assert t_nchw.dtype == torch.float32
        assert torch.allclose(t_nhwc, t_nchw)
        assert int(y_nhwc) == int(y_nchw)


def test_resolve_square_layout_inference_and_mismatch() -> None:
    assert resolve_square_layout((8, 64, 64, 3), None) == "NHWC"
    assert resolve_square_layout((8, 3, 64, 64), [{"square": 0}]) == "NCHW"
    assert resolve_square_layout((8, 64, 64, 3), {"layout": "HWC"}) == "NHWC"
    assert resolve_square_layout((8, 3, 64, 64), {"layout": "CHW"}) == "NCHW"

    with pytest.raises(ValueError, match="NCHW"):
        resolve_square_layout((8, 64, 64, 3), {"layout": "NCHW"})
    with pytest.raises(ValueError, match="NHWC"):
        resolve_square_layout((8, 3, 64, 64), {"layout": "NHWC"})
    with pytest.raises(ValueError, match="Unsupported"):
        resolve_square_layout((8, 64, 64, 3), {"layout": "BGR"})
