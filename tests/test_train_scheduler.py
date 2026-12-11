"""Kiểm thử nhanh CPU cho LR scheduler (none/cosine), warmup tuyến tính và weight_decay mặc định."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from chessvision.train import _build_optimizer, _build_scheduler, train


def _make_tiny_dataset(base_dir: Path, n_train: int = 12, n_val: int = 6) -> None:
    """Tạo tập ô cờ tổng hợp rất nhỏ (NHWC uint8) để train chạy dưới 1 giây trên CPU."""
    rng = np.random.default_rng(0)
    for split, n in (("train", n_train), ("val", n_val)):
        x = rng.integers(0, 256, size=(n, 64, 64, 3), dtype=np.uint8)
        y = np.arange(n, dtype=np.int64) % 3
        np.save(base_dir / f"x_{split}.npy", x)
        np.save(base_dir / f"y_{split}.npy", y)
        meta = {
            "layout": "NHWC",
            "records": [{"square": i % 64} for i in range(n)],
        }
        (base_dir / f"meta_{split}.json").write_text(json.dumps(meta), encoding="utf-8")


def _write_cfg(
    tmp_path: Path,
    data_dir: Path,
    out_dir: Path,
    train_overrides: dict,
    name: str = "sched_test",
) -> Path:
    cfg = {
        "name": name,
        "seed": 7,
        "device": "cpu",
        "data": {"squares_dir": str(data_dir), "val_split": "val"},
        "model": {"backbone": "small_cnn", "activation": "relu", "freeze": "none"},
        "train": {
            "epochs": 5,
            "batch_size": 6,
            "lr": 1e-2,
            "augment": False,
            "amp": False,
            "early_stopping": {"patience": 0},
            "out_dir": str(out_dir),
            **train_overrides,
        },
    }
    cfg_path = tmp_path / f"{name}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


def test_default_scheduler_and_weight_decay(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _make_tiny_dataset(data_dir)

    out_default = tmp_path / "out_default"
    cfg_default = _write_cfg(tmp_path, data_dir, out_default, {"epochs": 3}, name="default_wd")
    metrics = train(cfg_default)

    assert metrics["config"]["train"]["scheduler"] == "none"
    assert metrics["config"]["train"]["warmup_epochs"] == 0
    assert metrics["config"]["train"]["weight_decay"] == pytest.approx(1e-4)
    assert metrics["lr_history"] == pytest.approx([1e-2, 1e-2, 1e-2])

    saved = json.loads((out_default / "metrics.json").read_text(encoding="utf-8"))
    assert saved["lr_history"] == pytest.approx([1e-2, 1e-2, 1e-2])

    # Khi YAML chỉ định weight_decay: 0.0 thì phải giữ nguyên 0.0
    out_zero = tmp_path / "out_zero"
    cfg_zero = _write_cfg(
        tmp_path, data_dir, out_zero, {"epochs": 1, "weight_decay": 0.0}, name="zero_wd"
    )
    metrics_zero = train(cfg_zero)
    assert metrics_zero["config"]["train"]["weight_decay"] == pytest.approx(0.0)


def test_cosine_scheduler_without_warmup(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _make_tiny_dataset(data_dir)

    out_dir = tmp_path / "out_cosine"
    cfg_path = _write_cfg(
        tmp_path,
        data_dir,
        out_dir,
        {"epochs": 5, "lr": 1e-2, "scheduler": "cosine", "warmup_epochs": 0},
        name="cosine_only",
    )
    metrics = train(cfg_path)
    out = capsys.readouterr().out

    expected = [
        1e-2 * (0.01 + 0.5 * 0.99 * (1.0 + math.cos(math.pi * i / 4.0)))
        for i in range(5)
    ]
    assert metrics["lr_history"] == pytest.approx(expected, rel=1e-6)
    assert metrics["lr_history"][0] == pytest.approx(1e-2, rel=1e-6)
    assert metrics["lr_history"][-1] == pytest.approx(1e-4, rel=1e-6)

    # Kiểm tra log từng epoch có ghi lr
    for lr_val in expected:
        assert f"lr={lr_val:.2e}" in out


def test_linear_warmup_then_cosine(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _make_tiny_dataset(data_dir)

    out_dir = tmp_path / "out_warmup_cosine"
    cfg_path = _write_cfg(
        tmp_path,
        data_dir,
        out_dir,
        {"epochs": 5, "lr": 1e-2, "scheduler": "cosine", "warmup_epochs": 2},
        name="warmup_cosine",
    )
    metrics = train(cfg_path)

    expected = [
        1e-2 * (1 / 2),
        1e-2 * (2 / 2),
        1e-2 * (0.01 + 0.5 * 0.99 * (1.0 + math.cos(math.pi * 1 / 3))),
        1e-2 * (0.01 + 0.5 * 0.99 * (1.0 + math.cos(math.pi * 2 / 3))),
        1e-2 * 0.01,
    ]
    assert metrics["lr_history"] == pytest.approx(expected, rel=1e-6)
    assert metrics["lr_history"][0] < metrics["lr_history"][1]
    assert metrics["lr_history"][1] == pytest.approx(1e-2, rel=1e-6)
    assert metrics["lr_history"][-1] == pytest.approx(1e-4, rel=1e-6)


def test_invalid_scheduler_and_warmup() -> None:
    import torch

    param = torch.nn.Parameter(torch.zeros(2))
    opt = _build_optimizer([param], {"lr": 1e-3})
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(1e-4)

    with pytest.raises(ValueError, match="Unknown scheduler"):
        _build_scheduler(opt, {"scheduler": "step"}, epochs=5)

    with pytest.raises(ValueError, match="warmup_epochs"):
        _build_scheduler(opt, {"scheduler": "cosine", "warmup_epochs": -1}, epochs=5)
