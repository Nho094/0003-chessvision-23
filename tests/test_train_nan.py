"""Unit tests CPU-only cho focal loss float32, xử lý NaN và grad_clip trong train.py."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from torch import nn

import chessvision.train as train_mod


class _TinyModel(nn.Module):
    """Mô hình nhỏ chạy cực nhanh trên CPU cho test."""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.head = nn.Linear(3, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x.mean(dim=(2, 3)))


def _make_dataset(base: Path, n_train: int, n_val: int = 4) -> None:
    base.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for split, n in (("train", n_train), ("val", n_val)):
        x = rng.integers(0, 256, size=(n, 64, 64, 3), dtype=np.uint8)
        y = np.arange(n, dtype=np.int64) % 3
        np.save(base / f"x_{split}.npy", x)
        np.save(base / f"y_{split}.npy", y)
        meta = {"layout": "NHWC", "records": [{"square": i % 64} for i in range(n)]}
        (base / f"meta_{split}.json").write_text(json.dumps(meta), encoding="utf-8")


def _write_cfg(tmp_path: Path, train_overrides: dict[str, Any]) -> Path:
    data_dir = tmp_path / "squares"
    out_dir = tmp_path / "run"
    cfg = {
        "name": "nan_test",
        "seed": 7,
        "device": "cpu",
        "data": {"squares_dir": str(data_dir), "val_split": "val"},
        "model": {"backbone": "small_cnn", "num_classes": 3},
        "train": {
            "epochs": 1,
            "batch_size": 1,
            "lr": 1e-3,
            "loss": "focal",
            "augment": False,
            "amp": False,
            "num_workers": 0,
            "out_dir": str(out_dir),
            **train_overrides,
        },
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


def test_focal_loss_float32_and_clamps_extreme_logits() -> None:
    criterion = train_mod._build_loss({"loss": "focal", "focal_gamma": 2.0}, torch.device("cpu"))
    logits_fp16 = torch.tensor(
        [[60000.0, -60000.0, 0.0], [-60000.0, 60000.0, 0.0]],
        dtype=torch.float16,
    )
    targets = torch.tensor([0, 0], dtype=torch.long)
    loss = criterion(logits_fp16, targets)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    assert float(loss.item()) >= 0.0


def test_nan_loss_raises_after_20_consecutive_bad_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_dataset(tmp_path / "squares", n_train=25)
    cfg_path = _write_cfg(tmp_path, {"epochs": 1, "batch_size": 1, "loss": "focal"})

    class _AlwaysNaNLoss(nn.Module):
        def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            return logits.sum() * float("nan")

    monkeypatch.setattr(train_mod, "build_model", lambda _cfg: _TinyModel())
    monkeypatch.setattr(train_mod, "_build_loss", lambda _cfg, _dev: _AlwaysNaNLoss())

    with pytest.raises(RuntimeError) as exc_info:
        train_mod.train(cfg_path)
    msg = str(exc_info.value)
    assert "epoch=1" in msg
    assert "lr=" in msg
    assert "amp=" in msg
    assert "loss=focal" in msg


def test_nan_loss_raises_when_first_epoch_exceeds_5_percent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 20 batch, 2 batch NaN (10% > 5%) nhưng không liên tiếp > 20
    _make_dataset(tmp_path / "squares", n_train=20)
    cfg_path = _write_cfg(tmp_path, {"epochs": 1, "batch_size": 1, "loss": "ce"})

    class _TwoNaNLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            if self.calls in (1, 10):
                return logits.sum() * float("nan")
            return nn.functional.cross_entropy(logits, target)

    monkeypatch.setattr(train_mod, "build_model", lambda _cfg: _TinyModel())
    monkeypatch.setattr(train_mod, "_build_loss", lambda _cfg, _dev: _TwoNaNLoss())

    with pytest.raises(RuntimeError) as exc_info:
        train_mod.train(cfg_path)
    msg = str(exc_info.value)
    assert "epoch=1" in msg
    assert "lr=" in msg
    assert "amp=" in msg
    assert "loss=ce" in msg


def test_nan_loss_skips_isolated_bad_batch_and_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 25 batch, 1 batch NaN (4% <= 5%) -> bỏ qua batch xấu và hoàn thành huấn luyện
    _make_dataset(tmp_path / "squares", n_train=25)
    cfg_path = _write_cfg(tmp_path, {"epochs": 1, "batch_size": 1})

    class _OneNaNLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            if self.calls == 2:
                return logits.sum() * float("nan")
            return nn.functional.cross_entropy(logits, target)

    monkeypatch.setattr(train_mod, "build_model", lambda _cfg: _TinyModel())
    monkeypatch.setattr(train_mod, "_build_loss", lambda _cfg, _dev: _OneNaNLoss())

    metrics = train_mod.train(cfg_path)
    assert metrics["epochs_run"] == 1
    assert math.isfinite(metrics["best_val_loss"])


def test_grad_clip_applied_when_positive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_dataset(tmp_path / "squares", n_train=4)
    cfg_path = _write_cfg(tmp_path, {"epochs": 1, "batch_size": 2, "grad_clip": 0.5})

    seen_clips: list[float] = []
    orig_clip = torch.nn.utils.clip_grad_norm_

    def _spy_clip(parameters: Any, max_norm: float, *args: Any, **kwargs: Any) -> torch.Tensor:
        seen_clips.append(float(max_norm))
        return orig_clip(parameters, max_norm, *args, **kwargs)

    monkeypatch.setattr(train_mod, "build_model", lambda _cfg: _TinyModel())
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", _spy_clip)

    metrics = train_mod.train(cfg_path)
    assert seen_clips == [0.5, 0.5]
    assert metrics["config"]["train"]["grad_clip"] == 0.5


def test_non_finite_val_loss_treated_as_no_improvement_with_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _make_dataset(tmp_path / "squares", n_train=4)
    cfg_path = _write_cfg(tmp_path, {"epochs": 1, "batch_size": 2})

    def _nan_eval(*_args: Any, **_kwargs: Any) -> tuple[Any, ...]:
        cm = np.zeros((3, 3), dtype=int)
        empty = np.empty(0, dtype=np.int64)
        return float("nan"), 0.0, [0.0, 0.0, 0.0], cm, empty, empty, 1.0

    monkeypatch.setattr(train_mod, "build_model", lambda _cfg: _TinyModel())
    monkeypatch.setattr(train_mod, "_evaluate", _nan_eval)

    metrics = train_mod.train(cfg_path)
    captured = capsys.readouterr().out
    assert "warning: non-finite val_loss" in captured
    assert metrics["best_epoch"] == 0
    assert not (tmp_path / "run" / "model.pt").exists()
