"""CPU-only unit and smoke tests for SquareNet and chessvision.train."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from numpy.lib.format import open_memmap

from chessvision.model import ACTIVATIONS, BACKBONES, SquareNet, build_model, count_parameters
from chessvision.train import train


def _make_tiny_dataset(root: Path, n_train: int = 9, n_val: int = 6) -> Path:
    """Tạo tập memmap NHWC uint8 rất nhỏ trong thư mục tạm để test trên CPU."""
    rng = np.random.default_rng(123)
    root.mkdir(parents=True, exist_ok=True)
    for split, count in (("train", n_train), ("val", n_val)):
        x_mm = open_memmap(root / f"x_{split}.npy", mode="w+", dtype=np.uint8, shape=(count, 64, 64, 3))
        y_mm = open_memmap(root / f"y_{split}.npy", mode="w+", dtype=np.int64, shape=(count,))
        records: list[dict[str, Any]] = []
        for idx in range(count):
            label = idx % 3
            # Tạo ảnh tổng hợp có cường độ khác nhau nhẹ theo nhãn
            base_val = 40 + label * 80
            patch = np.clip(base_val + rng.integers(-10, 11, size=(64, 64, 3)), 0, 255).astype(np.uint8)
            x_mm[idx] = patch
            y_mm[idx] = label
            records.append({"image_id": f"{split}_{idx}", "game_id": 1, "square": idx % 64})
        x_mm.flush()
        y_mm.flush()
        meta = {"layout": "NHWC", "records": records}
        (root / f"meta_{split}.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


def _write_config(path: Path, cfg: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


@pytest.mark.parametrize("backbone", BACKBONES)
def test_squarenet_backbones_forward_cpu(backbone: str) -> None:
    model = SquareNet(backbone=backbone, activation="relu", freeze="none")
    model.eval()
    x = torch.randn(2, 3, 64, 64, dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (2, 3)
    assert logits.device.type == "cpu"
    assert torch.isfinite(logits).all()
    assert count_parameters(model) > 0


@pytest.mark.parametrize("activation", sorted(ACTIVATIONS))
def test_squarenet_activations_cpu(activation: str) -> None:
    model = SquareNet(backbone="small_cnn", activation=activation, freeze="none")
    expected_cls = ACTIVATIONS[activation]
    assert any(isinstance(m, expected_cls) for m in model.modules())
    x = torch.randn(2, 3, 64, 64, dtype=torch.float32)
    logits = model(x)
    assert logits.shape == (2, 3)
    assert torch.isfinite(logits).all()


def test_squarenet_freeze_policies() -> None:
    m_none = SquareNet(backbone="small_cnn", freeze="none")
    assert all(p.requires_grad for p in m_none.parameters())
    assert count_parameters(m_none, trainable_only=True) == count_parameters(m_none)

    m_head = SquareNet(backbone="small_cnn", freeze="all_but_head")
    assert all(not p.requires_grad for p in m_head.blocks.parameters())
    assert all(p.requires_grad for p in m_head.head.parameters())
    assert 0 < count_parameters(m_head, trainable_only=True) < count_parameters(m_head)

    m_first = SquareNet(backbone="small_cnn", freeze="first_n_blocks", freeze_n=2)
    for idx, block in enumerate(m_first.blocks):
        expected_grad = idx >= 2
        assert all(p.requires_grad is expected_grad for p in block.parameters())
    assert all(p.requires_grad for p in m_first.head.parameters())


@pytest.mark.parametrize(
    ("loss_name", "extra_train"),
    [
        ("ce", {}),
        ("label_smoothing", {"label_smoothing": 0.1}),
        ("focal", {"focal_gamma": 2.0}),
        ("weighted_ce", {"class_weights": [1.0, 2.0, 2.0]}),
    ],
)
def test_trainer_losses_and_metrics_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    loss_name: str,
    extra_train: dict[str, Any],
) -> None:
    monkeypatch.delenv("CHESS_SQUARES_DIR", raising=False)
    data_dir = _make_tiny_dataset(tmp_path / "squares")
    out_dir = tmp_path / f"run_{loss_name}"
    cfg = {
        "name": f"smoke_{loss_name}",
        "seed": 7,
        "device": "cpu",
        "data": {"squares_dir": str(data_dir)},
        "model": {"backbone": "small_cnn", "activation": "relu", "freeze": "none"},
        "train": {
            "epochs": 1,
            "batch_size": 3,
            "lr": 1e-3,
            "loss": loss_name,
            "augment": False,
            "out_dir": str(out_dir),
            **extra_train,
        },
    }
    cfg_path = _write_config(tmp_path / f"{loss_name}.yaml", cfg)
    metrics = train(cfg_path)

    ckpt_path = out_dir / "model.pt"
    metrics_path = out_dir / "metrics.json"
    assert ckpt_path.is_file()
    assert metrics_path.is_file()

    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved == metrics
    assert saved["config_name"] == f"smoke_{loss_name}"
    assert saved["seed"] == 7
    assert saved["device"] == "cpu"
    assert saved["num_params"] > 0
    assert saved["trainable_params"] == saved["num_params"]
    assert saved["ms_per_square"] >= 0.0

    assert isinstance(saved["class_accuracy"], list) and len(saved["class_accuracy"]) == 3
    assert all(0.0 <= acc <= 1.0 for acc in saved["class_accuracy"])

    cm = saved["confusion_matrix"]
    assert len(cm) == 3 and all(len(row) == 3 for row in cm)
    assert sum(sum(row) for row in cm) == 6

    pse = saved["per_square_error"]
    assert isinstance(pse, dict) and len(pse) == 6
    assert "a1" in pse
    assert all(0.0 <= err <= 1.0 for err in pse.values())

    assert saved["config"]["train"]["loss"] == loss_name
    assert saved["config"]["model"]["backbone"] == "small_cnn"

    # Kiểm tra checkpoint nạp lại được vào SquareNet
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert "state_dict" in ckpt and "model_config" in ckpt
    reloaded = build_model(saved["config"])
    reloaded.load_state_dict(ckpt["state_dict"])


def test_trainer_deterministic_seeding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CHESS_SQUARES_DIR", raising=False)
    data_dir = _make_tiny_dataset(tmp_path / "squares")

    def _run(run_name: str) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        out_dir = tmp_path / run_name
        cfg_path = _write_config(
            tmp_path / f"{run_name}.yaml",
            {
                "name": run_name,
                "seed": 42,
                "device": "cpu",
                "data": {"squares_dir": str(data_dir)},
                "model": {"backbone": "small_cnn", "activation": "gelu", "freeze": "none"},
                "train": {
                    "epochs": 2,
                    "batch_size": 3,
                    "lr": 1e-3,
                    "loss": "ce",
                    "augment": False,
                    "out_dir": str(out_dir),
                },
            },
        )
        metrics = train(cfg_path)
        ckpt = torch.load(out_dir / "model.pt", map_location="cpu", weights_only=True)
        return metrics, ckpt["state_dict"]

    m1, s1 = _run("det_a")
    m2, s2 = _run("det_b")

    assert m1["confusion_matrix"] == m2["confusion_matrix"]
    assert m1["class_accuracy"] == m2["class_accuracy"]
    assert s1.keys() == s2.keys()
    for key in s1:
        assert torch.equal(s1[key], s2[key])


def test_trainer_init_from_finetune_with_freeze(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CHESS_SQUARES_DIR", raising=False)
    data_dir = _make_tiny_dataset(tmp_path / "squares")

    base_out = tmp_path / "base_run"
    base_cfg = _write_config(
        tmp_path / "base.yaml",
        {
            "name": "base",
            "seed": 11,
            "device": "cpu",
            "data": {"squares_dir": str(data_dir)},
            "model": {"backbone": "small_cnn", "activation": "silu", "freeze": "none"},
            "train": {
                "epochs": 1,
                "batch_size": 3,
                "lr": 1e-3,
                "loss": "ce",
                "augment": False,
                "out_dir": str(base_out),
            },
        },
    )
    train(base_cfg)
    base_ckpt = base_out / "model.pt"
    base_state = torch.load(base_ckpt, map_location="cpu", weights_only=True)

    ft_out = tmp_path / "ft_run"
    ft_cfg = _write_config(
        tmp_path / "ft.yaml",
        {
            "name": "finetune",
            "seed": 11,
            "device": "cpu",
            "data": {"squares_dir": str(data_dir)},
            "model": {
                "backbone": "small_cnn",
                "activation": "silu",
                "freeze": "all_but_head",
                "init_from": str(base_ckpt),
            },
            "train": {
                "epochs": 1,
                "batch_size": 3,
                "lr": 1e-4,
                "loss": "ce",
                "augment": False,
                "out_dir": str(ft_out),
            },
        },
    )
    ft_metrics = train(ft_cfg)
    ft_state = torch.load(ft_out / "model.pt", map_location="cpu", weights_only=True)

    assert ft_metrics["trainable_params"] < ft_metrics["num_params"]
    assert ft_metrics["config"]["model"]["init_from"] == str(base_ckpt)
    # Các khối backbone đã đóng băng phải giữ nguyên trọng số từ base checkpoint
    for key, tensor in base_state.items():
        if key.startswith("blocks.") and tensor.is_floating_point() and "running_" not in key:
            assert torch.equal(ft_state[key], tensor)
