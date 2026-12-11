"""Kiểm thử tăng cường dữ liệu batch (color jitter theo kênh) trên CPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml

from chessvision.train import SquareMemmapDataset, _augment_batch, train


def test_augment_batch_shape_and_range() -> None:
    torch.manual_seed(0)
    xb = torch.rand((8, 3, 64, 64), dtype=torch.float32)
    # Kiểm tra biên 0.0 và 1.0 vẫn được kẹp trong [0, 1]
    xb[0].zero_()
    xb[1].fill_(1.0)

    out_jitter = _augment_batch(xb, color_jitter=True)
    out_no_jitter = _augment_batch(xb, color_jitter=False)

    assert out_jitter.shape == xb.shape
    assert out_jitter.dtype == xb.dtype
    assert float(out_jitter.min()) >= 0.0
    assert float(out_jitter.max()) <= 1.0

    assert out_no_jitter.shape == xb.shape
    assert float(out_no_jitter.min()) >= 0.0
    assert float(out_no_jitter.max()) <= 1.0


def test_color_jitter_scales_channels_independently() -> None:
    # Ảnh đồng nhất 0.5 ở cả 3 kênh: không có color_jitter thì trung bình 3 kênh gần bằng nhau
    xb = torch.full((4, 3, 64, 64), 0.5, dtype=torch.float32)

    torch.manual_seed(123)
    out_on = _augment_batch(xb, max_degrees=0.0, max_translate_px=0.0, color_jitter=True)
    ch_means_on = out_on.mean(dim=(2, 3))  # (4, 3)
    ch_spread_on = (ch_means_on.max(dim=1).values - ch_means_on.min(dim=1).values).max().item()

    torch.manual_seed(123)
    out_off = _augment_batch(xb, max_degrees=0.0, max_translate_px=0.0, color_jitter=False)
    ch_means_off = out_off.mean(dim=(2, 3))
    ch_spread_off = (ch_means_off.max(dim=1).values - ch_means_off.min(dim=1).values).max().item()

    # Với color_jitter=True, chênh lệch giữa các kênh lớn hơn rõ rệt so với chỉ có nhiễu Gaussian
    assert ch_spread_on > 0.01
    assert ch_spread_off < 0.005


def test_augment_does_not_horizontal_flip() -> None:
    torch.manual_seed(7)
    xb = torch.zeros((4, 3, 64, 64), dtype=torch.float32)
    xb[:, :, :, :32] = 0.9
    xb[:, :, :, 32:] = 0.1

    out = _augment_batch(xb, color_jitter=True)
    left_mean = out[:, :, :, :24].mean(dim=(1, 2, 3))
    right_mean = out[:, :, :, 40:].mean(dim=(1, 2, 3))
    assert torch.all(left_mean > right_mean)


def test_dataset_augment_preserves_labels_and_train_config_default(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    x = rng.integers(0, 256, size=(6, 64, 64, 3), dtype=np.uint8)
    y = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    np.save(tmp_path / "x_train.npy", x)
    np.save(tmp_path / "y_train.npy", y)

    ds = SquareMemmapDataset(tmp_path, "train", augment=True)
    for idx, expected in enumerate(y):
        img, label = ds[idx]
        assert img.shape == (3, 64, 64)
        assert float(img.min()) >= 0.0
        assert float(img.max()) <= 1.0
        assert int(label.item()) == int(expected)

    # Kiểm tra train.color_jitter mặc định là True trong cấu hình đã phân giải
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "aug_default",
                "seed": 1,
                "device": "cpu",
                "data": {"squares_dir": str(tmp_path)},
                "model": {"backbone": "small_cnn"},
                "train": {"epochs": 0, "batch_size": 4, "out_dir": str(tmp_path / "out")},
            }
        ),
        encoding="utf-8",
    )
    metrics = train(cfg_path)
    assert metrics["config"]["train"]["color_jitter"] is True
