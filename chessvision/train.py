"""Huấn luyện và đánh giá SquareNet từ tập ô cờ memmap uint8 (NHWC hoặc NCHW)."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

from chessvision.vision import SquareNet


def _square_name(sq: int) -> str:
    rank, file_idx = divmod(sq, 8)
    return f"{chr(ord('a') + file_idx)}{rank + 1}"


def _read_meta(meta_path: Path) -> Any:
    if not meta_path.is_file():
        return None
    return json.loads(meta_path.read_text(encoding="utf-8"))


def extract_meta_records(meta: Any) -> list[dict[str, Any]]:
    """Trích danh sách bản ghi từng ô từ meta_*.json (hỗ trợ cả dạng dict lẫn list cũ)."""
    if isinstance(meta, Mapping):
        records = meta.get("records", [])
        return list(records) if isinstance(records, list) else []
    if isinstance(meta, list):
        return meta
    return []


def resolve_square_layout(x_shape: tuple[int, ...], meta: Any = None) -> str:
    """Xác định bố cục mảng ô (NHWC hoặc NCHW) từ meta_*.json và kiểm tra khớp shape."""
    if len(x_shape) != 4:
        raise ValueError(f"Expected 4D square array, got shape {x_shape}")

    declared: str | None = None
    if isinstance(meta, Mapping) and meta.get("layout") is not None:
        raw = str(meta["layout"]).strip().upper()
        if raw in ("NHWC", "HWC"):
            declared = "NHWC"
        elif raw in ("NCHW", "CHW"):
            declared = "NCHW"
        else:
            raise ValueError(f"Unsupported square layout in metadata: {meta['layout']!r}")

    if declared == "NHWC":
        if x_shape[3] != 3:
            raise ValueError(f"Metadata declares NHWC layout, but array shape is {x_shape}")
        return "NHWC"
    if declared == "NCHW":
        if x_shape[1] != 3:
            raise ValueError(f"Metadata declares NCHW layout, but array shape is {x_shape}")
        return "NCHW"

    # Suy luận từ shape khi không có trường layout trong metadata
    is_nhwc = x_shape[3] == 3
    is_nchw = x_shape[1] == 3
    if is_nhwc and not is_nchw:
        return "NHWC"
    if is_nchw and not is_nhwc:
        return "NCHW"
    raise ValueError(
        f"Cannot unambiguously infer layout for shape {x_shape}; specify 'layout' in meta_*.json"
    )


def square_to_nchw_float(arr: np.ndarray, layout: str) -> torch.Tensor:
    """Chuyển 1 ô cờ uint8 (HWC hoặc CHW) sang tensor float32 NCHW chuẩn hóa [0, 1]."""
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D square image, got shape {arr.shape}")
    tensor = torch.from_numpy(np.array(arr, copy=True))
    if layout == "NHWC":
        tensor = tensor.permute(2, 0, 1).contiguous()
    elif layout == "NCHW":
        tensor = tensor.contiguous()
    else:
        raise ValueError(f"Unsupported layout: {layout!r}")

    if arr.dtype == np.uint8:
        return tensor.to(dtype=torch.float32) / 255.0
    return tensor.to(dtype=torch.float32)


class SquareMemmapDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Dataset đọc memmap uint8 (NHWC hoặc NCHW) và trả tensor float32 (3, H, W) trong [0, 1]."""

    def __init__(self, squares_dir: str | Path, split: str, augment: bool = False) -> None:
        base = Path(squares_dir)
        self.x = np.load(base / f"x_{split}.npy", mmap_mode="r")
        self.y = np.load(base / f"y_{split}.npy", mmap_mode="r")
        self.meta = _read_meta(base / f"meta_{split}.json")
        self.layout = resolve_square_layout(tuple(self.x.shape), self.meta)
        self.augment = augment

    def __len__(self) -> int:
        return int(len(self.y))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = square_to_nchw_float(self.x[idx], self.layout)
        if self.augment:
            # Tăng cường độ sáng, tương phản, nhiễu (KHÔNG lật ngang)
            brightness = float(torch.empty(1).uniform_(0.85, 1.15))
            contrast = float(torch.empty(1).uniform_(0.85, 1.15))
            mean = img.mean(dim=(1, 2), keepdim=True)
            img = (img - mean) * contrast + mean * brightness
            img = (img + torch.randn_like(img) * 0.02).clamp(0.0, 1.0)
        label = torch.tensor(int(self.y[idx]), dtype=torch.long)
        return img, label


def _build_loss(cfg: Mapping[str, Any], device: torch.device) -> nn.Module:
    name = str(cfg.get("loss", "ce"))
    weights = cfg.get("class_weights")
    w_tensor = torch.tensor(weights, dtype=torch.float32, device=device) if weights else None
    if name == "ce":
        return nn.CrossEntropyLoss()
    if name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=w_tensor)
    if name == "label_smoothing":
        return nn.CrossEntropyLoss(label_smoothing=float(cfg.get("label_smoothing", 0.1)))
    if name == "focal":
        gamma = float(cfg.get("focal_gamma", 2.0))

        class _FocalLoss(nn.Module):
            def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                ce = F.cross_entropy(logits, target, weight=w_tensor, reduction="none")
                pt = torch.exp(-ce)
                return (((1.0 - pt) ** gamma) * ce).mean()

        return _FocalLoss()
    raise ValueError(f"Unknown loss: {name}")


def _resolve_device(device_cfg: str) -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def _apply_freeze(model: SquareNet, freeze: str, freeze_n: int) -> None:
    if freeze == "none":
        return
    if freeze == "all_but_head":
        for p in model.features.parameters():
            p.requires_grad = False
        return
    if freeze == "first_n_blocks":
        for layer in list(model.features)[: max(0, freeze_n) * 4]:
            for p in layer.parameters():
                p.requires_grad = False
        return
    raise ValueError(f"Unknown freeze mode: {freeze}")


def _build_model(model_cfg: Mapping[str, Any]) -> nn.Module:
    backbone = str(model_cfg.get("backbone", "small_cnn"))
    if backbone != "small_cnn":
        if backbone in ("mobilenet_v3_small", "resnet18"):
            raise NotImplementedError(f"Backbone {backbone!r} not wired yet; use 'small_cnn'")
        raise ValueError(f"Unknown backbone: {backbone}")
    model = SquareNet(activation=str(model_cfg.get("activation", "relu")))
    _apply_freeze(model, str(model_cfg.get("freeze", "none")), int(model_cfg.get("freeze_n", 0)))
    return model


def train(config_path: str | Path) -> dict[str, Any]:
    """Huấn luyện và đánh giá SquareNet từ cấu hình YAML."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("train", {})

    squares_dir = Path(os.environ.get("CHESS_SQUARES_DIR", data_cfg.get("squares_dir", "data/squares")))
    device = _resolve_device(str(cfg.get("device", "auto")))

    train_ds = SquareMemmapDataset(squares_dir, "train", augment=bool(train_cfg.get("augment", True)))
    val_split = "val" if (squares_dir / "x_val.npy").is_file() else "train"
    val_ds = SquareMemmapDataset(squares_dir, val_split, augment=False)
    if len(val_ds) == 0:
        val_split = "train"
        val_ds = SquareMemmapDataset(squares_dir, val_split, augment=False)

    batch_size = int(train_cfg.get("batch_size", 128))
    num_workers = int(train_cfg.get("num_workers", 0))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = _build_model(model_cfg).to(device)
    init_from = model_cfg.get("init_from")
    if init_from:
        state = torch.load(init_from, map_location=device, weights_only=True)
        model.load_state_dict(state)

    criterion = _build_loss(train_cfg, device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=float(train_cfg.get("lr", 1e-3)))
    epochs = int(train_cfg.get("epochs", 20))

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    preds_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for xb, yb in val_loader:
            logits = model(xb.to(device))
            preds_all.append(logits.argmax(dim=1).cpu().numpy())
            targets_all.append(yb.numpy())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    preds = np.concatenate(preds_all) if preds_all else np.empty(0, dtype=np.int64)
    targets = np.concatenate(targets_all) if targets_all else np.empty(0, dtype=np.int64)

    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(targets, preds):
        cm[int(t), int(p)] += 1

    class_acc = [
        float(cm[c, c] / cm[c].sum()) if cm[c].sum() > 0 else 0.0 for c in range(3)
    ]
    per_square_error: dict[str, float] = {}
    records = extract_meta_records(val_ds.meta)
    if records and len(preds) > 0:
        sq_err = np.zeros(64, dtype=int)
        sq_cnt = np.zeros(64, dtype=int)
        for rec, t, p in zip(records, targets, preds):
            sq = int(rec["square"])
            sq_cnt[sq] += 1
            sq_err[sq] += int(t != p)
        per_square_error = {
            _square_name(sq): float(sq_err[sq] / sq_cnt[sq])
            for sq in range(64)
            if sq_cnt[sq] > 0
        }

    metrics: dict[str, Any] = {
        "config_name": str(cfg.get("name", Path(config_path).stem)),
        "seed": seed,
        "device": str(device),
        "layout": train_ds.layout,
        "num_params": int(sum(p.numel() for p in model.parameters())),
        "ms_per_square": float(elapsed_ms / max(1, len(targets))),
        "class_accuracy": class_acc,
        "confusion_matrix": cm.tolist(),
        "per_square_error": per_square_error,
    }

    out_dir = Path(train_cfg.get("out_dir", f"runs/{metrics['config_name']}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SquareNet from YAML config")
    parser.add_argument("--config", default="configs/default.yaml")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    metrics = train(args.config)
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
