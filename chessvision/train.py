#AI!: GIải thích code dưới đây;
"""Huấn luyện và đánh giá SquareNet từ tập ô cờ memmap uint8 (NHWC hoặc NCHW)."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from chessvision.model import build_model, count_parameters


def _square_name(sq: int) -> str:
    rank, file_idx = divmod(sq, 8)
    return f"{chr(ord('a') + file_idx)}{rank + 1}"


def read_meta(meta_path: Path) -> Any:
    """Đọc file meta_*.json nếu tồn tại, trả về None nếu không tìm thấy."""
    if not meta_path.is_file():
        return None
    return json.loads(meta_path.read_text(encoding="utf-8"))


_read_meta = read_meta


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
        x_path = base / f"x_{split}.npy"
        # File <= 2 GB nạp thẳng vào RAM để tránh seek đĩa ngẫu nhiên khi shuffle=True
        use_mmap = x_path.stat().st_size > 2 * 1024 * 1024 * 1024
        self.x = np.load(x_path, mmap_mode="r" if use_mmap else None)
        self.y = np.load(base / f"y_{split}.npy")
        self.meta = _read_meta(base / f"meta_{split}.json")
        self.layout = resolve_square_layout(tuple(self.x.shape), self.meta)
        self.augment = augment

    def __len__(self) -> int:
        return int(len(self.y))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = square_to_nchw_float(self.x[idx], self.layout)
        if self.augment:
            img = _augment_batch(img.unsqueeze(0)).squeeze(0)
        label = torch.tensor(int(self.y[idx]), dtype=torch.long)
        return img, label


def _build_loss(cfg: Mapping[str, Any], device: torch.device) -> nn.Module:
    name = str(cfg.get("loss", "ce"))
    weights = cfg.get("class_weights")
    w_tensor = torch.tensor(weights, dtype=torch.float32, device=device) if weights else None
    if name == "ce":
        return nn.CrossEntropyLoss()
    if name == "weighted_ce":
        if w_tensor is None:
            raise ValueError("weighted_ce requires non-empty train.class_weights")
        return nn.CrossEntropyLoss(weight=w_tensor)
    if name == "label_smoothing":
        return nn.CrossEntropyLoss(label_smoothing=float(cfg.get("label_smoothing", 0.1)))
    if name == "focal":
        gamma = float(cfg.get("focal_gamma", 2.0))

        class _FocalLoss(nn.Module):
            def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                # Tính hoàn toàn ở float32 và kẹp pt để tránh NaN khi chạy AMP fp16
                logits_f32 = logits.float()
                ce = F.cross_entropy(logits_f32, target, weight=w_tensor, reduction="none")
                pt = torch.exp(-ce).clamp(0.0, 1.0)
                one_minus_pt = (1.0 - pt).clamp(min=0.0)
                return ((one_minus_pt ** gamma) * ce).mean()

        return _FocalLoss()
    raise ValueError(f"Unknown loss: {name}")


def _seed_everything(seed: int) -> None:
    """Đặt seed cố định cho Python, NumPy và PyTorch để tái lập kết quả."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _resolve_device(device_cfg: str) -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def _build_optimizer(trainable: Sequence[nn.Parameter], train_cfg: Mapping[str, Any]) -> torch.optim.Optimizer:
    if not trainable:
        raise ValueError("No trainable parameters available; check model.freeze configuration")
    opt_name = str(train_cfg.get("optimizer", "adam")).lower()
    lr = float(train_cfg.get("lr", 1e-3))
    weight_decay = 1e-4 if train_cfg.get("weight_decay") is None else float(train_cfg["weight_decay"])
    if opt_name == "adam":
        return torch.optim.Adam(trainable, lr=lr, weight_decay=weight_decay)
    if opt_name == "adamw":
        return torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    if opt_name == "sgd":
        momentum = float(train_cfg.get("momentum", 0.9))
        return torch.optim.SGD(trainable, lr=lr, momentum=momentum, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer: {opt_name!r}. Choose from ('adam', 'adamw', 'sgd')")


def _lr_scale(epoch_idx: int, epochs: int, scheduler_name: str, warmup_epochs: int) -> float:
    """Hệ số nhân lr cho epoch 0-indexed với warmup tuyến tính và cosine annealing về 1% lr gốc."""
    if warmup_epochs > 0 and epoch_idx < warmup_epochs:
        return float(epoch_idx + 1) / float(warmup_epochs)
    if scheduler_name == "none":
        return 1.0
    if scheduler_name == "cosine":
        min_ratio = 0.01
        if warmup_epochs > 0:
            decay_epochs = max(1, epochs - warmup_epochs)
            progress = min(1.0, float(epoch_idx - warmup_epochs + 1) / float(decay_epochs))
        else:
            if epochs <= 1:
                return 1.0
            progress = min(1.0, float(epoch_idx) / float(epochs - 1))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"Unknown scheduler: {scheduler_name!r}. Choose from ('none', 'cosine')")


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    train_cfg: Mapping[str, Any],
    epochs: int,
) -> tuple[torch.optim.lr_scheduler.LambdaLR, str, int]:
    """Tạo LambdaLR theo train.scheduler ('none'|'cosine') và train.warmup_epochs."""
    scheduler_name = str(train_cfg.get("scheduler", "none")).lower()
    if scheduler_name not in ("none", "cosine"):
        raise ValueError(f"Unknown scheduler: {scheduler_name!r}. Choose from ('none', 'cosine')")
    warmup_epochs = int(train_cfg.get("warmup_epochs", 0))
    if warmup_epochs < 0:
        raise ValueError(f"train.warmup_epochs must be >= 0, got {warmup_epochs}")
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: _lr_scale(ep, epochs, scheduler_name, warmup_epochs),
    )
    return scheduler, scheduler_name, warmup_epochs


def _expand_path(value: str | Path) -> Path:
    return Path(os.path.expandvars(str(value)))


def resolve_squares_dirs(data_cfg: Mapping[str, Any]) -> list[Path]:
    """Xác định danh sách thư mục ô cờ: squares_dirs > squares_dir > CHESS_SQUARES_DIR > data/squares."""
    raw_dirs = data_cfg.get("squares_dirs")
    if raw_dirs:
        return [_expand_path(p) for p in raw_dirs]
    raw_dir = data_cfg.get("squares_dir")
    if raw_dir:
        return [_expand_path(raw_dir)]
    env_dir = os.environ.get("CHESS_SQUARES_DIR")
    if env_dir:
        return [_expand_path(env_dir)]
    return [Path("data/squares")]


_resolve_squares_dirs = resolve_squares_dirs


def _load_split_dataset(
    dirs: Sequence[Path], split: str, augment: bool
) -> tuple[Dataset[tuple[torch.Tensor, torch.Tensor]], str, list[dict[str, Any]]]:
    datasets: list[SquareMemmapDataset] = []
    records: list[dict[str, Any]] = []
    searched: list[str] = []
    for directory in dirs:
        x_path = directory / f"x_{split}.npy"
        searched.append(str(x_path))
        if x_path.is_file():
            ds = SquareMemmapDataset(directory, split, augment=augment)
            if len(ds) > 0:
                datasets.append(ds)
                records.extend(extract_meta_records(ds.meta))
    if not datasets:
        raise FileNotFoundError(
            f"Missing 'x_{split}.npy' (or empty {split!r} split); searched: {', '.join(searched)}"
        )
    layout = datasets[0].layout
    combined: Dataset[tuple[torch.Tensor, torch.Tensor]] = (
        datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    )
    return combined, layout, records


def _format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    hours, rem = divmod(sec, 3600)
    minutes, s = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h{minutes:02d}m{s:02d}s"
    if minutes > 0:
        return f"{minutes}m{s:02d}s"
    return f"{s}s"


def _augment_batch(
    xb: torch.Tensor,
    *,
    max_degrees: float = 5.0,
    max_translate_px: float = 4.0,
    color_jitter: bool = True,
) -> torch.Tensor:
    """Tăng cường xoay/dịch nhẹ (affine_grid), độ sáng, tương phản, color jitter theo kênh, nhiễu cả batch (KHÔNG lật ngang)."""
    bsz, channels, height, width = xb.shape
    # Xoay tối đa ±max_degrees và dịch tối đa ±max_translate_px (tọa độ chuẩn hóa [-1, 1]), không lật ngang
    max_rad = math.radians(max_degrees)
    max_tx = 2.0 * max_translate_px / max(1, width)
    max_ty = 2.0 * max_translate_px / max(1, height)
    angles = torch.empty(bsz, device=xb.device, dtype=xb.dtype).uniform_(-max_rad, max_rad)
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)
    tx = torch.empty(bsz, device=xb.device, dtype=xb.dtype).uniform_(-max_tx, max_tx)
    ty = torch.empty(bsz, device=xb.device, dtype=xb.dtype).uniform_(-max_ty, max_ty)
    theta = torch.zeros((bsz, 2, 3), device=xb.device, dtype=xb.dtype)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, list(xb.size()), align_corners=False)
    warped = F.grid_sample(xb, grid, mode="bilinear", padding_mode="border", align_corners=False)

    brightness = torch.empty((bsz, 1, 1, 1), device=xb.device, dtype=xb.dtype).uniform_(0.85, 1.15)
    contrast = torch.empty((bsz, 1, 1, 1), device=xb.device, dtype=xb.dtype).uniform_(0.85, 1.15)
    mean = warped.mean(dim=(2, 3), keepdim=True)
    out = (warped - mean) * contrast + mean * brightness
    if color_jitter:
        # Nhân độc lập từng kênh màu với hệ số ngẫu nhiên trong [0.9, 1.1]
        channel_scale = torch.empty((bsz, channels, 1, 1), device=xb.device, dtype=xb.dtype).uniform_(0.9, 1.1)
        out = out * channel_scale
    return (out + torch.randn_like(out) * 0.02).clamp(0.0, 1.0)


def _evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
    *,
    use_amp: bool = False,
) -> tuple[float, float, list[float], np.ndarray, np.ndarray, np.ndarray, float]:
    """Đánh giá model trên val_loader; trả (loss, acc, class_acc, cm, preds, targets, elapsed_ms)."""
    model.eval()
    preds_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []
    loss_sum = 0.0
    total = 0
    non_blocking = device.type == "cuda"
    t0 = time.perf_counter()
    with torch.no_grad():
        for xb, yb in loader:
            xb_dev = xb.to(device, non_blocking=non_blocking)
            yb_dev = yb.to(device, non_blocking=non_blocking)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(xb_dev)
                batch_loss = criterion(logits, yb_dev)
            bs = int(yb.size(0))
            loss_sum += float(batch_loss.item()) * bs
            total += bs
            preds_all.append(logits.argmax(dim=1).cpu().numpy())
            targets_all.append(yb.numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    preds = np.concatenate(preds_all) if preds_all else np.empty(0, dtype=np.int64)
    targets = np.concatenate(targets_all) if targets_all else np.empty(0, dtype=np.int64)
    num_classes = int(getattr(model, "num_classes", 3))
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(targets, preds):
        cm[int(t), int(p)] += 1
    val_loss = loss_sum / max(1, total)
    val_acc = float((preds == targets).mean()) if len(targets) > 0 else 0.0
    class_acc = [
        float(cm[c, c] / cm[c].sum()) if cm[c].sum() > 0 else 0.0 for c in range(num_classes)
    ]
    return val_loss, val_acc, class_acc, cm, preds, targets, elapsed_ms


def train(config_path: str | Path) -> dict[str, Any]:
    """Huấn luyện và đánh giá SquareNet từ cấu hình YAML."""
    raw_cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if raw_cfg is None:
        raw_cfg = {}
    elif not isinstance(raw_cfg, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}, got {type(raw_cfg).__name__}")
    config_name = str(raw_cfg.get("name", Path(config_path).stem))
    seed = int(raw_cfg.get("seed", 42))
    _seed_everything(seed)

    data_cfg = dict(raw_cfg.get("data", {}) or {})
    model_cfg = dict(raw_cfg.get("model", {}) or {})
    train_cfg = dict(raw_cfg.get("train", {}) or {})

    squares_dirs = resolve_squares_dirs(data_cfg)
    device_cfg = str(raw_cfg.get("device", "auto"))
    device = _resolve_device(device_cfg)

    augment = bool(train_cfg.get("augment", True))
    color_jitter = bool(train_cfg.get("color_jitter", True))
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    if use_amp and hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = True

    # Augment được chạy vector hóa cả batch trên GPU trong vòng train để tránh nghẽn CPU
    train_ds, layout, _ = _load_split_dataset(squares_dirs, "train", augment=False)
    requested_val_split = str(data_cfg.get("val_split", "val"))
    try:
        val_ds, _, val_records = _load_split_dataset(squares_dirs, requested_val_split, augment=False)
        val_split = requested_val_split
    except FileNotFoundError:
        val_ds, _, val_records = _load_split_dataset(squares_dirs, "train", augment=False)
        val_split = "train"

    batch_size = int(train_cfg.get("batch_size", 128))
    num_workers = int(train_cfg.get("num_workers", 0))
    pin_memory = device.type == "cuda"
    loader_extra: dict[str, Any] = {}
    if num_workers > 0:
        loader_extra["persistent_workers"] = True
        loader_extra["prefetch_factor"] = 2
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
        **loader_extra,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        **loader_extra,
    )

    init_from_raw = model_cfg.get("init_from") or train_cfg.get("init_from")
    init_from = str(_expand_path(init_from_raw)) if init_from_raw else None
    resolved_model_cfg = {
        "backbone": str(model_cfg.get("backbone", "small_cnn")),
        "activation": str(model_cfg.get("activation", "relu")),
        "freeze": str(model_cfg.get("freeze", "none")),
        "freeze_n": int(model_cfg.get("freeze_n", 0)),
        "num_classes": int(model_cfg.get("num_classes", 3)),
        "pretrained": bool(model_cfg.get("pretrained", False)),
        "imagenet_norm": model_cfg.get("imagenet_norm"),
        "init_from": init_from,
    }
    model = build_model(resolved_model_cfg).to(device)
    resolved_model_cfg["imagenet_norm"] = bool(getattr(model, "imagenet_norm", False))

    loss_name = str(train_cfg.get("loss", "ce"))
    criterion = _build_loss(train_cfg, device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = _build_optimizer(trainable, train_cfg)
    epochs = int(train_cfg.get("epochs", 20))
    scheduler, scheduler_name, warmup_epochs = _build_scheduler(optimizer, train_cfg, epochs)
    early_stopping_cfg = dict(train_cfg.get("early_stopping", {}) or {})
    patience = int(early_stopping_cfg.get("patience", 5))
    raw_grad_clip = train_cfg.get("grad_clip")
    grad_clip = float(raw_grad_clip) if raw_grad_clip is not None else None
    total_params = count_parameters(model)
    trainable_params = count_parameters(model, trainable_only=True)

    out_dir = _expand_path(train_cfg.get("out_dir", f"runs/{config_name}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "model.pt"
    checkpoint_model_config: dict[str, Any] = {
        "backbone": resolved_model_cfg["backbone"],
        "activation": resolved_model_cfg["activation"],
        "freeze": resolved_model_cfg["freeze"],
        "freeze_n": resolved_model_cfg["freeze_n"],
        "num_classes": resolved_model_cfg["num_classes"],
        "pretrained": resolved_model_cfg["pretrained"],
    }
    if resolved_model_cfg["imagenet_norm"]:
        checkpoint_model_config["imagenet_norm"] = True

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(
        f"[train] config={config_name} | device={device} | amp={'fp16' if use_amp else 'off'} | "
        f"backbone={resolved_model_cfg['backbone']} "
        f"(act={resolved_model_cfg['activation']}, freeze={resolved_model_cfg['freeze']}) | "
        f"params={trainable_params:,}/{total_params:,} | train={len(train_ds):,} {val_split}={len(val_ds):,} | "
        f"batch={batch_size} workers={num_workers} epochs={epochs} lr={optimizer.param_groups[0]['lr']:.2e} loss={loss_name}",
        flush=True,
    )

    num_classes = int(getattr(model, "num_classes", resolved_model_cfg["num_classes"]))
    val_loss = 0.0
    val_acc = 0.0
    class_acc = [0.0] * num_classes
    cm = np.zeros((num_classes, num_classes), dtype=int)
    preds = np.empty(0, dtype=np.int64)
    targets = np.empty(0, dtype=np.int64)
    elapsed_ms = 0.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_run = 0
    no_improve_epochs = 0
    lr_history: list[float] = []
    consecutive_bad_batches = 0

    for epoch in range(1, epochs + 1):
        epoch_t0 = time.perf_counter()
        current_lr = float(optimizer.param_groups[0]["lr"])
        lr_history.append(current_lr)
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0
        epoch_batches = 0
        epoch_bad_batches = 0
        for xb, yb in train_loader:
            epoch_batches += 1
            xb = xb.to(device, non_blocking=pin_memory)
            yb = yb.to(device, non_blocking=pin_memory)
            if augment:
                xb = _augment_batch(xb, color_jitter=color_jitter)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            if not bool(torch.isfinite(loss).all().item()):
                consecutive_bad_batches += 1
                epoch_bad_batches += 1
                if consecutive_bad_batches > 20:
                    raise RuntimeError(
                        f"Non-finite training loss for {consecutive_bad_batches} consecutive batches "
                        f"(epoch={epoch}, lr={current_lr:.2e}, amp={use_amp}, loss={loss_name})"
                    )
                continue
            consecutive_bad_batches = 0
            if use_amp:
                scaler.scale(loss).backward()
                if grad_clip is not None and grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip is not None and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
                optimizer.step()
            bs = int(yb.size(0))
            train_loss_sum += float(loss.item()) * bs
            train_correct += int((logits.argmax(dim=1) == yb).sum().item())
            train_total += bs

        if epoch == 1 and epoch_batches > 0 and (epoch_bad_batches / epoch_batches) > 0.05:
            raise RuntimeError(
                f"Non-finite training loss in {epoch_bad_batches}/{epoch_batches} batches (>5%) "
                f"(epoch={epoch}, lr={current_lr:.2e}, amp={use_amp}, loss={loss_name})"
            )

        train_loss = train_loss_sum / max(1, train_total)
        train_acc = train_correct / max(1, train_total)
        val_loss, val_acc, class_acc, cm, preds, targets, elapsed_ms = _evaluate(
            model, val_loader, criterion, device, use_amp=use_amp
        )
        epochs_run = epoch
        if not math.isfinite(val_loss):
            print(
                f"[train] warning: non-finite val_loss={val_loss} at epoch {epoch}; treating as no improvement",
                flush=True,
            )
            improved = False
        else:
            improved = val_loss < best_val_loss
        if improved:
            best_val_loss = float(val_loss)
            best_epoch = epoch
            no_improve_epochs = 0
            # Chỉ lưu model.pt khi val_loss cải thiện nghiêm ngặt so với mọi epoch trước
            torch.save(
                {"state_dict": model.state_dict(), "model_config": checkpoint_model_config},
                ckpt_path,
            )
        else:
            no_improve_epochs += 1

        epoch_sec = time.perf_counter() - epoch_t0
        eta_sec = epoch_sec * max(0, epochs - epoch)
        class_acc_str = (
            f"E={class_acc[0]:.3f} W={class_acc[1]:.3f} B={class_acc[2]:.3f}"
            if len(class_acc) == 3
            else " ".join(f"C{i}={acc:.3f}" for i, acc in enumerate(class_acc))
        )
        print(
            f"epoch {epoch:03d}/{epochs:03d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"({class_acc_str}) | "
            f"lr={current_lr:.2e} | {epoch_sec:.1f}s | eta={_format_duration(eta_sec)}",
            flush=True,
        )
        if epoch < epochs:
            scheduler.step()
        if patience > 0 and no_improve_epochs >= patience:
            break

    if epochs <= 0:
        val_loss, val_acc, class_acc, cm, preds, targets, elapsed_ms = _evaluate(
            model, val_loader, criterion, device, use_amp=use_amp
        )
        best_val_loss = float(val_loss)
        torch.save(
            {"state_dict": model.state_dict(), "model_config": checkpoint_model_config},
            ckpt_path,
        )
    elif best_epoch != epochs_run and ckpt_path.is_file():
        # Đánh giá cuối cùng trên trọng số tốt nhất đã lưu thay vì epoch cuối
        best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(best_ckpt["state_dict"])
        val_loss, val_acc, class_acc, cm, preds, targets, elapsed_ms = _evaluate(
            model, val_loader, criterion, device, use_amp=use_amp
        )
    per_square_error: dict[str, float] = {}
    if val_records and len(preds) > 0:
        sq_err = np.zeros(64, dtype=int)
        sq_cnt = np.zeros(64, dtype=int)
        for rec, t, p in zip(val_records, targets, preds):
            sq = int(rec["square"])
            sq_cnt[sq] += 1
            sq_err[sq] += int(t != p)
        per_square_error = {
            _square_name(sq): float(sq_err[sq] / sq_cnt[sq])
            for sq in range(64)
            if sq_cnt[sq] > 0
        }

    resolved_config: dict[str, Any] = {
        "name": config_name,
        "seed": seed,
        "device": str(device),
        "data": {
            **data_cfg,
            "squares_dirs": [str(d) for d in squares_dirs],
            "val_split": val_split,
        },
        "model": resolved_model_cfg,
        "train": {
            **train_cfg,
            "epochs": epochs,
            "early_stopping": {**early_stopping_cfg, "patience": patience},
            "batch_size": batch_size,
            "optimizer": str(train_cfg.get("optimizer", "adam")).lower(),
            "lr": float(train_cfg.get("lr", 1e-3)),
            "weight_decay": 1e-4 if train_cfg.get("weight_decay") is None else float(train_cfg["weight_decay"]),
            "scheduler": scheduler_name,
            "warmup_epochs": warmup_epochs,
            "loss": loss_name,
            "grad_clip": grad_clip,
            "augment": augment,
            "color_jitter": color_jitter,
            "amp": use_amp,
            "num_workers": num_workers,
            "out_dir": str(out_dir),
        },
    }

    metrics: dict[str, Any] = {
        "config_name": config_name,
        "seed": seed,
        "device": str(device),
        "layout": layout,
        "num_params": count_parameters(model),
        "trainable_params": count_parameters(model, trainable_only=True),
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "epochs_run": epochs_run,
        "lr_history": lr_history,
        "ms_per_square": float(elapsed_ms / max(1, len(targets))),
        "class_accuracy": class_acc,
        "confusion_matrix": cm.tolist(),
        "per_square_error": per_square_error,
        "config": resolved_config,
    }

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
