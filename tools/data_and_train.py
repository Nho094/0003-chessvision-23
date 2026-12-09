from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from numpy.lib.format import open_memmap
from torch import nn
from torch.utils.data import DataLoader, Dataset

from chessvision.vision import SquareNet, board_warp, squares

try:
    import cv2
except ImportError:  # shortcut: fallback torchvision khi môi trường chưa cài opencv-python
    cv2 = None

DEFAULT_CORNER_ORDER = ("top_left", "top_right", "bottom_right", "bottom_left")

_PIECE_SYMBOL: dict[str, str] = {
    "white-pawn": "P",
    "white-rook": "R",
    "white-knight": "N",
    "white-bishop": "B",
    "white-queen": "Q",
    "white-king": "K",
    "black-pawn": "p",
    "black-rook": "r",
    "black-knight": "n",
    "black-bishop": "b",
    "black-queen": "q",
    "black-king": "k",
}


def _square_name(sq: int) -> str:
    rank, file_idx = divmod(sq, 8)
    return f"{chr(ord('a') + file_idx)}{rank + 1}"


def _parse_square(name: str) -> int:
    if len(name) != 2 or name[0] not in "abcdefgh" or name[1] not in "12345678":
        raise ValueError(f"Invalid square name: {name}")
    return (int(name[1]) - 1) * 8 + (ord(name[0]) - ord("a"))


@dataclass(frozen=True)
class Sample:
    image_path: Path
    fen: str
    corners: np.ndarray  # shape (4, 2) float32
    game_id: str | int
    image_id: str | int
    split: str | None = None


def _require_keys(obj: dict[str, Any], keys: Sequence[str], context: str) -> None:
    missing = [k for k in keys if k not in obj]
    if missing:
        raise ValueError(f"Missing required keys in {context}: {', '.join(missing)}")


def _parse_corners(raw: Any, corner_order: Sequence[str], context: str) -> np.ndarray:
    if isinstance(raw, dict):
        _require_keys(raw, corner_order, context)
        pts = np.asarray([raw[k] for k in corner_order], dtype=np.float32)
    else:
        pts = np.asarray(raw, dtype=np.float32)
    if pts.shape != (4, 2):
        raise ValueError(f"Corners in {context} must have shape (4, 2), got {pts.shape}")
    return pts


def _pieces_to_fen(
    pieces: Sequence[dict[str, Any]],
    cat_by_id: dict[int, str],
) -> str:
    grid = [""] * 64
    for item in pieces:
        name = cat_by_id.get(item["category_id"], "empty")
        if name == "empty":
            continue
        if name not in _PIECE_SYMBOL:
            raise ValueError(f"Unknown ChessReD category name: {name}")
        grid[_parse_square(item["chessboard_position"])] = _PIECE_SYMBOL[name]

    rows: list[str] = []
    for rank in range(7, -1, -1):
        row = ""
        empty = 0
        for file_idx in range(8):
            sym = grid[rank * 8 + file_idx]
            if sym:
                if empty:
                    row += str(empty)
                    empty = 0
                row += sym
            else:
                empty += 1
        if empty:
            row += str(empty)
        rows.append(row)
    return "/".join(rows)


def load_chessred(
    root: str | Path,
    annotations_file: str = "annotations.json",
    corner_order: Sequence[str] = DEFAULT_CORNER_ORDER,
) -> list[Sample]:
    """Đọc tập con ChessReD2K (có 4 góc) theo đúng docs/chessred_format.md."""
    root_path = Path(root)
    ann_path = root_path / annotations_file
    if not ann_path.is_file():
        raise FileNotFoundError(f"Annotation file not found: {ann_path}")

    data = json.loads(ann_path.read_text(encoding="utf-8"))
    _require_keys(data, ("images", "annotations", "categories"), str(ann_path))
    _require_keys(data["annotations"], ("pieces", "corners"), f"{ann_path}:annotations")

    cat_by_id = {c["id"]: c["name"] for c in data["categories"]}
    corners_by_img = {c["image_id"]: c["corners"] for c in data["annotations"]["corners"]}

    pieces_by_img: dict[int, list[dict[str, Any]]] = {}
    for p in data["annotations"]["pieces"]:
        pieces_by_img.setdefault(p["image_id"], []).append(p)

    split_by_img: dict[int, str] = {}
    splits = data.get("splits", {})
    c2k = splits.get("chessred2k") if isinstance(splits, dict) else None
    if isinstance(c2k, dict):
        for split_name in ("train", "val", "test"):
            split_obj = c2k.get(split_name, {})
            ids = split_obj.get("image_ids", split_obj) if isinstance(split_obj, dict) else split_obj
            if isinstance(ids, list):
                for img_id in ids:
                    split_by_img[img_id] = split_name

    samples: list[Sample] = []
    for img in data["images"]:
        _require_keys(img, ("id", "path", "game_id"), "ChessReD image entry")
        img_id = img["id"]
        if img_id not in corners_by_img:
            continue  # chỉ dùng tập con ChessReD2K có nhãn 4 góc
        img_path = root_path / img["path"]
        if not img_path.is_file() and "sample_file" in img:
            img_path = root_path / img["sample_file"]
        pts = _parse_corners(corners_by_img[img_id], corner_order, f"corners[image_id={img_id}]")
        fen = _pieces_to_fen(pieces_by_img.get(img_id, ()), cat_by_id)
        samples.append(
            Sample(
                image_path=img_path,
                fen=fen,
                corners=pts,
                game_id=img["game_id"],
                image_id=img_id,
                split=split_by_img.get(img_id),
            )
        )
    return samples


def load_own(
    root: str | Path,
    annotations_file: str = "annotations.json",
    corner_order: Sequence[str] = DEFAULT_CORNER_ORDER,
) -> list[Sample]:
    """Đọc tập ảnh tự chụp (JSON list hoặc dict chứa key 'samples'/'images')."""
    root_path = Path(root)
    ann_path = root_path / annotations_file
    if not ann_path.is_file():
        raise FileNotFoundError(f"Annotation file not found: {ann_path}")

    raw = json.loads(ann_path.read_text(encoding="utf-8"))
    entries = raw if isinstance(raw, list) else raw.get("samples", raw.get("images"))
    if not isinstance(entries, list):
        raise ValueError(f"Expected list or dict with 'samples'/'images' in {ann_path}")

    samples: list[Sample] = []
    for idx, item in enumerate(entries):
        _require_keys(item, ("path", "fen", "corners"), f"own entry[{idx}]")
        pts = _parse_corners(item["corners"], corner_order, f"own entry[{idx}].corners")
        samples.append(
            Sample(
                image_path=root_path / item["path"],
                fen=item["fen"],
                corners=pts,
                game_id=item.get("game_id", "own"),
                image_id=item.get("id", idx),
                split=item.get("split"),
            )
        )
    return samples


def load_dataset(
    source: str,
    root: str | Path,
    annotations_file: str = "annotations.json",
    corner_order: Sequence[str] = DEFAULT_CORNER_ORDER,
) -> list[Sample]:
    if source == "chessred":
        return load_chessred(root, annotations_file=annotations_file, corner_order=corner_order)
    if source == "own":
        return load_own(root, annotations_file=annotations_file, corner_order=corner_order)
    raise ValueError(f"Unknown dataset source: {source}")


def fen_to_labels(fen: str) -> np.ndarray:
    """Chuyển FEN sang nhãn 3 lớp (64,) uint8 theo thứ tự chess.SQUARES: 0=trống, 1=trắng, 2=đen."""
    ranks = fen.split()[0].split("/")
    if len(ranks) != 8:
        raise ValueError(f"Invalid FEN board part: {fen}")
    labels = np.zeros(64, dtype=np.uint8)
    for r_idx, rank_str in enumerate(ranks):
        rank = 7 - r_idx
        file_idx = 0
        for ch in rank_str:
            if ch.isdigit():
                file_idx += int(ch)
            elif ch.isalpha():
                labels[rank * 8 + file_idx] = 1 if ch.isupper() else 2
                file_idx += 1
            else:
                raise ValueError(f"Invalid FEN character: {ch}")
        if file_idx != 8:
            raise ValueError(f"Invalid FEN rank width in {rank_str!r}")
    return labels


def split_by_game(
    samples: Sequence[Sample],
    ratios: Sequence[float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, list[Sample]]:
    """Chia tập theo game_id để tránh rò rỉ giữa train/val/test."""
    buckets: dict[str, list[Sample]] = {"train": [], "val": [], "test": []}
    if samples and all(s.split in buckets for s in samples):
        # Dùng chia tập chính thức nếu không có game_id nào nằm ở nhiều split
        game_splits: dict[Any, set[str]] = {}
        for s in samples:
            game_splits.setdefault(s.game_id, set()).add(s.split)  # type: ignore[arg-type]
        if all(len(sp) == 1 for sp in game_splits.values()):
            for s in samples:
                buckets[s.split].append(s)  # type: ignore[index]
            return buckets

    by_game: dict[Any, list[Sample]] = {}
    for s in samples:
        by_game.setdefault(s.game_id, []).append(s)

    game_ids = sorted(by_game.keys(), key=str)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(game_ids))
    n = len(game_ids)
    n_train = max(1, int(round(n * ratios[0]))) if n > 0 else 0
    n_val = int(round(n * ratios[1])) if n - n_train > 0 else 0

    for rank, idx in enumerate(order):
        gid = game_ids[int(idx)]
        target = "train" if rank < n_train else ("val" if rank < n_train + n_val else "test")
        buckets[target].extend(by_game[gid])
    return buckets


def _read_rgb(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    if path.suffix.lower() == ".npy":
        return np.load(path)
    if cv2 is not None:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to decode image: {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    from PIL import Image  # shortcut: fallback PIL khi chưa cài opencv-python

    return np.asarray(Image.open(path).convert("RGB"))


def make_squares(
    samples: Sequence[Sample],
    out_dir: str | Path,
    margin: float = 0.2,
    extra_top: float = 0.0,
    board_size: int = 512,
    tile_size: int = 64,
    seed: int = 42,
    split_ratios: Sequence[float] = (0.7, 0.15, 0.15),
) -> dict[str, int]:
    """Warp, cắt 64 ô và ghi ra memmap uint8 (x_{split}.npy, y_{split}.npy, meta_{split}.json)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    grouped = split_by_game(samples, ratios=split_ratios, seed=seed)
    counts: dict[str, int] = {}

    for split_name, split_samples in grouped.items():
        total = len(split_samples) * 64
        counts[split_name] = total
        if total == 0:
            continue

        x_mm = open_memmap(
            out_path / f"x_{split_name}.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(total, tile_size, tile_size, 3),
        )
        y_mm = open_memmap(
            out_path / f"y_{split_name}.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(total,),
        )
        meta: list[dict[str, Any]] = []

        for i, sample in enumerate(split_samples):
            img = _read_rgb(sample.image_path)
            warped = board_warp(img, sample.corners, size=board_size)
            tiles = squares(warped, margin=margin, extra_top=extra_top, tile_size=tile_size)
            tiles_u8 = np.clip(np.rint(np.transpose(tiles, (0, 2, 3, 1)) * 255.0), 0, 255).astype(
                np.uint8
            )
            labels = fen_to_labels(sample.fen)
            start = i * 64
            x_mm[start : start + 64] = tiles_u8
            y_mm[start : start + 64] = labels
            for sq in range(64):
                meta.append({"image_id": sample.image_id, "game_id": sample.game_id, "square": sq})

        x_mm.flush()
        y_mm.flush()
        (out_path / f"meta_{split_name}.json").write_text(json.dumps(meta), encoding="utf-8")

    return counts


class SquareMemmapDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Dataset đọc memmap uint8 (N, H, W, 3) không nạp toàn bộ vào RAM."""

    def __init__(self, squares_dir: str | Path, split: str, augment: bool = False) -> None:
        base = Path(squares_dir)
        self.x = np.load(base / f"x_{split}.npy", mmap_mode="r")
        self.y = np.load(base / f"y_{split}.npy", mmap_mode="r")
        self.augment = augment

    def __len__(self) -> int:
        return int(len(self.y))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = torch.from_numpy(np.array(self.x[idx], copy=True)).permute(2, 0, 1).float() / 255.0
        if self.augment:
            # Tăng cường độ sáng, tương phản, nhiễu (KHÔNG lật ngang)
            brightness = float(torch.empty(1).uniform_(0.85, 1.15))
            contrast = float(torch.empty(1).uniform_(0.85, 1.15))
            mean = img.mean(dim=(1, 2), keepdim=True)
            img = (img - mean) * contrast + mean * brightness
            img = (img + torch.randn_like(img) * 0.02).clamp(0.0, 1.0)
        label = torch.tensor(int(self.y[idx]), dtype=torch.long)
        return img, label


def _build_loss(cfg: dict[str, Any], device: torch.device) -> nn.Module:
    name = cfg.get("loss", "ce")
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


def _build_model(model_cfg: dict[str, Any]) -> nn.Module:
    backbone = str(model_cfg.get("backbone", "small_cnn"))
    if backbone != "small_cnn":
        if backbone in ("mobilenet_v3_small", "resnet18"):
            # shortcut: chỉ gắn sẵn small_cnn (SquareNet); thêm torchvision backbone khi cần
            raise NotImplementedError(f"Backbone {backbone!r} not wired yet; use 'small_cnn'")
        raise ValueError(f"Unknown backbone: {backbone}")
    model = SquareNet(activation=str(model_cfg.get("activation", "relu")))
    _apply_freeze(model, str(model_cfg.get("freeze", "none")), int(model_cfg.get("freeze_n", 0)))
    return model


def train(config_path: str | Path) -> dict[str, Any]:
    """Huấn luyện SquareNet từ cấu hình YAML, hỗ trợ CUDA khi có sẵn."""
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
    meta_path = squares_dir / f"meta_{val_split}.json"
    if meta_path.is_file() and len(preds) > 0:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        sq_err = np.zeros(64, dtype=int)
        sq_cnt = np.zeros(64, dtype=int)
        for m, t, p in zip(meta, targets, preds):
            sq = int(m["square"])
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


def _cli() -> None:
    parser = argparse.ArgumentParser(description="ChessVision data preparation and training")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_make = sub.add_parser("make-squares", help="Build NumPy memmap square dataset")
    p_make.add_argument("--config", default="configs/default.yaml")

    p_train = sub.add_parser("train", help="Train SquareNet from YAML config")
    p_train.add_argument("--config", default="configs/default.yaml")

    args = parser.parse_args()
    if args.cmd == "make-squares":
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        d = cfg["data"]
        root = os.environ.get(d.get("root_env", "CHESSRED_DIR"))
        if not root:
            raise ValueError(f"Environment variable {d.get('root_env', 'CHESSRED_DIR')} is not set")
        out_dir = os.environ.get("CHESS_SQUARES_DIR", d.get("squares_dir", "data/squares"))
        samples = load_dataset(
            source=d.get("source", "chessred"),
            root=root,
            annotations_file=d.get("annotations_file", "annotations.json"),
            corner_order=d.get("corner_order", DEFAULT_CORNER_ORDER),
        )
        counts = make_squares(
            samples,
            out_dir=out_dir,
            margin=float(d.get("margin", 0.2)),
            extra_top=float(d.get("extra_top", 0.0)),
            board_size=int(d.get("board_size", 512)),
            tile_size=int(d.get("tile_size", 64)),
            seed=int(cfg.get("seed", 42)),
            split_ratios=d.get("split_ratios", (0.7, 0.15, 0.15)),
        )
        print(json.dumps(counts))
    elif args.cmd == "train":
        metrics = train(args.config)
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    _cli()
