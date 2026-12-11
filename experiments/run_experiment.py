"""Trình chạy thí nghiệm từ cấu hình YAML, kiểm tra điều kiện nhất quán và xuất metrics.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from chessvision.model import ACTIVATIONS, BACKBONES, FREEZE_POLICIES, build_model
from chessvision.train import (
    SquareMemmapDataset,
    _square_name,
    extract_meta_records,
    read_meta,
    resolve_squares_dirs,
    train as train_from_config,
)
from experiments.sequence_eval import sequence_move_accuracy

VALID_LOSSES: tuple[str, ...] = ("ce", "label_smoothing", "focal", "weighted_ce")


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Đọc và kiểm tra các tùy chọn mô hình/huấn luyện trong file YAML."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected YAML mapping in {path}")

    model_cfg = cfg.get("model") or {}
    train_cfg = cfg.get("train") or {}
    if not isinstance(model_cfg, Mapping) or not isinstance(train_cfg, Mapping):
        raise ValueError(f"'model' and 'train' sections must be mappings in {path}")

    backbone = str(model_cfg.get("backbone", "small_cnn"))
    activation = str(model_cfg.get("activation", "relu"))
    freeze = str(model_cfg.get("freeze", "none"))
    freeze_n = int(model_cfg.get("freeze_n", 0))
    loss = str(train_cfg.get("loss", "ce"))

    if backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone {backbone!r} in {path}. Choose from {BACKBONES}")
    if activation not in ACTIVATIONS:
        raise ValueError(
            f"Unknown activation {activation!r} in {path}. Choose from {sorted(ACTIVATIONS)}"
        )
    if freeze not in FREEZE_POLICIES:
        raise ValueError(f"Unknown freeze {freeze!r} in {path}. Choose from {FREEZE_POLICIES}")
    if freeze_n < 0:
        raise ValueError(f"freeze_n must be >= 0 in {path}, got {freeze_n}")
    if loss not in VALID_LOSSES:
        raise ValueError(f"Unknown loss {loss!r} in {path}. Choose from {VALID_LOSSES}")

    return cfg


def extract_eval_conditions(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Trích các điều kiện dữ liệu, chia tập, kích thước ảnh và seed để đối chiếu giữa các lần chạy."""
    data_cfg = cfg.get("data") or {}
    dataset_paths = [str(p) for p in resolve_squares_dirs(data_cfg)]

    split_ratios = data_cfg.get("split_ratios")
    return {
        "dataset_paths": dataset_paths,
        "split_ratios": [float(x) for x in split_ratios] if split_ratios is not None else None,
        "val_split": str(data_cfg.get("val_split", "val")),
        "tile_size": int(data_cfg.get("tile_size", 64)),
        "board_size": int(data_cfg.get("board_size", 512)),
        "seed": int(cfg.get("seed", 42)),
    }


def validate_consistent_conditions(
    configs: Sequence[tuple[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Đảm bảo mọi cấu hình dùng chung đường dẫn dữ liệu, chia tập, kích thước ảnh và seed."""
    if not configs:
        raise ValueError("At least one experiment config is required")

    ref_name, ref_cfg = configs[0]
    ref_cond = extract_eval_conditions(ref_cfg)
    for name, cfg in configs[1:]:
        cond = extract_eval_conditions(cfg)
        mismatches = [
            f"{key}: expected {ref_cond[key]!r} (from {ref_name}), got {cond[key]!r}"
            for key in ref_cond
            if cond[key] != ref_cond[key]
        ]
        if mismatches:
            raise ValueError(
                f"Inconsistent evaluation conditions in {name!r}: " + "; ".join(mismatches)
            )
    return ref_cond


def _compute_overall_accuracy(metrics: Mapping[str, Any]) -> float:
    for key in ("overall_accuracy", "accuracy", "val_accuracy"):
        if key in metrics and metrics[key] is not None:
            return float(metrics[key])
    cm = metrics.get("confusion_matrix")
    if isinstance(cm, list) and cm:
        total = sum(sum(int(v) for v in row) for row in cm)
        correct = sum(int(cm[i][i]) for i in range(min(len(cm), len(cm[0]))))
        return float(correct / total) if total > 0 else 0.0
    class_acc = metrics.get("class_accuracy") or []
    return float(sum(class_acc) / len(class_acc)) if class_acc else 0.0


def _check_sequence_metadata(dataset_paths: Sequence[str], val_split: str) -> str:
    """Kiểm tra metadata chuỗi khung (game_id, move_index, fen); trả thông báo nếu thiếu."""
    required = ("game_id", "move_index", "fen")
    for raw_dir in dataset_paths:
        meta_path = Path(raw_dir) / f"meta_{val_split}.json"
        records = extract_meta_records(read_meta(meta_path))
        if records and all(all(k in rec for k in required) for rec in records):
            return "Sequence metadata present; sequence move decoding requires per-frame logits"
    return (
        f"Skipped sequence move accuracy: missing required metadata {required} "
        f"in meta_{val_split}.json"
    )


def _load_model_from_checkpoint(checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    """Nạp SquareNet từ file checkpoint model.pt ({state_dict, model_config})."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(ckpt, Mapping) or "state_dict" not in ckpt or "model_config" not in ckpt:
        raise ValueError(f"Invalid checkpoint format in {checkpoint_path}")
    model = build_model(ckpt["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model


def _predict_split(
    model: torch.nn.Module,
    dataset_paths: Sequence[str],
    split: str,
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Chạy suy luận softmax trên toàn bộ ô của một split; trả None nếu thiếu dữ liệu split."""
    probs_parts: list[np.ndarray] = []
    targets_parts: list[np.ndarray] = []
    records_all: list[dict[str, Any]] = []
    images_all: list[dict[str, Any]] = []
    square_offset = 0
    found = False

    model.eval()
    for raw_dir in dataset_paths:
        base = Path(raw_dir)
        x_path = base / f"x_{split}.npy"
        y_path = base / f"y_{split}.npy"
        if not (x_path.is_file() and y_path.is_file()):
            continue
        ds = SquareMemmapDataset(base, split, augment=False)
        if len(ds) == 0:
            continue
        found = True

        loader = DataLoader(ds, batch_size=max(1, batch_size), shuffle=False, num_workers=0)
        with torch.no_grad():
            for xb, yb in loader:
                logits = model(xb.to(device))
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                probs_parts.append(probs)
                targets_parts.append(yb.numpy())

        records_all.extend(extract_meta_records(ds.meta))
        if isinstance(ds.meta, Mapping) and isinstance(ds.meta.get("images"), list):
            for idx, img in enumerate(ds.meta["images"]):
                if isinstance(img, Mapping):
                    entry = dict(img)
                    local_start = int(entry.get("start_index", idx * 64))
                    entry["start_index"] = square_offset + local_start
                    images_all.append(entry)
        square_offset += len(ds)

    if not found:
        return None

    probs_flat = np.concatenate(probs_parts, axis=0) if probs_parts else np.empty((0, 3), dtype=np.float32)
    targets = np.concatenate(targets_parts, axis=0) if targets_parts else np.empty(0, dtype=np.int64)
    return probs_flat, targets, records_all, images_all


def _compute_split_square_metrics(
    probs_flat: np.ndarray,
    targets: np.ndarray,
    records: Sequence[Mapping[str, Any]],
    num_classes: int = 3,
) -> tuple[list[float], dict[str, float]]:
    """Tính class_accuracy và per_square_error từ xác suất dự đoán và nhãn thật."""
    preds = probs_flat.argmax(axis=1) if len(probs_flat) > 0 else np.empty(0, dtype=np.int64)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(targets, preds):
        cm[int(t), int(p)] += 1
    class_acc = [
        float(cm[c, c] / cm[c].sum()) if cm[c].sum() > 0 else 0.0 for c in range(num_classes)
    ]

    per_square_error: dict[str, float] = {}
    if records and len(preds) > 0:
        sq_err = np.zeros(64, dtype=int)
        sq_cnt = np.zeros(64, dtype=int)
        for rec, t, p in zip(records, targets, preds):
            if "square" not in rec:
                continue
            sq = int(rec["square"])
            sq_cnt[sq] += 1
            sq_err[sq] += int(t != p)
        per_square_error = {
            _square_name(sq): float(sq_err[sq] / sq_cnt[sq])
            for sq in range(64)
            if sq_cnt[sq] > 0
        }
    return class_acc, per_square_error


def _evaluate_sequence_split(
    probs_flat: np.ndarray,
    images: Sequence[Mapping[str, Any]],
    split: str,
) -> tuple[dict[str, float | int] | None, str | None]:
    """Đánh giá sequence_move_accuracy cho một split; trả (None, reason) nếu thiếu metadata."""
    if not images:
        return None, f"Skipped sequence move accuracy on {split}: missing 'images' in meta_{split}.json"

    missing: list[str] = []
    if not all(isinstance(img.get("fen"), str) and img["fen"].strip() for img in images):
        missing.append("fen")
    if not all(
        img.get("move_index") is not None and not isinstance(img.get("move_index"), bool)
        for img in images
    ):
        missing.append("move_index")
    if not all(img.get("game_id") is not None for img in images):
        missing.append("game_id")
    if missing:
        return (
            None,
            f"Skipped sequence move accuracy on {split}: missing {', '.join(missing)} in meta_{split}.json",
        )

    n_images = len(images)
    probs_3d = np.empty((n_images, 64, 3), dtype=np.float64)
    for i, img in enumerate(images):
        start = int(img.get("start_index", i * 64))
        end = start + 64
        if start < 0 or end > len(probs_flat):
            return (
                None,
                f"Skipped sequence move accuracy on {split}: square slice [{start}:{end}] out of range ({len(probs_flat)})",
            )
        probs_3d[i] = probs_flat[start:end]

    return sequence_move_accuracy(probs_3d, images), None


def run_experiment(
    config_path: str | Path,
    *,
    train_fn: Callable[[str | Path], Mapping[str, Any]] | None = None,
    out_dir: str | Path | None = None,
    write_metrics: bool = True,
    eval_only: bool = False,
) -> dict[str, Any]:
    """Chạy một cấu hình thí nghiệm qua chessvision.train và ghi metrics.json riêng cho lần chạy."""
    path = Path(config_path)
    cfg = load_config(path)
    conditions = extract_eval_conditions(cfg)
    config_name = str(cfg.get("name", path.stem))

    model_cfg = dict(cfg.get("model") or {})
    train_cfg = dict(cfg.get("train") or {})
    resolved_out_dir = Path(out_dir) if out_dir is not None else Path(
        train_cfg.get("out_dir", f"runs/{config_name}")
    )
    checkpoint_path = resolved_out_dir / "model.pt"
    metrics_path = resolved_out_dir / "metrics.json"

    if eval_only:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found for --eval-only: {checkpoint_path}")
        if not metrics_path.is_file():
            raise FileNotFoundError(f"Existing metrics.json not found for --eval-only: {metrics_path}")
        loaded_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if not isinstance(loaded_metrics, Mapping):
            raise ValueError(f"Expected JSON object in {metrics_path}")
        raw_metrics = dict(loaded_metrics)
    else:
        runner = train_fn or train_from_config
        raw_metrics = dict(runner(path))

    val_split = str(raw_metrics.get("config", {}).get("data", {}).get("val_split", conditions["val_split"]))
    batch_size = int(train_cfg.get("batch_size", 128))
    device_cfg = str(cfg.get("device", "auto"))
    device = torch.device("cuda" if device_cfg == "auto" and torch.cuda.is_available() else ("cpu" if device_cfg == "auto" else device_cfg))

    seq_val: dict[str, float | int] | None = None
    seq_val_reason: str | None = None
    seq_test: dict[str, float | int] | None = None
    seq_test_reason: str | None = None
    test_class_accuracy: list[float] | None = None
    test_per_square_error: dict[str, float] | None = None

    if checkpoint_path.is_file():
        eval_model = _load_model_from_checkpoint(checkpoint_path, device)
        val_pred = _predict_split(
            eval_model, conditions["dataset_paths"], val_split, batch_size=batch_size, device=device
        )
        if val_pred is None:
            searched_val = ", ".join(
                str(Path(d) / f"x_{val_split}.npy") for d in conditions["dataset_paths"]
            )
            seq_val_reason = (
                f"Skipped sequence move accuracy on {val_split}: missing x_{val_split}.npy "
                f"(searched: {searched_val})"
            )
        else:
            seq_val, seq_val_reason = _evaluate_sequence_split(val_pred[0], val_pred[3], val_split)

        test_pred = _predict_split(
            eval_model, conditions["dataset_paths"], "test", batch_size=batch_size, device=device
        )
        if test_pred is None:
            searched_test = ", ".join(
                str(Path(d) / "x_test.npy") for d in conditions["dataset_paths"]
            )
            seq_test_reason = (
                f"Skipped sequence move accuracy on test: missing x_test.npy "
                f"(searched: {searched_test})"
            )
        else:
            test_probs, test_targets, test_records, test_images = test_pred
            test_class_accuracy, test_per_square_error = _compute_split_square_metrics(
                test_probs, test_targets, test_records
            )
            seq_test, seq_test_reason = _evaluate_sequence_split(test_probs, test_images, "test")
    else:
        missing_ckpt_msg = f"Skipped sequence move accuracy: checkpoint not found at {checkpoint_path}"
        seq_val_reason = missing_ckpt_msg
        seq_test_reason = missing_ckpt_msg

    if eval_only:
        metrics: dict[str, Any] = {
            **raw_metrics,
            "test_class_accuracy": test_class_accuracy,
            "test_per_square_error": test_per_square_error,
            "sequence_move_accuracy_val": seq_val,
            "sequence_move_accuracy_val_reason": seq_val_reason,
            "sequence_move_accuracy_test": seq_test,
            "sequence_move_accuracy_test_reason": seq_test_reason,
            "sequence_move_accuracy": seq_val if seq_val is not None else raw_metrics.get("sequence_move_accuracy"),
            "sequence_move_note": (
                seq_val_reason if seq_val_reason is not None else "Computed sequence_move_accuracy_val"
            ),
        }
    else:
        metrics = {
            **raw_metrics,
            "config_name": str(raw_metrics.get("config_name", config_name)),
            "config_path": str(path),
            "seed": int(raw_metrics.get("seed", conditions["seed"])),
            "overall_accuracy": _compute_overall_accuracy(raw_metrics),
            "class_accuracy": [float(v) for v in raw_metrics.get("class_accuracy", [0.0, 0.0, 0.0])],
            "confusion_matrix": raw_metrics.get("confusion_matrix", [[0, 0, 0], [0, 0, 0], [0, 0, 0]]),
            "per_square_error": dict(raw_metrics.get("per_square_error", {})),
            "test_class_accuracy": test_class_accuracy,
            "test_per_square_error": test_per_square_error,
            "ms_per_square": float(raw_metrics.get("ms_per_square", 0.0)),
            "num_params": int(raw_metrics.get("num_params", 0)),
            "trainable_params": int(raw_metrics.get("trainable_params", 0)),
            "eval_conditions": conditions,
            "config": raw_metrics.get(
                "config",
                {
                    "name": config_name,
                    "seed": conditions["seed"],
                    "data": dict(cfg.get("data") or {}),
                    "model": {
                        "backbone": str(model_cfg.get("backbone", "small_cnn")),
                        "activation": str(model_cfg.get("activation", "relu")),
                        "freeze": str(model_cfg.get("freeze", "none")),
                        "freeze_n": int(model_cfg.get("freeze_n", 0)),
                        "init_from": model_cfg.get("init_from"),
                    },
                    "train": {
                        **train_cfg,
                        "loss": str(train_cfg.get("loss", "ce")),
                        "out_dir": str(resolved_out_dir),
                    },
                },
            ),
            "sequence_move_accuracy_val": seq_val,
            "sequence_move_accuracy_val_reason": seq_val_reason,
            "sequence_move_accuracy_test": seq_test,
            "sequence_move_accuracy_test_reason": seq_test_reason,
            "sequence_move_accuracy": seq_val if seq_val is not None else raw_metrics.get("sequence_move_accuracy"),
            "sequence_move_note": (
                _check_sequence_metadata(conditions["dataset_paths"], val_split)
                if not checkpoint_path.is_file()
                else (seq_val_reason if seq_val_reason is not None else "Computed sequence_move_accuracy_val")
            ),
        }

    if write_metrics:
        resolved_out_dir.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def run_experiments(
    config_paths: Sequence[str | Path],
    *,
    train_fn: Callable[[str | Path], Mapping[str, Any]] | None = None,
    write_metrics: bool = True,
    eval_only: bool = False,
) -> list[dict[str, Any]]:
    """Kiểm tra điều kiện nhất quán rồi chạy lần lượt danh sách cấu hình YAML."""
    loaded = [(str(p), load_config(p)) for p in config_paths]
    validate_consistent_conditions(loaded)
    return [
        run_experiment(p, train_fn=train_fn, write_metrics=write_metrics, eval_only=eval_only)
        for p in config_paths
    ]


def format_results_table(results: Sequence[Mapping[str, Any]]) -> str:
    """Định dạng danh sách metrics thành bảng Markdown ngắn gọn."""
    header = "| config | backbone | act | loss | freeze | acc | E/W/B | ms/sq | params | seed |"
    sep = "| --- | --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: |"
    rows = [header, sep]
    for item in results:
        cfg = item.get("config") or {}
        model = cfg.get("model") or {}
        train_sec = cfg.get("train") or {}
        ca = list(item.get("class_accuracy") or [0.0, 0.0, 0.0])
        while len(ca) < 3:
            ca.append(0.0)
        rows.append(
            f"| {item.get('config_name', 'unknown')} "
            f"| {model.get('backbone', '-')} "
            f"| {model.get('activation', '-')} "
            f"| {train_sec.get('loss', '-')} "
            f"| {model.get('freeze', '-')} "
            f"| {_compute_overall_accuracy(item):.4f} "
            f"| {float(ca[0]):.3f}/{float(ca[1]):.3f}/{float(ca[2]):.3f} "
            f"| {float(item.get('ms_per_square', 0.0)):.3f} "
            f"| {int(item.get('num_params', 0))} "
            f"| {int(item.get('seed', 0))} |"
        )
    return "\n".join(rows)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ChessVision YAML experiments")
    parser.add_argument(
        "--config",
        action="extend",
        nargs="+",
        required=True,
        help="One or more YAML experiment config paths",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Optional output directory override (only valid for a single config)",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training, load runs/<name>/model.pt, and merge eval metrics into existing metrics.json",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> list[dict[str, Any]]:
    args = parse_args(argv)
    if args.out_dir is not None and len(args.config) > 1:
        raise ValueError("--out-dir can only be used with a single --config")
    if len(args.config) == 1:
        results = [run_experiment(args.config[0], out_dir=args.out_dir, eval_only=args.eval_only)]
    else:
        results = run_experiments(args.config, eval_only=args.eval_only)
    print(format_results_table(results))
    return results


if __name__ == "__main__":
    main()
