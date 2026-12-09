from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import yaml

from tools.data_and_train import _build_loss, _build_model


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Đọc và kiểm tra tối thiểu file cấu hình YAML thí nghiệm."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return cfg


def dry_run_config(config_path: str | Path) -> dict[str, Any]:
    """Kiểm tra cấu hình, khởi tạo mô hình + loss trên CPU và đo suy luận mẫu (không train GPU)."""
    path = Path(config_path)
    cfg = load_config(path)
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)

    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("train", {})
    device = torch.device("cpu")

    model = _build_model(model_cfg).to(device)
    _build_loss(train_cfg, device)

    num_params = int(sum(p.numel() for p in model.parameters()))
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    model.eval()
    dummy = torch.zeros((1, 3, 64, 64), dtype=torch.float32, device=device)
    t0 = time.perf_counter()
    with torch.no_grad():
        _ = model(dummy)
    ms_per_square = (time.perf_counter() - t0) * 1000.0

    return {
        "config_name": str(cfg.get("name", path.stem)),
        "config_path": str(path),
        "seed": seed,
        "device": "cpu",
        "dry_run": True,
        "backbone": str(model_cfg.get("backbone", "small_cnn")),
        "activation": str(model_cfg.get("activation", "relu")),
        "freeze": str(model_cfg.get("freeze", "none")),
        "loss": str(train_cfg.get("loss", "ce")),
        "epochs": int(train_cfg.get("epochs", 20)),
        "batch_size": int(train_cfg.get("batch_size", 128)),
        "lr": float(train_cfg.get("lr", 1e-3)),
        "num_params": num_params,
        "trainable_params": trainable_params,
        "ms_per_square": float(ms_per_square),
        "class_accuracy": [0.0, 0.0, 0.0],
        "confusion_matrix": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        "per_square_error": {},
    }


def run_experiment(
    config_path: str | Path,
    *,
    dry_run: bool = True,
    execute_fn: Callable[[str | Path], dict[str, Any]] | None = None,
    save_metrics: bool = False,
) -> dict[str, Any]:
    """Chạy một cấu hình thí nghiệm; mặc định dry_run=True để không huấn luyện GPU."""
    path = Path(config_path)
    if dry_run:
        metrics = dry_run_config(path)
    else:
        if execute_fn is None:
            from tools.data_and_train import train

            execute_fn = train
        metrics = dict(execute_fn(path))
        metrics.setdefault("dry_run", False)

    if save_metrics:
        cfg = load_config(path)
        out_dir = Path(cfg.get("train", {}).get("out_dir", f"runs/{metrics['config_name']}"))
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def run_experiments(
    config_paths: Sequence[str | Path],
    *,
    dry_run: bool = True,
    execute_fn: Callable[[str | Path], dict[str, Any]] | None = None,
    save_metrics: bool = False,
) -> list[dict[str, Any]]:
    """Chạy lần lượt nhiều file cấu hình YAML và trả về danh sách kết quả."""
    return [
        run_experiment(p, dry_run=dry_run, execute_fn=execute_fn, save_metrics=save_metrics)
        for p in config_paths
    ]


def load_metrics(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Đọc các file metrics.json (trực tiếp hoặc trong thư mục run)."""
    results: list[dict[str, Any]] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            for mf in sorted(p.rglob("metrics.json")):
                results.append(json.loads(mf.read_text(encoding="utf-8")))
        elif p.is_file():
            results.append(json.loads(p.read_text(encoding="utf-8")))
        else:
            raise FileNotFoundError(f"Metrics path not found: {p}")
    return results


def compare_experiments(results: Sequence[dict[str, Any]]) -> str:
    """Gộp danh sách kết quả thí nghiệm thành bảng Markdown so sánh."""
    header = "| config | seed | mean_acc | empty | white | black | ms/sq | params | mode |"
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
    if not results:
        return f"{header}\n{sep}"

    def _mean_acc(item: dict[str, Any]) -> float:
        acc = item.get("class_accuracy") or []
        return float(sum(acc) / len(acc)) if acc else 0.0

    ordered = sorted(results, key=_mean_acc, reverse=True)
    rows = [header, sep]
    for item in ordered:
        acc = list(item.get("class_accuracy") or [0.0, 0.0, 0.0])
        while len(acc) < 3:
            acc.append(0.0)
        mean_acc = _mean_acc(item)
        mode = "dry_run" if item.get("dry_run") else "train"
        rows.append(
            f"| {item.get('config_name', 'unknown')} "
            f"| {int(item.get('seed', 0))} "
            f"| {mean_acc:.4f} "
            f"| {float(acc[0]):.4f} "
            f"| {float(acc[1]):.4f} "
            f"| {float(acc[2]):.4f} "
            f"| {float(item.get('ms_per_square', 0.0)):.3f} "
            f"| {int(item.get('num_params', 0))} "
            f"| {mode} |"
        )
    return "\n".join(rows)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="ChessVision experiment runner and comparator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run multiple YAML configs (dry-run by default)")
    p_run.add_argument("--configs", nargs="+", required=True, help="YAML config paths")
    p_run.add_argument("--no-dry-run", action="store_true", help="Execute actual training")
    p_run.add_argument("--save-metrics", action="store_true", help="Write metrics.json to out_dir")

    p_cmp = sub.add_parser("compare", help="Compare metrics.json files or run directories")
    p_cmp.add_argument("--inputs", nargs="+", required=True, help="metrics.json files or directories")

    args = parser.parse_args()
    if args.cmd == "run":
        results = run_experiments(
            args.configs,
            dry_run=not args.no_dry_run,
            save_metrics=args.save_metrics,
        )
        print(compare_experiments(results))
    elif args.cmd == "compare":
        print(compare_experiments(load_metrics(args.inputs)))


if __name__ == "__main__":
    _cli()
