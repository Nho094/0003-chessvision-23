"""Gộp các file metrics.json, kiểm tra điều kiện đánh giá nhất quán và xuất báo cáo Markdown."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from chessvision.train import resolve_squares_dirs

COMPARISON_DIMENSIONS: tuple[str, ...] = ("backbone", "activation", "loss", "freeze")
CLASS_LABELS: tuple[str, str, str] = ("Empty", "White", "Black")
DEFAULT_BASELINE_NAME = "default"
CSV_COLUMNS: tuple[str, ...] = (
    "config_name",
    "backbone",
    "activation",
    "loss",
    "freeze",
    "overall_accuracy",
    "delta_overall_accuracy",
    "class_accuracy_empty",
    "class_accuracy_white",
    "class_accuracy_black",
    "mean_square_error",
    "worst_square",
    "ms_per_square",
    "delta_ms_per_square",
    "num_params",
    "trainable_params",
    "seed",
    "best_epoch",
    "sequence_move_accuracy_val",
    "delta_sequence_move_accuracy_val",
    "sequence_move_accuracy_test",
)


def discover_metrics_paths(inputs: Sequence[str | Path]) -> list[Path]:
    """Tìm danh sách file metrics.json từ file lẻ, thư mục run, hoặc thư mục cha (vd: runs/)."""
    found: list[Path] = []
    seen: set[Path] = set()

    for raw in inputs:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"Path not found: {path}")

        candidates: list[Path]
        if path.is_file():
            candidates = [path]
        elif (path / "metrics.json").is_file():
            candidates = [path / "metrics.json"]
        else:
            candidates = sorted(p for p in path.rglob("metrics.json") if p.is_file())

        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(candidate)

    if not found:
        raise FileNotFoundError(f"No metrics.json files found in: {[str(p) for p in inputs]}")
    return found


def load_run_metrics(inputs: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Đọc các file metrics.json và gắn thêm đường dẫn nguồn để truy vết."""
    paths = discover_metrics_paths(inputs)
    runs: list[dict[str, Any]] = []
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {path}")
        record = dict(data)
        record.setdefault("config_name", path.parent.name or path.stem)
        record["_metrics_path"] = str(path)
        runs.append(record)
    return runs


def extract_run_conditions(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Trích điều kiện dữ liệu, chia tập, kích thước ảnh và seed từ metrics.json."""
    eval_cond = metrics.get("eval_conditions")
    cfg = metrics.get("config") or {}
    data_cfg = cfg.get("data") or {}

    if isinstance(eval_cond, Mapping):
        raw_paths = eval_cond.get("dataset_paths") or []
        dataset_paths = [str(Path(p)) for p in raw_paths]
        split_ratios = eval_cond.get("split_ratios")
        val_split = str(eval_cond.get("val_split", data_cfg.get("val_split", "val")))
        tile_size = int(eval_cond.get("tile_size", data_cfg.get("tile_size", 64)))
        board_size = int(eval_cond.get("board_size", data_cfg.get("board_size", 512)))
        seed = int(eval_cond.get("seed", metrics.get("seed", cfg.get("seed", 42))))
    else:
        dataset_paths = [str(p) for p in resolve_squares_dirs(data_cfg)]
        split_ratios = data_cfg.get("split_ratios")
        val_split = str(data_cfg.get("val_split", "val"))
        tile_size = int(data_cfg.get("tile_size", 64))
        board_size = int(data_cfg.get("board_size", 512))
        seed = int(metrics.get("seed", cfg.get("seed", 42)))

    return {
        "dataset_paths": dataset_paths,
        "split_ratios": [float(x) for x in split_ratios] if split_ratios is not None else None,
        "val_split": val_split,
        "tile_size": tile_size,
        "board_size": board_size,
        "seed": seed,
    }


def validate_comparable_runs(
    runs: Sequence[Mapping[str, Any]],
    *,
    allow_different_seeds: bool = False,
    allow_different_datasets: bool = False,
) -> dict[str, Any]:
    """Kiểm tra mọi lần chạy dùng chung tập dữ liệu, chia tập và điều kiện đánh giá."""
    if not runs:
        raise ValueError("At least one run is required for comparison")

    ref_name = str(runs[0].get("config_name", "run_0"))
    ref_cond = extract_run_conditions(runs[0])
    ignored_keys: set[str] = set()
    if allow_different_seeds:
        ignored_keys.add("seed")
    if allow_different_datasets:
        ignored_keys.add("dataset_paths")
    check_keys = [k for k in ref_cond if k not in ignored_keys]

    for idx, run in enumerate(runs[1:], start=1):
        name = str(run.get("config_name", f"run_{idx}"))
        cond = extract_run_conditions(run)
        mismatched_keys = [key for key in check_keys if cond[key] != ref_cond[key]]
        if mismatched_keys:
            mismatches = [
                f"{key}: expected {ref_cond[key]!r} (from {ref_name}), got {cond[key]!r}"
                for key in mismatched_keys
            ]
            hint = (
                " (pass --allow-different-datasets to compare runs from different datasets)"
                if "dataset_paths" in mismatched_keys
                else ""
            )
            raise ValueError(
                f"Inconsistent evaluation conditions in {name!r}: " + "; ".join(mismatches) + hint
            )
    return ref_cond


def extract_dataset_label(metrics: Mapping[str, Any]) -> str:
    """Lấy tên thư mục cuối của dataset (vd: et0, et04) để hiển thị gọn."""
    paths = extract_run_conditions(metrics)["dataset_paths"]
    names = [Path(p).name or str(p) for p in paths if str(p)]
    return ", ".join(names) if names else "-"


def extract_dimensions(metrics: Mapping[str, Any]) -> dict[str, str]:
    """Lấy 4 chiều so sánh: backbone, activation, loss, freeze."""
    cfg = metrics.get("config") or {}
    model = cfg.get("model") or {}
    train_sec = cfg.get("train") or {}

    freeze = str(model.get("freeze", "none"))
    freeze_n = int(model.get("freeze_n", 0) or 0)
    freeze_label = f"{freeze}({freeze_n})" if freeze == "first_n_blocks" and freeze_n > 0 else freeze

    return {
        "backbone": str(model.get("backbone", "unknown")),
        "activation": str(model.get("activation", "unknown")),
        "loss": str(train_sec.get("loss", "unknown")),
        "freeze": freeze_label,
    }


def compute_overall_accuracy(metrics: Mapping[str, Any]) -> float:
    """Tính độ chính xác tổng thể từ overall_accuracy, confusion_matrix hoặc class_accuracy."""
    if metrics.get("overall_accuracy") is not None:
        return float(metrics["overall_accuracy"])
    cm = metrics.get("confusion_matrix")
    if isinstance(cm, list) and cm:
        total = sum(sum(int(v) for v in row) for row in cm)
        correct = sum(int(cm[i][i]) for i in range(min(len(cm), len(cm[0]))))
        return float(correct / total) if total > 0 else 0.0
    ca = metrics.get("class_accuracy") or []
    return float(sum(float(v) for v in ca) / len(ca)) if ca else 0.0


def summarize_per_square_error(per_square_error: Mapping[str, Any] | None) -> tuple[float, str]:
    """Trả về (lỗi trung bình theo ô, ô có lỗi cao nhất) để tóm tắt ngắn gọn."""
    if not per_square_error:
        return 0.0, "-"
    items = [(str(k), float(v)) for k, v in per_square_error.items()]
    mean_err = sum(v for _, v in items) / len(items)
    worst_sq, worst_val = max(items, key=lambda kv: kv[1])
    return mean_err, f"{worst_sq} ({worst_val:.3f})"


def _raw_seq_entry(metrics: Mapping[str, Any], split: str) -> Any:
    if split == "val":
        val = metrics.get("sequence_move_accuracy_val")
        if val is None:
            val = metrics.get("sequence_move_accuracy")
        return val
    if split == "test":
        return metrics.get("sequence_move_accuracy_test")
    raise ValueError(f"Unsupported split: {split!r}")


def extract_seq_move_accuracy(metrics: Mapping[str, Any], split: str) -> float | None:
    """Lấy sequence_move_accuracy cho split ('val' hoặc 'test'); hỗ trợ cả số thực lẫn dict."""
    val = _raw_seq_entry(metrics, split)
    if isinstance(val, Mapping):
        val = val.get("move_accuracy")
    return float(val) if val is not None else None


def extract_seq_stats(metrics: Mapping[str, Any], split: str) -> tuple[int, int] | None:
    """Lấy (pairs, skipped) từ dict sequence_move_accuracy của split; trả None nếu không có."""
    val = _raw_seq_entry(metrics, split)
    if isinstance(val, Mapping) and ("pairs" in val or "skipped" in val):
        return int(val.get("pairs", 0)), int(val.get("skipped", 0))
    return None


def find_baseline_run(
    runs: Sequence[Mapping[str, Any]],
    baseline_name: str = DEFAULT_BASELINE_NAME,
) -> Mapping[str, Any] | None:
    """Tìm lần chạy baseline theo config_name (mặc định 'default')."""
    for run in runs:
        if str(run.get("config_name", "")) == baseline_name:
            return run
    return None


def select_best_config_by_val_seq(
    runs: Sequence[Mapping[str, Any]],
) -> tuple[str, float] | None:
    """Chọn config tốt nhất theo sequence_move_accuracy trên tập val."""
    candidates: list[tuple[float, float, float, str]] = []
    for run in runs:
        seq_val = extract_seq_move_accuracy(run, "val")
        if seq_val is None:
            continue
        candidates.append(
            (
                seq_val,
                compute_overall_accuracy(run),
                -float(run.get("ms_per_square", 0.0)),
                str(run.get("config_name", "unknown")),
            )
        )
    if not candidates:
        return None
    best = max(candidates)
    return best[3], best[0]


def build_summary_rows(
    runs: Sequence[Mapping[str, Any]],
    *,
    baseline_name: str = DEFAULT_BASELINE_NAME,
    default_seed: int = 42,
) -> list[dict[str, Any]]:
    """Tổng hợp từng dòng cho bảng so sánh và xuất CSV, kèm độ lệch so với baseline."""
    sorted_runs = sorted(
        runs,
        key=lambda r: (-compute_overall_accuracy(r), float(r.get("ms_per_square", 0.0))),
    )
    baseline = find_baseline_run(sorted_runs, baseline_name)
    base_acc = compute_overall_accuracy(baseline) if baseline is not None else None
    base_seq_val = extract_seq_move_accuracy(baseline, "val") if baseline is not None else None
    base_ms = float(baseline.get("ms_per_square", 0.0)) if baseline is not None else None

    rows: list[dict[str, Any]] = []
    for run in sorted_runs:
        dims = extract_dimensions(run)
        acc = compute_overall_accuracy(run)
        ca = [float(v) for v in (run.get("class_accuracy") or [0.0, 0.0, 0.0])]
        while len(ca) < 3:
            ca.append(0.0)
        mean_sq_err, worst_sq = summarize_per_square_error(run.get("per_square_error"))
        ms_sq = float(run.get("ms_per_square", 0.0))
        num_params = int(run.get("num_params", 0))
        trainable_params = int(run.get("trainable_params", num_params))
        seq_val = extract_seq_move_accuracy(run, "val")
        seq_test = extract_seq_move_accuracy(run, "test")
        raw_best_epoch = run.get("best_epoch")
        best_epoch = int(raw_best_epoch) if raw_best_epoch is not None else None

        rows.append(
            {
                "config_name": str(run.get("config_name", "unknown")),
                "dataset": extract_dataset_label(run),
                "backbone": dims["backbone"],
                "activation": dims["activation"],
                "loss": dims["loss"],
                "freeze": dims["freeze"],
                "overall_accuracy": acc,
                "delta_overall_accuracy": (acc - base_acc) if base_acc is not None else None,
                "class_accuracy_empty": ca[0],
                "class_accuracy_white": ca[1],
                "class_accuracy_black": ca[2],
                "mean_square_error": mean_sq_err,
                "worst_square": worst_sq,
                "ms_per_square": ms_sq,
                "delta_ms_per_square": (ms_sq - base_ms) if base_ms is not None else None,
                "num_params": num_params,
                "trainable_params": trainable_params,
                "seed": int(run.get("seed", default_seed)),
                "best_epoch": best_epoch,
                "sequence_move_accuracy_val": seq_val,
                "delta_sequence_move_accuracy_val": (
                    (seq_val - base_seq_val)
                    if (seq_val is not None and base_seq_val is not None)
                    else None
                ),
                "sequence_move_accuracy_test": seq_test,
            }
        )
    return rows


def _fmt_opt_float(value: float | None, fmt: str) -> str:
    return format(value, fmt) if value is not None else "-"


def group_runs_by_dimension(
    runs: Sequence[Mapping[str, Any]],
    dimension: str,
) -> dict[str, list[dict[str, Any]]]:
    """Nhóm các lần chạy theo một chiều cấu hình (backbone/activation/loss/freeze)."""
    if dimension not in COMPARISON_DIMENSIONS:
        raise ValueError(
            f"Unknown comparison dimension {dimension!r}. Choose from {COMPARISON_DIMENSIONS}"
        )
    grouped: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        key = extract_dimensions(run)[dimension]
        grouped.setdefault(key, []).append(dict(run))
    return grouped


def compare_by_dimension(
    runs: Sequence[Mapping[str, Any]],
    dimension: str,
) -> list[dict[str, Any]]:
    """Tổng hợp chỉ số theo từng giá trị của một chiều so sánh, sắp xếp theo accuracy giảm dần."""
    grouped = group_runs_by_dimension(runs, dimension)
    rows: list[dict[str, Any]] = []
    for value, group in grouped.items():
        accs = [compute_overall_accuracy(r) for r in group]
        ms_list = [float(r.get("ms_per_square", 0.0)) for r in group]
        params_list = [int(r.get("num_params", 0)) for r in group]
        best_run = max(group, key=compute_overall_accuracy)
        rows.append(
            {
                "value": value,
                "runs": len(group),
                "best_config": str(best_run.get("config_name", "unknown")),
                "best_acc": max(accs),
                "mean_acc": sum(accs) / len(accs),
                "mean_ms_per_square": sum(ms_list) / len(ms_list),
                "mean_params": int(round(sum(params_list) / len(params_list))),
            }
        )
    rows.sort(key=lambda r: (-r["best_acc"], r["mean_ms_per_square"], r["value"]))
    return rows


def _format_confusion_matrix(cm: Sequence[Sequence[Any]]) -> list[str]:
    lines = [
        "| True \\ Pred | Empty | White | Black |",
        "| --- | ---: | ---: | ---: |",
    ]
    for i, label in enumerate(CLASS_LABELS):
        row = list(cm[i]) if i < len(cm) else [0, 0, 0]
        while len(row) < 3:
            row.append(0)
        lines.append(f"| {label} | {int(row[0])} | {int(row[1])} | {int(row[2])} |")
    return lines


def render_csv_report(
    runs: Sequence[Mapping[str, Any]],
    *,
    baseline_name: str = DEFAULT_BASELINE_NAME,
    verify_conditions: bool = True,
    allow_different_seeds: bool = False,
    allow_different_datasets: bool = False,
) -> str:
    """Xuất bảng so sánh thí nghiệm dạng CSV."""
    if not runs:
        raise ValueError("At least one run is required to render CSV")

    conditions = (
        validate_comparable_runs(
            runs,
            allow_different_seeds=allow_different_seeds,
            allow_different_datasets=allow_different_datasets,
        )
        if verify_conditions
        else extract_run_conditions(runs[0])
    )
    rows = build_summary_rows(
        runs,
        baseline_name=baseline_name,
        default_seed=conditions["seed"],
    )
    columns = (
        ["config_name", "dataset", *CSV_COLUMNS[1:]]
        if allow_different_datasets
        else list(CSV_COLUMNS)
    )
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: ("" if row[k] is None else row[k]) for k in columns})
    return buf.getvalue()


def render_markdown_report(
    runs: Sequence[Mapping[str, Any]],
    *,
    group_by: Sequence[str] | None = None,
    verify_conditions: bool = True,
    allow_different_seeds: bool = False,
    allow_different_datasets: bool = False,
    top_error_squares: int = 5,
    baseline_name: str = DEFAULT_BASELINE_NAME,
) -> str:
    """Tạo báo cáo Markdown tổng hợp kết quả, so sánh theo chiều, ma trận nhầm lẫn và lỗi theo ô."""
    if not runs:
        raise ValueError("At least one run is required to render report")

    conditions = (
        validate_comparable_runs(
            runs,
            allow_different_seeds=allow_different_seeds,
            allow_different_datasets=allow_different_datasets,
        )
        if verify_conditions
        else extract_run_conditions(runs[0])
    )

    sorted_runs = sorted(
        runs,
        key=lambda r: (-compute_overall_accuracy(r), float(r.get("ms_per_square", 0.0))),
    )
    summary_rows = build_summary_rows(
        sorted_runs,
        baseline_name=baseline_name,
        default_seed=conditions["seed"],
    )

    lines: list[str] = ["# ChessVision Experiment Comparison", ""]

    # Điều kiện đánh giá chung
    dataset_summary = "varies" if allow_different_datasets else ", ".join(conditions["dataset_paths"])
    lines.extend(
        [
            "## Evaluation Conditions",
            f"- **Dataset**: `{dataset_summary}`",
            f"- **Validation split**: `{conditions['val_split']}`",
            f"- **Split ratios**: `{conditions['split_ratios']}`",
            f"- **Board / Tile size**: `{conditions['board_size']} / {conditions['tile_size']}`",
            f"- **Seed**: `{'varies' if allow_different_seeds else conditions['seed']}`",
            "",
        ]
    )

    # Bảng tổng hợp chính
    dataset_col = " Dataset |" if allow_different_datasets else ""
    dataset_sep = " --- |" if allow_different_datasets else ""
    header = (
        f"| Config |{dataset_col} Backbone | Activation | Loss | Freeze | Overall Acc | Δ Acc | "
        "Empty / White / Black | Mean Sq Err | Worst Sq | ms/sq | Δ ms/sq | "
        "Params | Trainable Params | Seed | Best Epoch | Seq Move Acc (Val) | Δ Seq Val | Seq Move Acc (Test) |"
    )
    sep = (
        f"| --- |{dataset_sep} --- | --- | --- | --- | ---: | ---: | --- | ---: | --- | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )

    lines.append("## Summary")
    if allow_different_datasets:
        lines.append("> Note: Runs use different datasets; metrics may not be directly comparable.")
        lines.append("")
    lines.extend([header, sep])
    for row in summary_rows:
        dataset_cell = f"| {row['dataset']} " if allow_different_datasets else ""
        best_epoch_cell = str(row["best_epoch"]) if row["best_epoch"] is not None else "-"
        lines.append(
            f"| {row['config_name']} "
            f"{dataset_cell}"
            f"| {row['backbone']} "
            f"| {row['activation']} "
            f"| {row['loss']} "
            f"| {row['freeze']} "
            f"| {row['overall_accuracy']:.4f} "
            f"| {_fmt_opt_float(row['delta_overall_accuracy'], '+.4f')} "
            f"| {row['class_accuracy_empty']:.3f} / {row['class_accuracy_white']:.3f} / {row['class_accuracy_black']:.3f} "
            f"| {row['mean_square_error']:.4f} "
            f"| {row['worst_square']} "
            f"| {row['ms_per_square']:.3f} "
            f"| {_fmt_opt_float(row['delta_ms_per_square'], '+.3f')} "
            f"| {row['num_params']} "
            f"| {row['trainable_params']} "
            f"| {row['seed']} "
            f"| {best_epoch_cell} "
            f"| {_fmt_opt_float(row['sequence_move_accuracy_val'], '.4f')} "
            f"| {_fmt_opt_float(row['delta_sequence_move_accuracy_val'], '+.4f')} "
            f"| {_fmt_opt_float(row['sequence_move_accuracy_test'], '.4f')} |"
        )
    best_val = select_best_config_by_val_seq(sorted_runs)
    if best_val is not None:
        lines.append(
            f"\n**Best config (val sequence_move_accuracy)**: `{best_val[0]}` ({best_val[1]:.4f})"
        )
    else:
        lines.append("\n**Best config (val sequence_move_accuracy)**: N/A")

    # Thống kê số cặp và số bước bị bỏ qua của sequence_move_accuracy cho từng lần chạy
    seq_stat_lines: list[str] = []
    for run in sorted_runs:
        parts: list[str] = []
        val_stats = extract_seq_stats(run, "val")
        if val_stats is not None:
            parts.append(f"val: pairs={val_stats[0]}, skipped={val_stats[1]}")
        test_stats = extract_seq_stats(run, "test")
        if test_stats is not None:
            parts.append(f"test: pairs={test_stats[0]}, skipped={test_stats[1]}")
        if parts:
            name = str(run.get("config_name", "unknown"))
            seq_stat_lines.append(f"- `{name}`: " + "; ".join(parts))
    if seq_stat_lines:
        lines.append("")
        lines.append("**Sequence evaluation stats**:")
        lines.extend(seq_stat_lines)
    lines.append("")

    # So sánh theo các chiều có sự thay đổi (hoặc được chỉ định)
    if group_by is not None:
        dims_to_show = list(group_by)
    else:
        dims_to_show = [
            dim
            for dim in COMPARISON_DIMENSIONS
            if len({extract_dimensions(r)[dim] for r in sorted_runs}) > 1
        ]

    for dim in dims_to_show:
        dim_rows = compare_by_dimension(sorted_runs, dim)
        lines.extend(
            [
                f"## Comparison by {dim}",
                f"| {dim} | Runs | Best Config | Best Acc | Mean Acc | Mean ms/sq | Mean Params |",
                "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for dr in dim_rows:
            lines.append(
                f"| {dr['value']} | {dr['runs']} | {dr['best_config']} "
                f"| {dr['best_acc']:.4f} | {dr['mean_acc']:.4f} "
                f"| {dr['mean_ms_per_square']:.3f} | {dr['mean_params']} |"
            )
        lines.append("")

    # Chi tiết ma trận nhầm lẫn và lỗi theo ô của từng lần chạy
    lines.append("## Per-Run Details")
    lines.append("")
    for run in sorted_runs:
        name = str(run.get("config_name", "unknown"))
        lines.append(f"### {name}")
        cm = run.get("confusion_matrix") or [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        lines.extend(_format_confusion_matrix(cm))
        pse = run.get("per_square_error") or {}
        if pse:
            top_items = sorted(
                ((str(k), float(v)) for k, v in pse.items()),
                key=lambda kv: (-kv[1], kv[0]),
            )[:top_error_squares]
            top_str = ", ".join(f"`{sq}`: {err:.3f}" for sq, err in top_items)
            lines.append(f"- **Top per-square errors**: {top_str}")
        else:
            lines.append("- **Top per-square errors**: none")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare ChessVision experiment runs and render a Markdown report"
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        default=["runs"],
        help="Paths to metrics.json files, run directories, or parent runs/ directory",
    )
    parser.add_argument(
        "--group-by",
        nargs="+",
        choices=COMPARISON_DIMENSIONS,
        default=None,
        help="Dimensions to summarize (defaults to all varying dimensions)",
    )
    parser.add_argument(
        "--allow-different-seeds",
        action="store_true",
        help="Allow comparing runs with different seeds",
    )
    parser.add_argument(
        "--allow-different-datasets",
        action="store_true",
        help="Allow comparing runs from different dataset directories",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write the Markdown report",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Optional path to write the comparison table as CSV",
    )
    parser.add_argument(
        "--baseline",
        default=DEFAULT_BASELINE_NAME,
        help=f"Baseline config_name for delta columns (default: {DEFAULT_BASELINE_NAME})",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> str:
    args = parse_args(argv)
    runs = load_run_metrics(args.inputs)
    report = render_markdown_report(
        runs,
        group_by=args.group_by,
        allow_different_seeds=args.allow_different_seeds,
        allow_different_datasets=args.allow_different_datasets,
        baseline_name=args.baseline,
    )
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
    if args.csv:
        csv_text = render_csv_report(
            runs,
            baseline_name=args.baseline,
            allow_different_seeds=args.allow_different_seeds,
            allow_different_datasets=args.allow_different_datasets,
        )
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_path.write_text(csv_text, encoding="utf-8")
    print(report)
    return report


if __name__ == "__main__":
    main()
