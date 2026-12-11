"""Kiểm thử so sánh thí nghiệm và báo cáo Markdown trong experiments/compare.py."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import pytest

from experiments.compare import (
    CSV_COLUMNS,
    build_summary_rows,
    compare_by_dimension,
    discover_metrics_paths,
    extract_dataset_label,
    extract_run_conditions,
    load_run_metrics,
    main,
    render_csv_report,
    render_markdown_report,
    select_best_config_by_val_seq,
    validate_comparable_runs,
)


def _make_metrics(
    name: str,
    *,
    backbone: str = "small_cnn",
    activation: str = "relu",
    loss: str = "ce",
    freeze: str = "none",
    freeze_n: int = 0,
    overall_accuracy: float = 0.90,
    class_accuracy: list[float] | None = None,
    confusion_matrix: list[list[int]] | None = None,
    per_square_error: dict[str, float] | None = None,
    ms_per_square: float = 0.25,
    num_params: int = 12345,
    trainable_params: int | None = None,
    sequence_move_accuracy_val: float | dict[str, Any] | None = None,
    sequence_move_accuracy_test: float | dict[str, Any] | None = None,
    best_epoch: int | None = None,
    seed: int = 42,
    dataset_paths: list[str] | None = None,
    split_ratios: list[float] | None = None,
    val_split: str = "val",
    tile_size: int = 64,
    board_size: int = 512,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "config_name": name,
        "seed": seed,
        "overall_accuracy": overall_accuracy,
        "class_accuracy": class_accuracy or [0.95, 0.88, 0.87],
        "confusion_matrix": confusion_matrix or [[95, 3, 2], [4, 88, 8], [5, 8, 87]],
        "per_square_error": per_square_error or {"a1": 0.02, "e4": 0.15, "h8": 0.05},
        "ms_per_square": ms_per_square,
        "num_params": num_params,
        "trainable_params": num_params if trainable_params is None else trainable_params,
        "eval_conditions": {
            "dataset_paths": dataset_paths or ["data/squares"],
            "split_ratios": split_ratios if split_ratios is not None else [0.7, 0.15, 0.15],
            "val_split": val_split,
            "tile_size": tile_size,
            "board_size": board_size,
            "seed": seed,
        },
        "config": {
            "name": name,
            "seed": seed,
            "data": {
                "squares_dir": (dataset_paths or ["data/squares"])[0],
                "split_ratios": split_ratios if split_ratios is not None else [0.7, 0.15, 0.15],
                "val_split": val_split,
                "tile_size": tile_size,
                "board_size": board_size,
            },
            "model": {
                "backbone": backbone,
                "activation": activation,
                "freeze": freeze,
                "freeze_n": freeze_n,
            },
            "train": {"loss": loss},
        },
    }
    if sequence_move_accuracy_val is not None:
        payload["sequence_move_accuracy_val"] = sequence_move_accuracy_val
        payload["sequence_move_accuracy"] = sequence_move_accuracy_val
    if sequence_move_accuracy_test is not None:
        payload["sequence_move_accuracy_test"] = sequence_move_accuracy_test
    if best_epoch is not None:
        payload["best_epoch"] = best_epoch
    return payload


def _write_run(runs_dir: Path, name: str, payload: dict[str, Any]) -> Path:
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "metrics.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def test_discover_and_load_metrics_from_dir_and_files(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    p1 = _write_run(runs_dir, "run_a", _make_metrics("run_a"))
    _write_run(runs_dir, "run_b", _make_metrics("run_b"))

    discovered = discover_metrics_paths([runs_dir])
    assert len(discovered) == 2

    loaded = load_run_metrics([p1, runs_dir / "run_b"])
    assert [r["config_name"] for r in loaded] == ["run_a", "run_b"]


def test_discover_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_metrics_paths([tmp_path / "missing"])
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        discover_metrics_paths([empty_dir])


@pytest.mark.parametrize(
    ("override",),
    [
        ({"dataset_paths": ["data/other"]},),
        ({"split_ratios": [0.8, 0.1, 0.1]},),
        ({"val_split": "test"},),
        ({"tile_size": 32},),
        ({"board_size": 256},),
        ({"seed": 99},),
    ],
)
def test_validate_comparable_runs_rejects_mismatch(override: dict[str, Any]) -> None:
    r1 = _make_metrics("base")
    r2 = _make_metrics("other", **override)
    with pytest.raises(ValueError, match="Inconsistent evaluation conditions"):
        validate_comparable_runs([r1, r2])


def test_validate_comparable_runs_allows_different_seeds_when_opted_in() -> None:
    r1 = _make_metrics("s42", seed=42)
    r2 = _make_metrics("s7", seed=7)
    cond = validate_comparable_runs([r1, r2], allow_different_seeds=True)
    assert cond["val_split"] == "val"


def test_compare_across_all_four_dimensions() -> None:
    runs = [
        _make_metrics(
            "small_relu_ce_none",
            backbone="small_cnn",
            activation="relu",
            loss="ce",
            freeze="none",
            overall_accuracy=0.88,
            ms_per_square=0.15,
            num_params=20000,
        ),
        _make_metrics(
            "mobile_gelu_focal_first2",
            backbone="mobilenet_v3_small",
            activation="gelu",
            loss="focal",
            freeze="first_n_blocks",
            freeze_n=2,
            overall_accuracy=0.94,
            ms_per_square=0.45,
            num_params=950000,
        ),
    ]

    by_backbone = compare_by_dimension(runs, "backbone")
    assert [r["value"] for r in by_backbone] == ["mobilenet_v3_small", "small_cnn"]

    by_activation = compare_by_dimension(runs, "activation")
    assert [r["value"] for r in by_activation] == ["gelu", "relu"]

    by_loss = compare_by_dimension(runs, "loss")
    assert [r["value"] for r in by_loss] == ["focal", "ce"]

    by_freeze = compare_by_dimension(runs, "freeze")
    assert [r["value"] for r in by_freeze] == ["first_n_blocks(2)", "none"]


def test_render_markdown_report_contains_all_required_sections_and_fields() -> None:
    runs = [
        _make_metrics(
            "cnn_relu",
            backbone="small_cnn",
            activation="relu",
            loss="ce",
            freeze="none",
            overall_accuracy=0.89,
            class_accuracy=[0.96, 0.85, 0.86],
            confusion_matrix=[[96, 2, 2], [5, 85, 10], [4, 10, 86]],
            per_square_error={"a1": 0.01, "d4": 0.12},
            ms_per_square=0.18,
            num_params=15000,
            seed=42,
        ),
        _make_metrics(
            "resnet_silu",
            backbone="resnet18",
            activation="silu",
            loss="label_smoothing",
            freeze="all_but_head",
            overall_accuracy=0.93,
            class_accuracy=[0.98, 0.91, 0.90],
            confusion_matrix=[[98, 1, 1], [3, 91, 6], [4, 6, 90]],
            per_square_error={"a1": 0.005, "e5": 0.08},
            ms_per_square=0.62,
            num_params=11178051,
            seed=42,
        ),
    ]

    report = render_markdown_report(runs)
    for expected in (
        "# ChessVision Experiment Comparison",
        "## Evaluation Conditions",
        "## Summary",
        "## Comparison by backbone",
        "## Comparison by activation",
        "## Comparison by loss",
        "## Comparison by freeze",
        "## Per-Run Details",
        "resnet_silu",
        "cnn_relu",
        "0.9300",
        "0.980 / 0.910 / 0.900",
        "0.620",
        "11178051",
        "42",
        "| True \\ Pred | Empty | White | Black |",
        "`e5`: 0.080",
    ):
        assert expected in report


def test_cli_main_writes_output_file(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _write_run(runs_dir, "exp1", _make_metrics("exp1", activation="relu", overall_accuracy=0.85))
    _write_run(runs_dir, "exp2", _make_metrics("exp2", activation="gelu", overall_accuracy=0.91))
    out_md = tmp_path / "report.md"

    report = main([str(runs_dir), "--output", str(out_md)])
    assert out_md.is_file()
    assert out_md.read_text(encoding="utf-8") == report
    assert "Comparison by activation" in report


def test_extended_columns_baseline_deltas_and_best_config() -> None:
    runs = [
        _make_metrics(
            "default",
            backbone="small_cnn",
            activation="relu",
            overall_accuracy=0.90,
            class_accuracy=[0.95, 0.88, 0.87],
            ms_per_square=0.20,
            num_params=50000,
            trainable_params=50000,
            sequence_move_accuracy_val=0.80,
            sequence_move_accuracy_test=0.78,
        ),
        _make_metrics(
            "gelu_frozen",
            backbone="mobilenet_v3_small",
            activation="gelu",
            freeze="all_but_head",
            overall_accuracy=0.93,
            class_accuracy=[0.97, 0.91, 0.90],
            ms_per_square=0.35,
            num_params=950000,
            trainable_params=3075,
            sequence_move_accuracy_val=0.86,
            sequence_move_accuracy_test=0.84,
        ),
        _make_metrics(
            "silu_fast",
            backbone="small_cnn",
            activation="silu",
            overall_accuracy=0.94,
            class_accuracy=[0.98, 0.92, 0.92],
            ms_per_square=0.18,
            num_params=50000,
            trainable_params=50000,
            sequence_move_accuracy_val=0.82,
            sequence_move_accuracy_test=0.81,
        ),
    ]

    rows = {r["config_name"]: r for r in build_summary_rows(runs)}
    assert rows["default"]["delta_overall_accuracy"] == pytest.approx(0.0)
    assert rows["default"]["delta_sequence_move_accuracy_val"] == pytest.approx(0.0)
    assert rows["default"]["delta_ms_per_square"] == pytest.approx(0.0)
    assert rows["gelu_frozen"]["trainable_params"] == 3075
    assert rows["gelu_frozen"]["delta_overall_accuracy"] == pytest.approx(0.03)
    assert rows["gelu_frozen"]["delta_sequence_move_accuracy_val"] == pytest.approx(0.06)
    assert rows["gelu_frozen"]["delta_ms_per_square"] == pytest.approx(0.15)
    assert rows["silu_fast"]["delta_ms_per_square"] == pytest.approx(-0.02)

    # Best config được chọn theo val sequence_move_accuracy (gelu_frozen: 0.86 > silu_fast: 0.82)
    assert select_best_config_by_val_seq(runs) == ("gelu_frozen", 0.86)

    report = render_markdown_report(runs)
    for expected in (
        "Trainable Params",
        "Seq Move Acc (Val)",
        "Seq Move Acc (Test)",
        "Δ Acc",
        "Δ Seq Val",
        "Δ ms/sq",
        "3075",
        "+0.0300",
        "+0.0600",
        "+0.150",
        "-0.020",
        "0.8600",
        "0.8400",
        "**Best config (val sequence_move_accuracy)**: `gelu_frozen` (0.8600)",
    ):
        assert expected in report


def test_missing_baseline_and_missing_seq_accuracy_graceful() -> None:
    runs = [
        _make_metrics("exp_a", overall_accuracy=0.88),
        _make_metrics("exp_b", overall_accuracy=0.92),
    ]
    rows = build_summary_rows(runs)
    assert all(r["delta_overall_accuracy"] is None for r in rows)
    assert all(r["delta_sequence_move_accuracy_val"] is None for r in rows)
    assert select_best_config_by_val_seq(runs) is None

    report = render_markdown_report(runs)
    assert "**Best config (val sequence_move_accuracy)**: N/A" in report


def test_csv_export_direct_and_cli(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _write_run(
        runs_dir,
        "default",
        _make_metrics(
            "default",
            overall_accuracy=0.89,
            ms_per_square=0.20,
            num_params=10000,
            trainable_params=10000,
            sequence_move_accuracy_val=0.75,
            sequence_move_accuracy_test=0.72,
        ),
    )
    _write_run(
        runs_dir,
        "resnet_head",
        _make_metrics(
            "resnet_head",
            backbone="resnet18",
            freeze="all_but_head",
            overall_accuracy=0.94,
            ms_per_square=0.50,
            num_params=11000000,
            trainable_params=1539,
            sequence_move_accuracy_val=0.88,
            sequence_move_accuracy_test=0.85,
        ),
    )

    loaded = load_run_metrics([runs_dir])
    csv_text = render_csv_report(loaded)
    parsed = list(csv.DictReader(io.StringIO(csv_text)))
    assert tuple(parsed[0].keys()) == CSV_COLUMNS
    assert [r["config_name"] for r in parsed] == ["resnet_head", "default"]
    assert parsed[0]["trainable_params"] == "1539"
    assert float(parsed[0]["sequence_move_accuracy_val"]) == pytest.approx(0.88)
    assert float(parsed[0]["sequence_move_accuracy_test"]) == pytest.approx(0.85)
    assert float(parsed[0]["delta_sequence_move_accuracy_val"]) == pytest.approx(0.13)

    out_csv = tmp_path / "summary.csv"
    main([str(runs_dir), "--csv", str(out_csv)])
    assert out_csv.is_file()
    assert out_csv.read_text(encoding="utf-8") == csv_text


def test_different_datasets_error_suggests_flag_and_flag_enables_comparison(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    r1 = _make_metrics("run_et0", dataset_paths=["data/squares/et0"], overall_accuracy=0.88)
    r2 = _make_metrics("run_et04", dataset_paths=["data/squares/et04"], overall_accuracy=0.92)

    with pytest.raises(ValueError, match="--allow-different-datasets"):
        validate_comparable_runs([r1, r2])

    cond = validate_comparable_runs([r1, r2], allow_different_datasets=True)
    assert cond["val_split"] == "val"

    _write_run(runs_dir, "run_et0", r1)
    _write_run(runs_dir, "run_et04", r2)
    out_csv = tmp_path / "diff_ds.csv"
    report = main([str(runs_dir), "--allow-different-datasets", "--csv", str(out_csv)])

    assert "| Config | Dataset | Backbone |" in report
    assert "| run_et04 | et04 |" in report
    assert "| run_et0 | et0 |" in report
    note_pos = report.index("different datasets")
    table_pos = report.index("| Config | Dataset |")
    assert note_pos < table_pos

    parsed_csv = list(csv.DictReader(io.StringIO(out_csv.read_text(encoding="utf-8"))))
    assert [r["dataset"] for r in parsed_csv] == ["et04", "et0"]


def test_best_epoch_column_and_sequence_pairs_skipped_below_table() -> None:
    runs = [
        _make_metrics(
            "run_a",
            overall_accuracy=0.93,
            best_epoch=7,
            sequence_move_accuracy_val={
                "move_accuracy": 0.85,
                "uncertain_rate": 0.05,
                "wrong_rate": 0.10,
                "pairs": 120,
                "skipped": 4,
            },
            sequence_move_accuracy_test={
                "move_accuracy": 0.82,
                "uncertain_rate": 0.06,
                "wrong_rate": 0.12,
                "pairs": 80,
                "skipped": 2,
            },
        ),
        _make_metrics(
            "run_b",
            overall_accuracy=0.89,
            best_epoch=None,
            sequence_move_accuracy_val={
                "move_accuracy": 0.78,
                "pairs": 115,
                "skipped": 9,
            },
        ),
    ]

    report = render_markdown_report(runs)
    assert "| Seed | Best Epoch | Seq Move Acc (Val) |" in report
    assert "| 42 | 7 | 0.8500 |" in report
    assert "| 42 | - | 0.7800 |" in report

    table_end = report.index("**Best config (val sequence_move_accuracy)**")
    stats_pos = report.index("**Sequence evaluation stats**:")
    assert stats_pos > table_end
    assert "- `run_a`: val: pairs=120, skipped=4; test: pairs=80, skipped=2" in report
    assert "- `run_b`: val: pairs=115, skipped=9" in report

    csv_text = render_csv_report(runs)
    parsed = list(csv.DictReader(io.StringIO(csv_text)))
    assert [r["best_epoch"] for r in parsed] == ["7", ""]


def test_fallback_uses_resolve_squares_dirs_when_eval_conditions_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CHESS_SQUARES_DIR", "/tmp/chess_squares")

    r_et0 = _make_metrics("run_et0", overall_accuracy=0.88)
    r_et0.pop("eval_conditions")
    r_et0["config"]["data"]["squares_dir"] = "$CHESS_SQUARES_DIR/et0"

    r_et04 = _make_metrics("run_et04", overall_accuracy=0.92)
    r_et04.pop("eval_conditions")
    r_et04["config"]["data"].pop("squares_dir")
    r_et04["config"]["data"]["squares_dirs"] = ["${CHESS_SQUARES_DIR}/et04"]

    r_env = _make_metrics("run_env", overall_accuracy=0.90)
    r_env.pop("eval_conditions")
    r_env["config"]["data"].pop("squares_dir")

    assert extract_run_conditions(r_et0)["dataset_paths"] == ["/tmp/chess_squares/et0"]
    assert extract_run_conditions(r_et04)["dataset_paths"] == ["/tmp/chess_squares/et04"]
    assert extract_run_conditions(r_env)["dataset_paths"] == ["/tmp/chess_squares"]
    assert extract_dataset_label(r_et0) == "et0"
    assert extract_dataset_label(r_et04) == "et04"
    assert extract_dataset_label(r_env) == "chess_squares"

    report = render_markdown_report([r_et0, r_et04], allow_different_datasets=True)
    assert "| run_et04 | et04 |" in report
    assert "| run_et0 | et0 |" in report
