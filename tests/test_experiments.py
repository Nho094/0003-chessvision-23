"""Kiểm thử CPU-only cho experiments/run_experiment.py và experiments/compare.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from experiments import compare, run_experiment as runner


def _write_yaml(path: Path, data: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _minimal_config(
    *,
    name: str = "exp_a",
    squares_dir: str = "data/squares",
    backbone: str = "small_cnn",
    activation: str = "relu",
    freeze: str = "none",
    freeze_n: int = 0,
    loss: str = "ce",
    seed: int = 42,
    val_split: str = "val",
    split_ratios: list[float] | None = None,
    out_dir: str | None = None,
) -> dict[str, Any]:
    data_sec: dict[str, Any] = {
        "squares_dir": squares_dir,
        "val_split": val_split,
        "tile_size": 64,
        "board_size": 512,
    }
    if split_ratios is not None:
        data_sec["split_ratios"] = split_ratios
    train_sec: dict[str, Any] = {"loss": loss}
    if out_dir is not None:
        train_sec["out_dir"] = out_dir
    return {
        "name": name,
        "seed": seed,
        "data": data_sec,
        "model": {
            "backbone": backbone,
            "activation": activation,
            "freeze": freeze,
            "freeze_n": freeze_n,
        },
        "train": train_sec,
    }


def _synthetic_metrics(
    *,
    config_name: str = "exp_a",
    backbone: str = "small_cnn",
    activation: str = "relu",
    loss: str = "ce",
    freeze: str = "none",
    freeze_n: int = 0,
    seed: int = 42,
    val_split: str = "val",
    split_ratios: list[float] | None = None,
    overall_accuracy: float | None = 0.92,
    class_accuracy: list[float] | None = None,
    confusion_matrix: list[list[int]] | None = None,
    per_square_error: dict[str, float] | None = None,
    ms_per_square: float = 0.25,
    num_params: int = 12000,
    sequence_move_accuracy: float | None = None,
) -> dict[str, Any]:
    ratios = split_ratios if split_ratios is not None else [0.7, 0.15, 0.15]
    return {
        "config_name": config_name,
        "seed": seed,
        "overall_accuracy": overall_accuracy,
        "class_accuracy": class_accuracy if class_accuracy is not None else [0.95, 0.90, 0.91],
        "confusion_matrix": confusion_matrix
        if confusion_matrix is not None
        else [[95, 3, 2], [4, 90, 6], [3, 6, 91]],
        "per_square_error": per_square_error
        if per_square_error is not None
        else {"a1": 0.02, "e4": 0.12, "h8": 0.05},
        "ms_per_square": ms_per_square,
        "num_params": num_params,
        "trainable_params": num_params,
        "eval_conditions": {
            "dataset_paths": ["data/squares"],
            "split_ratios": ratios,
            "val_split": val_split,
            "tile_size": 64,
            "board_size": 512,
            "seed": seed,
        },
        "config": {
            "name": config_name,
            "seed": seed,
            "data": {
                "squares_dir": "data/squares",
                "val_split": val_split,
                "split_ratios": ratios,
                "tile_size": 64,
                "board_size": 512,
            },
            "model": {
                "backbone": backbone,
                "activation": activation,
                "freeze": freeze,
                "freeze_n": freeze_n,
            },
            "train": {"loss": loss},
        },
        "sequence_move_accuracy": sequence_move_accuracy,
    }


# ---------------------------------------------------------------------------
# Tests cho experiments/run_experiment.py
# ---------------------------------------------------------------------------


def test_load_config_valid_and_errors(tmp_path: Path) -> None:
    cfg_path = _write_yaml(tmp_path / "valid.yaml", _minimal_config(activation="gelu", loss="focal"))
    loaded = runner.load_config(cfg_path)
    assert loaded["model"]["activation"] == "gelu"
    assert loaded["train"]["loss"] == "focal"

    with pytest.raises(FileNotFoundError):
        runner.load_config(tmp_path / "missing.yaml")

    bad_root = tmp_path / "list.yaml"
    bad_root.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML mapping"):
        runner.load_config(bad_root)

    for overrides, match in [
        ({"backbone": "unknown_net"}, "Unknown backbone"),
        ({"activation": "bad_act"}, "Unknown activation"),
        ({"freeze": "bad_freeze"}, "Unknown freeze"),
        ({"freeze_n": -1}, "freeze_n must be >= 0"),
        ({"loss": "mse"}, "Unknown loss"),
    ]:
        bad_cfg = _write_yaml(tmp_path / f"bad_{match}.yaml", _minimal_config(**overrides))
        with pytest.raises(ValueError, match=match):
            runner.load_config(bad_cfg)


def test_extract_and_validate_consistent_conditions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CHESS_SQUARES_DIR", raising=False)
    cfg_a = _minimal_config(name="a", split_ratios=[0.7, 0.15, 0.15], seed=7)
    cfg_b = _minimal_config(name="b", split_ratios=[0.7, 0.15, 0.15], seed=7, loss="focal")

    cond = runner.validate_consistent_conditions([("a.yaml", cfg_a), ("b.yaml", cfg_b)])
    assert cond["seed"] == 7
    assert cond["split_ratios"] == [0.7, 0.15, 0.15]

    with pytest.raises(ValueError, match="At least one"):
        runner.validate_consistent_conditions([])

    cfg_bad_split = _minimal_config(name="c", split_ratios=[0.8, 0.1, 0.1], seed=7)
    with pytest.raises(ValueError, match="split_ratios"):
        runner.validate_consistent_conditions([("a.yaml", cfg_a), ("c.yaml", cfg_bad_split)])

    cfg_bad_val = _minimal_config(name="d", split_ratios=[0.7, 0.15, 0.15], val_split="test", seed=7)
    with pytest.raises(ValueError, match="val_split"):
        runner.validate_consistent_conditions([("a.yaml", cfg_a), ("d.yaml", cfg_bad_val)])

    # Biến môi trường CHESS_SQUARES_DIR dùng làm nguồn mặc định khi config không chỉ định squares_dir
    monkeypatch.setenv("CHESS_SQUARES_DIR", str(tmp_path / "env_squares"))
    cfg_no_dir = {
        **cfg_a,
        "data": {k: v for k, v in cfg_a["data"].items() if k != "squares_dir"},
    }
    env_cond = runner.extract_eval_conditions(cfg_no_dir)
    assert env_cond["dataset_paths"] == [str(tmp_path / "env_squares")]


def test_run_experiment_writes_metrics_schema_and_checks_sequence_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CHESS_SQUARES_DIR", raising=False)
    squares_dir = tmp_path / "squares"
    squares_dir.mkdir()
    out_dir = tmp_path / "runs" / "exp_schema"
    cfg_path = _write_yaml(
        tmp_path / "exp_schema.yaml",
        _minimal_config(
            name="exp_schema",
            squares_dir=str(squares_dir),
            activation="silu",
            loss="label_smoothing",
            out_dir=str(out_dir),
        ),
    )

    def fake_train(_path: str | Path) -> dict[str, Any]:
        return {
            "class_accuracy": [0.9, 0.8, 0.85],
            "confusion_matrix": [[9, 1, 0], [1, 8, 1], [0, 1, 9]],
            "per_square_error": {"a1": 0.1, "h8": 0.0},
            "ms_per_square": 0.42,
            "num_params": 4096,
            "trainable_params": 4096,
        }

    metrics = runner.run_experiment(cfg_path, train_fn=fake_train)
    metrics_file = out_dir / "metrics.json"
    assert metrics_file.is_file()

    saved = json.loads(metrics_file.read_text(encoding="utf-8"))
    required_keys = {
        "config_name",
        "config_path",
        "seed",
        "overall_accuracy",
        "class_accuracy",
        "confusion_matrix",
        "per_square_error",
        "ms_per_square",
        "num_params",
        "trainable_params",
        "eval_conditions",
        "config",
        "sequence_move_accuracy",
        "sequence_move_note",
    }
    assert required_keys.issubset(saved.keys())
    assert saved["config_name"] == "exp_schema"
    assert saved["overall_accuracy"] == pytest.approx(26 / 30)
    assert "Skipped sequence move accuracy" in saved["sequence_move_note"]

    # Khi có đủ metadata chuỗi khung (game_id, move_index, fen)
    (squares_dir / "meta_val.json").write_text(
        json.dumps([{"game_id": "g1", "move_index": 0, "fen": "8/8/8/8/8/8/8/8"}]),
        encoding="utf-8",
    )
    metrics_with_seq = runner.run_experiment(cfg_path, train_fn=fake_train, write_metrics=False)
    assert "Sequence metadata present" in metrics_with_seq["sequence_move_note"]
    assert metrics["config"]["model"]["activation"] == "silu"


def test_run_experiments_rejects_inconsistent_configs_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CHESS_SQUARES_DIR", raising=False)
    cfg1 = _write_yaml(tmp_path / "c1.yaml", _minimal_config(name="c1", seed=1))
    cfg2 = _write_yaml(tmp_path / "c2.yaml", _minimal_config(name="c2", seed=2))

    called = False

    def fake_train(_path: str | Path) -> dict[str, Any]:
        nonlocal called
        called = True
        return {}

    with pytest.raises(ValueError, match="seed"):
        runner.run_experiments([cfg1, cfg2], train_fn=fake_train, write_metrics=False)
    assert not called

    with pytest.raises(ValueError, match="--out-dir"):
        runner.main(["--config", str(cfg1), str(cfg2), "--out-dir", str(tmp_path / "out")])


def test_format_results_table() -> None:
    table = runner.format_results_table([_synthetic_metrics(config_name="m1", overall_accuracy=0.95)])
    assert "| config | backbone | act | loss | freeze |" in table
    assert "| m1 | small_cnn | relu | ce | none | 0.9500 |" in table


# ---------------------------------------------------------------------------
# Tests cho experiments/compare.py
# ---------------------------------------------------------------------------


def test_discover_and_load_run_metrics(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    run_a = runs_dir / "exp_a"
    run_b = runs_dir / "exp_b"
    run_a.mkdir(parents=True)
    run_b.mkdir(parents=True)

    (run_a / "metrics.json").write_text(
        json.dumps(_synthetic_metrics(config_name="exp_a")), encoding="utf-8"
    )
    (run_b / "metrics.json").write_text(
        json.dumps(_synthetic_metrics(config_name="exp_b", activation="gelu")), encoding="utf-8"
    )

    # Truyền trùng thư mục cha và file lẻ -> vẫn không lặp
    loaded = compare.load_run_metrics([runs_dir, run_a / "metrics.json"])
    assert [r["config_name"] for r in loaded] == ["exp_a", "exp_b"]

    with pytest.raises(FileNotFoundError):
        compare.discover_metrics_paths([tmp_path / "nonexistent"])

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        compare.load_run_metrics([bad_json])


def test_validate_comparable_runs_and_seed_flag() -> None:
    r1 = _synthetic_metrics(config_name="r1", seed=42)
    r2 = _synthetic_metrics(config_name="r2", seed=99)
    r3 = _synthetic_metrics(config_name="r3", seed=42, val_split="test")

    with pytest.raises(ValueError, match="seed"):
        compare.validate_comparable_runs([r1, r2])

    cond = compare.validate_comparable_runs([r1, r2], allow_different_seeds=True)
    assert cond["val_split"] == "val"

    with pytest.raises(ValueError, match="val_split"):
        compare.validate_comparable_runs([r1, r3])


def test_compare_by_dimension_and_render_markdown_report(tmp_path: Path) -> None:
    r_relu = _synthetic_metrics(
        config_name="cnn_relu",
        activation="relu",
        freeze="first_n_blocks",
        freeze_n=2,
        overall_accuracy=0.88,
        ms_per_square=0.30,
        per_square_error={"a1": 0.01, "d4": 0.25, "e5": 0.10},
        sequence_move_accuracy=0.81,
    )
    r_gelu = _synthetic_metrics(
        config_name="cnn_gelu",
        activation="gelu",
        freeze="none",
        overall_accuracy=0.94,
        ms_per_square=0.28,
        per_square_error={"a1": 0.02, "e4": 0.07},
        sequence_move_accuracy=0.90,
    )

    assert compare.extract_dimensions(r_relu)["freeze"] == "first_n_blocks(2)"

    by_act = compare.compare_by_dimension([r_relu, r_gelu], "activation")
    assert [row["value"] for row in by_act] == ["gelu", "relu"]
    assert by_act[0]["best_config"] == "cnn_gelu"

    report = compare.render_markdown_report([r_relu, r_gelu])
    assert "# ChessVision Experiment Comparison" in report
    assert "## Evaluation Conditions" in report
    assert "Seq Move Acc" in report
    assert "## Comparison by activation" in report
    assert "## Comparison by freeze" in report
    assert "## Comparison by backbone" not in report
    assert report.index("| cnn_gelu |") < report.index("| cnn_relu |")
    assert "`d4`: 0.250" in report

    # Kiểm tra CLI compare.main ghi file --output
    run_dir = tmp_path / "runs" / "cnn_gelu"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text(json.dumps(r_gelu), encoding="utf-8")
    out_md = tmp_path / "report.md"
    rendered = compare.main([str(tmp_path / "runs"), "--output", str(out_md)])
    assert out_md.is_file()
    assert out_md.read_text(encoding="utf-8") == rendered
