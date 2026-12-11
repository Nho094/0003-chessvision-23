"""Kiểm thử trình chạy thí nghiệm YAML trong experiments/run_experiment.py (CPU, nhanh)."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import numpy as np
import pytest
import torch
from torch import nn
import yaml

import experiments.run_experiment as run_exp_mod
from experiments.run_experiment import (
    format_results_table,
    load_config,
    run_experiment,
    run_experiments,
    validate_consistent_conditions,
)


def _make_tiny_squares(root: Path, n_samples: int = 12) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        x = rng.integers(0, 256, size=(n_samples, 64, 64, 3), dtype=np.uint8)
        y = np.arange(n_samples, dtype=np.int64) % 3
        np.save(root / f"x_{split}.npy", x)
        np.save(root / f"y_{split}.npy", y)
        meta = {
            "layout": "NHWC",
            "records": [{"image_id": f"img_{i}", "square": i % 64} for i in range(n_samples)],
        }
        (root / f"meta_{split}.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


def _write_cfg(path: Path, cfg: dict) -> Path:
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def _base_cfg(squares_dir: Path, out_dir: Path, name: str = "exp_a") -> dict:
    return {
        "name": name,
        "seed": 42,
        "device": "cpu",
        "data": {
            "squares_dir": str(squares_dir),
            "split_ratios": [0.7, 0.15, 0.15],
            "board_size": 512,
            "tile_size": 64,
        },
        "model": {
            "backbone": "small_cnn",
            "activation": "relu",
            "freeze": "none",
            "freeze_n": 0,
        },
        "train": {
            "epochs": 0,
            "batch_size": 6,
            "lr": 1e-3,
            "loss": "ce",
            "augment": False,
            "amp": False,
            "num_workers": 0,
            "out_dir": str(out_dir),
        },
    }


def test_load_existing_default_config() -> None:
    cfg = load_config("configs/default.yaml")
    assert cfg["name"] == "default"
    assert cfg["model"]["backbone"] == "small_cnn"


@pytest.mark.parametrize(
    ("section", "key", "bad_value"),
    [
        ("model", "backbone", "unknown_net"),
        ("model", "activation", "swish_bad"),
        ("model", "freeze", "half"),
        ("train", "loss", "mse"),
    ],
)
def test_load_config_rejects_invalid_options(
    tmp_path: Path, section: str, key: str, bad_value: str
) -> None:
    cfg = _base_cfg(tmp_path, tmp_path / "run")
    cfg[section][key] = bad_value
    cfg_path = _write_cfg(tmp_path / "bad.yaml", cfg)
    with pytest.raises(ValueError):
        load_config(cfg_path)


@pytest.mark.parametrize(
    ("field", "mutator"),
    [
        ("seed", lambda c: c.__setitem__("seed", 99)),
        ("dataset_paths", lambda c: c["data"].__setitem__("squares_dir", "other/dir")),
        ("tile_size", lambda c: c["data"].__setitem__("tile_size", 32)),
        ("split_ratios", lambda c: c["data"].__setitem__("split_ratios", [0.8, 0.1, 0.1])),
    ],
)
def test_validate_consistent_conditions_detects_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, mutator
) -> None:
    monkeypatch.delenv("CHESS_SQUARES_DIR", raising=False)
    cfg_a = _base_cfg(tmp_path, tmp_path / "run_a", name="a")
    cfg_b = _base_cfg(tmp_path, tmp_path / "run_b", name="b")
    mutator(cfg_b)
    with pytest.raises(ValueError, match=field):
        validate_consistent_conditions([("a.yaml", cfg_a), ("b.yaml", cfg_b)])


def test_run_experiment_dispatches_train_and_writes_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CHESS_SQUARES_DIR", raising=False)
    squares_dir = _make_tiny_squares(tmp_path / "squares")
    out_dir = tmp_path / "runs" / "small_gelu"
    cfg = _base_cfg(squares_dir, out_dir, name="small_gelu")
    cfg["model"]["activation"] = "gelu"
    cfg["model"]["freeze"] = "first_n_blocks"
    cfg["model"]["freeze_n"] = 1
    cfg["train"]["loss"] = "label_smoothing"
    cfg_path = _write_cfg(tmp_path / "small_gelu.yaml", cfg)

    metrics = run_experiment(cfg_path)
    metrics_file = out_dir / "metrics.json"
    assert metrics_file.is_file()
    saved = json.loads(metrics_file.read_text(encoding="utf-8"))

    for key in (
        "config_name",
        "seed",
        "overall_accuracy",
        "class_accuracy",
        "confusion_matrix",
        "per_square_error",
        "ms_per_square",
        "num_params",
        "config",
        "eval_conditions",
        "sequence_move_note",
    ):
        assert key in saved
    assert saved["config_name"] == "small_gelu"
    assert saved["seed"] == 42
    assert len(saved["class_accuracy"]) == 3
    assert len(saved["confusion_matrix"]) == 3
    assert saved["num_params"] > 0
    assert saved["ms_per_square"] >= 0.0
    assert saved["sequence_move_accuracy"] is None
    assert "Skipped" in saved["sequence_move_note"]
    assert metrics["overall_accuracy"] == saved["overall_accuracy"]


def test_run_experiments_multiple_configs_and_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CHESS_SQUARES_DIR", raising=False)
    squares_dir = _make_tiny_squares(tmp_path / "squares")
    cfg_a = _base_cfg(squares_dir, tmp_path / "runs" / "a", name="a")
    cfg_b = _base_cfg(squares_dir, tmp_path / "runs" / "b", name="b")
    cfg_b["model"]["activation"] = "silu"
    cfg_b["train"]["loss"] = "focal"

    path_a = _write_cfg(tmp_path / "a.yaml", cfg_a)
    path_b = _write_cfg(tmp_path / "b.yaml", cfg_b)

    called: list[str] = []

    def fake_train(p: str | Path) -> dict:
        called.append(str(p))
        return {
            "config_name": Path(p).stem,
            "seed": 42,
            "class_accuracy": [0.9, 0.8, 0.7],
            "confusion_matrix": [[9, 1, 0], [1, 8, 1], [1, 2, 7]],
            "per_square_error": {"a1": 0.1},
            "ms_per_square": 0.25,
            "num_params": 1234,
            "trainable_params": 1234,
        }

    results = run_experiments([path_a, path_b], train_fn=fake_train)
    assert len(results) == 2
    assert len(called) == 2
    assert (tmp_path / "runs" / "a" / "metrics.json").is_file()
    assert (tmp_path / "runs" / "b" / "metrics.json").is_file()

    table = format_results_table(results)
    assert "| a |" in table
    assert "| b |" in table
    assert "0.8000" in table


class _PixelClassDummyModel(nn.Module):
    """Mô hình giả đọc cường độ pixel chuẩn hóa (~0, ~0.5, ~1.0) để trả logit cho lớp 0/1/2."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_val = x.mean(dim=(1, 2, 3))
        centers = torch.tensor([0.0, 0.5, 1.0], dtype=x.dtype, device=x.device)
        return -20.0 * (mean_val.unsqueeze(1) - centers.unsqueeze(0)).abs()


def _fen_to_labels(fen: str) -> np.ndarray:
    board = chess.Board(fen)
    labels = np.zeros(64, dtype=np.uint8)
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece is not None:
            labels[sq] = 1 if piece.color == chess.WHITE else 2
    return labels


def _write_sequence_split(
    root: Path,
    split: str,
    fens: list[str],
    *,
    include_fen: bool = True,
    include_move_index: bool = True,
    corrupt_first_square: bool = False,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    pixel_for_class = np.array([0, 128, 255], dtype=np.uint8)
    n_images = len(fens)
    x = np.zeros((n_images * 64, 64, 64, 3), dtype=np.uint8)
    y = np.zeros(n_images * 64, dtype=np.uint8)
    images: list[dict] = []
    records: list[dict] = []

    for img_idx, fen in enumerate(fens):
        labels = _fen_to_labels(fen)
        start = img_idx * 64
        y[start : start + 64] = labels
        for sq in range(64):
            cls_val = int(labels[sq])
            if corrupt_first_square and img_idx == 0 and sq == 0:
                cls_val = (cls_val + 1) % 3
            x[start + sq] = pixel_for_class[cls_val]
            records.append({"image_id": img_idx, "game_id": 1, "square": sq})

        img_entry: dict = {"image_id": img_idx, "game_id": 1, "start_index": start}
        if include_fen:
            img_entry["fen"] = fen
        if include_move_index:
            img_entry["move_index"] = img_idx
        else:
            img_entry["move_index"] = None
        images.append(img_entry)

    np.save(root / f"x_{split}.npy", x)
    np.save(root / f"y_{split}.npy", y)
    meta = {"layout": "NHWC", "images": images, "records": records}
    (root / f"meta_{split}.json").write_text(json.dumps(meta), encoding="utf-8")


def test_run_experiment_computes_sequence_and_test_metrics_with_dummy_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CHESS_SQUARES_DIR", raising=False)
    squares_dir = tmp_path / "seq_squares"

    b_val = chess.Board()
    fen_v0 = b_val.fen()
    b_val.push_uci("e2e4")
    fen_v1 = b_val.fen()
    _write_sequence_split(squares_dir, "val", [fen_v0, fen_v1])

    b_test = chess.Board()
    fen_t0 = b_test.fen()
    b_test.push_uci("d2d4")
    fen_t1 = b_test.fen()
    _write_sequence_split(squares_dir, "test", [fen_t0, fen_t1], corrupt_first_square=True)

    out_dir = tmp_path / "runs" / "dummy_seq"
    cfg_path = _write_cfg(tmp_path / "dummy.yaml", _base_cfg(squares_dir, out_dir, name="dummy_seq"))

    def fake_train(_: str | Path) -> dict:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "model.pt").write_bytes(b"dummy")
        return {
            "config_name": "dummy_seq",
            "seed": 42,
            "class_accuracy": [1.0, 1.0, 1.0],
            "confusion_matrix": [[64, 0, 0], [0, 32, 0], [0, 0, 32]],
            "per_square_error": {"a1": 0.0},
            "ms_per_square": 0.1,
            "num_params": 10,
            "trainable_params": 10,
        }

    monkeypatch.setattr(
        run_exp_mod,
        "_load_model_from_checkpoint",
        lambda _ckpt, _dev: _PixelClassDummyModel(),
    )

    metrics = run_experiment(cfg_path, train_fn=fake_train)
    saved = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))

    assert saved["sequence_move_accuracy_val"]["move_accuracy"] == pytest.approx(1.0)
    assert saved["sequence_move_accuracy_val"]["pairs"] == 1
    assert saved["sequence_move_accuracy_val_reason"] is None

    assert saved["sequence_move_accuracy_test"]["move_accuracy"] == pytest.approx(1.0)
    assert saved["sequence_move_accuracy_test"]["pairs"] == 1
    assert saved["sequence_move_accuracy_test_reason"] is None

    assert len(saved["test_class_accuracy"]) == 3
    assert saved["test_class_accuracy"][0] == pytest.approx(1.0)
    assert saved["test_class_accuracy"][2] == pytest.approx(1.0)
    # Ô a1 (quân trắng) bị làm nhiễu ở 1 trong 2 khung của tập test
    assert saved["test_per_square_error"]["a1"] == pytest.approx(0.5)
    assert saved["test_per_square_error"]["e4"] == pytest.approx(0.0)
    assert metrics["sequence_move_accuracy_test"] == saved["sequence_move_accuracy_test"]


def test_run_experiment_records_null_and_reason_when_sequence_metadata_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CHESS_SQUARES_DIR", raising=False)
    squares_dir = tmp_path / "missing_meta_squares"
    start_fen = chess.Board().fen()
    _write_sequence_split(squares_dir, "val", [start_fen], include_move_index=False)
    _write_sequence_split(squares_dir, "test", [start_fen], include_fen=False)

    out_dir = tmp_path / "runs" / "missing_meta"
    cfg_path = _write_cfg(tmp_path / "missing.yaml", _base_cfg(squares_dir, out_dir, name="missing_meta"))

    def fake_train(_: str | Path) -> dict:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "model.pt").write_bytes(b"dummy")
        return {"config_name": "missing_meta", "seed": 42}

    monkeypatch.setattr(
        run_exp_mod,
        "_load_model_from_checkpoint",
        lambda _ckpt, _dev: _PixelClassDummyModel(),
    )

    run_experiment(cfg_path, train_fn=fake_train)
    saved = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))

    assert saved["sequence_move_accuracy_val"] is None
    assert "move_index" in saved["sequence_move_accuracy_val_reason"]
    assert saved["sequence_move_accuracy_test"] is None
    assert "fen" in saved["sequence_move_accuracy_test_reason"]
    # Vẫn tính class_accuracy và per_square_error cho tập test dù thiếu fen
    assert saved["test_class_accuracy"] == pytest.approx([1.0, 1.0, 1.0])
    assert saved["test_per_square_error"]["a1"] == pytest.approx(0.0)


def test_eval_only_skips_training_and_merges_existing_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CHESS_SQUARES_DIR", raising=False)
    squares_dir = tmp_path / "eval_only_squares"

    b_val = chess.Board()
    fen_v0 = b_val.fen()
    b_val.push_uci("e2e4")
    fen_v1 = b_val.fen()
    _write_sequence_split(squares_dir, "val", [fen_v0, fen_v1])

    b_test = chess.Board()
    fen_t0 = b_test.fen()
    b_test.push_uci("d2d4")
    fen_t1 = b_test.fen()
    _write_sequence_split(squares_dir, "test", [fen_t0, fen_t1], corrupt_first_square=True)

    out_dir = tmp_path / "runs" / "eval_only_exp"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.pt").write_bytes(b"dummy")
    existing_metrics = {
        "config_name": "eval_only_exp",
        "seed": 42,
        "overall_accuracy": 0.91,
        "class_accuracy": [0.95, 0.90, 0.88],
        "confusion_matrix": [[10, 0, 0], [0, 9, 1], [0, 1, 9]],
        "per_square_error": {"a1": 0.05},
        "ms_per_square": 0.12,
        "num_params": 1234,
        "trainable_params": 1234,
        "best_val_loss": 0.123,
        "train_history": [{"epoch": 1, "loss": 0.25}],
    }
    (out_dir / "metrics.json").write_text(json.dumps(existing_metrics), encoding="utf-8")

    cfg_path = _write_cfg(
        tmp_path / "eval_only.yaml", _base_cfg(squares_dir, out_dir, name="eval_only_exp")
    )

    def _fail_train(_: str | Path) -> dict:
        raise AssertionError("train_fn must not be called in --eval-only mode")

    monkeypatch.setattr(
        run_exp_mod,
        "_load_model_from_checkpoint",
        lambda _ckpt, _dev: _PixelClassDummyModel(),
    )

    metrics = run_experiment(cfg_path, train_fn=_fail_train, eval_only=True)
    saved = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))

    # Giữ nguyên các khóa huấn luyện cũ
    assert saved["best_val_loss"] == pytest.approx(0.123)
    assert saved["train_history"] == [{"epoch": 1, "loss": 0.25}]
    assert saved["overall_accuracy"] == pytest.approx(0.91)
    assert saved["class_accuracy"] == pytest.approx([0.95, 0.90, 0.88])
    assert saved["per_square_error"] == {"a1": 0.05}

    # Gộp kết quả đánh giá mới
    assert saved["sequence_move_accuracy_val"]["move_accuracy"] == pytest.approx(1.0)
    assert saved["sequence_move_accuracy_test"]["move_accuracy"] == pytest.approx(1.0)
    assert len(saved["test_class_accuracy"]) == 3
    assert saved["test_per_square_error"]["a1"] == pytest.approx(0.5)
    assert metrics == saved


def test_eval_only_raises_clear_error_when_model_or_metrics_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CHESS_SQUARES_DIR", raising=False)
    squares_dir = _make_tiny_squares(tmp_path / "squares")
    out_dir = tmp_path / "runs" / "missing_files"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = _write_cfg(
        tmp_path / "missing_files.yaml", _base_cfg(squares_dir, out_dir, name="missing_files")
    )

    # Thiếu model.pt
    with pytest.raises(FileNotFoundError, match="model.pt"):
        run_experiment(cfg_path, eval_only=True)

    # Có model.pt nhưng thiếu metrics.json
    (out_dir / "model.pt").write_bytes(b"dummy")
    with pytest.raises(FileNotFoundError, match="metrics.json"):
        run_experiment(cfg_path, eval_only=True)


def test_cli_multiple_config_flags_with_eval_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CHESS_SQUARES_DIR", raising=False)
    squares_dir = tmp_path / "cli_multi_squares"
    b = chess.Board()
    fen0 = b.fen()
    b.push_uci("e2e4")
    fen1 = b.fen()
    _write_sequence_split(squares_dir, "val", [fen0, fen1])
    _write_sequence_split(squares_dir, "test", [fen0, fen1])

    cfg_paths: list[Path] = []
    for name in ("exp1", "exp2"):
        out_dir = tmp_path / "runs" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "model.pt").write_bytes(b"dummy")
        (out_dir / "metrics.json").write_text(
            json.dumps({"config_name": name, "seed": 42, "custom_train_key": name}),
            encoding="utf-8",
        )
        cfg_paths.append(
            _write_cfg(tmp_path / f"{name}.yaml", _base_cfg(squares_dir, out_dir, name=name))
        )

    monkeypatch.setattr(
        run_exp_mod,
        "_load_model_from_checkpoint",
        lambda _ckpt, _dev: _PixelClassDummyModel(),
    )

    # Hỗ trợ lặp cờ --config a.yaml --config b.yaml
    args = run_exp_mod.parse_args(
        ["--config", str(cfg_paths[0]), "--config", str(cfg_paths[1]), "--eval-only"]
    )
    assert args.config == [str(cfg_paths[0]), str(cfg_paths[1])]
    assert args.eval_only is True

    results = run_exp_mod.main(
        ["--config", str(cfg_paths[0]), "--config", str(cfg_paths[1]), "--eval-only"]
    )
    assert len(results) == 2
    for name, res in zip(("exp1", "exp2"), results):
        assert res["custom_train_key"] == name
        assert res["sequence_move_accuracy_val"]["move_accuracy"] == pytest.approx(1.0)
        assert res["sequence_move_accuracy_test"]["move_accuracy"] == pytest.approx(1.0)


def test_eval_only_resolves_subdirectory_under_chess_squares_dir_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent_dir = tmp_path / "squares_parent"
    sub_dir = parent_dir / "chessred2k_et04"
    monkeypatch.setenv("CHESS_SQUARES_DIR", str(parent_dir))

    b = chess.Board()
    fen0 = b.fen()
    b.push_uci("e2e4")
    fen1 = b.fen()
    _write_sequence_split(sub_dir, "val", [fen0, fen1])
    _write_sequence_split(sub_dir, "test", [fen0, fen1])

    out_dir = tmp_path / "runs" / "sub_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.pt").write_bytes(b"dummy")
    (out_dir / "metrics.json").write_text(
        json.dumps({"config_name": "sub_eval", "seed": 42}),
        encoding="utf-8",
    )

    cfg = _base_cfg(sub_dir, out_dir, name="sub_eval")
    cfg["data"]["squares_dir"] = "${CHESS_SQUARES_DIR}/chessred2k_et04"
    cfg_path = _write_cfg(tmp_path / "sub_eval.yaml", cfg)

    cond = run_exp_mod.extract_eval_conditions(cfg)
    assert cond["dataset_paths"] == [str(sub_dir)]

    monkeypatch.setattr(
        run_exp_mod,
        "_load_model_from_checkpoint",
        lambda _ckpt, _dev: _PixelClassDummyModel(),
    )

    metrics = run_experiment(cfg_path, eval_only=True)
    assert metrics["sequence_move_accuracy_val"]["move_accuracy"] == pytest.approx(1.0)
    assert metrics["sequence_move_accuracy_val_reason"] is None
    assert metrics["sequence_move_accuracy_test"]["move_accuracy"] == pytest.approx(1.0)
    assert metrics["sequence_move_accuracy_test_reason"] is None


def test_eval_only_missing_split_reports_searched_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent_dir = tmp_path / "squares_parent"
    missing_sub = parent_dir / "empty_sub"
    missing_sub.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("CHESS_SQUARES_DIR", str(parent_dir))

    out_dir = tmp_path / "runs" / "missing_split"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.pt").write_bytes(b"dummy")
    (out_dir / "metrics.json").write_text(
        json.dumps({"config_name": "missing_split", "seed": 42}),
        encoding="utf-8",
    )

    cfg = _base_cfg(missing_sub, out_dir, name="missing_split")
    cfg["data"]["squares_dir"] = "${CHESS_SQUARES_DIR}/empty_sub"
    cfg_path = _write_cfg(tmp_path / "missing_split.yaml", cfg)

    monkeypatch.setattr(
        run_exp_mod,
        "_load_model_from_checkpoint",
        lambda _ckpt, _dev: _PixelClassDummyModel(),
    )

    run_experiment(cfg_path, eval_only=True)
    saved = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))

    assert saved["sequence_move_accuracy_val"] is None
    assert str(missing_sub / "x_val.npy") in saved["sequence_move_accuracy_val_reason"]
    assert saved["sequence_move_accuracy_test"] is None
    assert str(missing_sub / "x_test.npy") in saved["sequence_move_accuracy_test_reason"]


def test_eval_only_summary_table_prints_computed_overall_accuracy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parent_dir = tmp_path / "squares_parent"
    sub_dir = parent_dir / "sub"
    monkeypatch.setenv("CHESS_SQUARES_DIR", str(parent_dir))

    b = chess.Board()
    fen0 = b.fen()
    b.push_uci("e2e4")
    fen1 = b.fen()
    _write_sequence_split(sub_dir, "val", [fen0, fen1])

    out_dir = tmp_path / "runs" / "acc_table"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.pt").write_bytes(b"dummy")
    # Giả lập metrics.json do chessvision.train ghi ra (không có khóa overall_accuracy)
    (out_dir / "metrics.json").write_text(
        json.dumps(
            {
                "config_name": "acc_table",
                "seed": 42,
                "class_accuracy": [0.9, 0.8, 0.85],
                "confusion_matrix": [[9, 1, 0], [1, 8, 1], [1, 0, 9]],
                "ms_per_square": 0.2,
                "num_params": 100,
            }
        ),
        encoding="utf-8",
    )

    cfg = _base_cfg(sub_dir, out_dir, name="acc_table")
    cfg["data"]["squares_dir"] = "${CHESS_SQUARES_DIR}/sub"
    cfg_path = _write_cfg(tmp_path / "acc_table.yaml", cfg)

    monkeypatch.setattr(
        run_exp_mod,
        "_load_model_from_checkpoint",
        lambda _ckpt, _dev: _PixelClassDummyModel(),
    )

    run_exp_mod.main(["--config", str(cfg_path), "--eval-only"])
    stdout = capsys.readouterr().out
    # 26 / 30 = 0.8667
    assert "0.8667" in stdout
    assert "| 0.0000 |" not in stdout
