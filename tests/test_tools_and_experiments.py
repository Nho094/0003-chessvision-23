from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from experiments.runner import (
    compare_experiments,
    dry_run_config,
    load_metrics,
    run_experiment,
    run_experiments,
)
from tools.data_and_train import (
    load_chessred,
    load_dataset,
    load_own,
    make_squares,
    split_by_game,
)


def _write_own_dataset(root: Path, num_games: int = 3) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    img = np.full((128, 128, 3), 150, dtype=np.uint8)
    np.save(root / "board.npy", img)
    entries = [
        {
            "id": i,
            "path": "board.npy",
            "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
            "corners": [[0, 0], [127, 0], [127, 127], [0, 127]],
            "game_id": f"game_{i}",
        }
        for i in range(num_games)
    ]
    (root / "annotations.json").write_text(json.dumps(entries), encoding="utf-8")
    return root


def _write_cfg(path: Path, **overrides) -> Path:
    base = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    for key, val in overrides.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            base[key].update(val)
        else:
            base[key] = val
    path.write_text(yaml.safe_dump(base), encoding="utf-8")
    return path


def test_adapters_chessred_own_and_errors(tmp_path: Path) -> None:
    cr_samples = load_dataset("chessred", "sample_data", annotations_file="annotations_sample.json")
    assert len(cr_samples) == 3
    assert all(s.corners.shape == (4, 2) for s in cr_samples)

    own_dir = _write_own_dataset(tmp_path, num_games=2)
    own_samples = load_dataset("own", own_dir)
    assert len(own_samples) == 2
    assert own_samples[0].game_id == "game_0"

    with pytest.raises(ValueError, match="Unknown dataset source"):
        load_dataset("invalid_source", tmp_path)

    bad_dir = tmp_path / "bad_own"
    bad_dir.mkdir()
    (bad_dir / "annotations.json").write_text(json.dumps([{"path": "x.npy"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required keys"):
        load_own(bad_dir)

    with pytest.raises(FileNotFoundError):
        load_chessred(tmp_path / "missing_dir")


def test_make_squares_memmap_and_game_split(tmp_path: Path) -> None:
    own_dir = _write_own_dataset(tmp_path / "raw", num_games=4)
    samples = load_own(own_dir)

    grouped = split_by_game(samples, ratios=(0.5, 0.25, 0.25), seed=123)
    train_g = {s.game_id for s in grouped["train"]}
    val_g = {s.game_id for s in grouped["val"]}
    test_g = {s.game_id for s in grouped["test"]}
    assert train_g.isdisjoint(val_g)
    assert train_g.isdisjoint(test_g)
    assert val_g.isdisjoint(test_g)

    out_dir = tmp_path / "squares"
    counts = make_squares(
        samples,
        out_dir=out_dir,
        margin=0.15,
        extra_top=0.1,
        board_size=128,
        tile_size=64,
        seed=123,
        split_ratios=(0.5, 0.25, 0.25),
    )
    assert sum(counts.values()) == 4 * 64
    for split_name, n in counts.items():
        if n == 0:
            continue
        x = np.load(out_dir / f"x_{split_name}.npy", mmap_mode="r")
        y = np.load(out_dir / f"y_{split_name}.npy", mmap_mode="r")
        meta = json.loads((out_dir / f"meta_{split_name}.json").read_text(encoding="utf-8"))
        assert x.shape == (n, 64, 64, 3) and x.dtype == np.uint8
        assert y.shape == (n,) and y.dtype == np.uint8
        assert len(meta) == n


def test_trainer_config_dry_run_and_freeze(tmp_path: Path) -> None:
    cfg_none = _write_cfg(
        tmp_path / "none.yaml",
        name="exp_none",
        model={"activation": "gelu", "freeze": "none", "freeze_n": 0},
        train={"loss": "focal", "out_dir": str(tmp_path / "runs" / "none")},
    )
    cfg_frozen = _write_cfg(
        tmp_path / "frozen.yaml",
        name="exp_frozen",
        model={"activation": "silu", "freeze": "all_but_head", "freeze_n": 0},
        train={"loss": "label_smoothing", "out_dir": str(tmp_path / "runs" / "frozen")},
    )

    res_none = dry_run_config(cfg_none)
    res_frozen = run_experiment(cfg_frozen, dry_run=True, save_metrics=True)

    assert res_none["dry_run"] is True
    assert res_none["device"] == "cpu"
    assert res_none["num_params"] == res_none["trainable_params"] > 0
    assert res_frozen["trainable_params"] < res_frozen["num_params"]
    assert (tmp_path / "runs" / "frozen" / "metrics.json").is_file()

    cfg_bad_loss = _write_cfg(tmp_path / "bad_loss.yaml", train={"loss": "not_a_loss"})
    with pytest.raises(ValueError, match="Unknown loss"):
        dry_run_config(cfg_bad_loss)

    called: list[Path] = []

    def _fake_train(p: str | Path) -> dict[str, object]:
        called.append(Path(p))
        return {
            "config_name": "custom",
            "seed": 1,
            "class_accuracy": [0.9, 0.8, 0.85],
            "ms_per_square": 0.5,
            "num_params": 1000,
        }

    res_custom = run_experiment(cfg_none, dry_run=False, execute_fn=_fake_train)
    assert called == [cfg_none]
    assert res_custom["dry_run"] is False
    assert res_custom["config_name"] == "custom"


def test_experiment_runner_and_comparison(tmp_path: Path) -> None:
    cfg_a = _write_cfg(
        tmp_path / "a.yaml",
        name="relu_ce",
        seed=1,
        model={"activation": "relu"},
        train={"loss": "ce", "out_dir": str(tmp_path / "runs" / "a")},
    )
    cfg_b = _write_cfg(
        tmp_path / "b.yaml",
        name="mish_focal",
        seed=2,
        model={"activation": "mish"},
        train={"loss": "focal", "out_dir": str(tmp_path / "runs" / "b")},
    )

    dry_results = run_experiments([cfg_a, cfg_b], dry_run=True, save_metrics=True)
    assert len(dry_results) == 2
    loaded = load_metrics([tmp_path / "runs"])
    assert len(loaded) == 2

    # Kiểm tra sắp xếp theo mean_acc giảm dần trong bảng Markdown
    scored = [
        {
            "config_name": "low_acc",
            "seed": 1,
            "class_accuracy": [0.5, 0.5, 0.5],
            "ms_per_square": 0.4,
            "num_params": 5000,
            "dry_run": False,
        },
        {
            "config_name": "high_acc",
            "seed": 2,
            "class_accuracy": [0.9, 0.9, 0.9],
            "ms_per_square": 0.6,
            "num_params": 6000,
            "dry_run": False,
        },
    ]
    table = compare_experiments(scored)
    lines = table.splitlines()
    assert lines[0].startswith("| config |")
    assert "high_acc" in lines[2]
    assert "low_acc" in lines[3]
    assert len(compare_experiments([]).splitlines()) == 2
