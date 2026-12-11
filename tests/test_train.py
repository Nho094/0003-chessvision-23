from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml
from numpy.lib.format import open_memmap

from chessvision.train import (
    SquareMemmapDataset,
    _resolve_squares_dirs,
    resolve_square_layout,
    resolve_squares_dirs,
    train,
)
from tools.adapters import ChessReDSample
from tools.make_squares import build_square_dataset


def _make_synthetic_image(path: Path, value: int = 150) -> None:
    img = np.full((128, 128, 3), value, dtype=np.uint8)
    img[:, :64, 0] = 200
    cv2.imwrite(str(path), img)


def test_train_aligns_with_make_squares_nhwc_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_path = tmp_path / "board.png"
    _make_synthetic_image(img_path)
    corners = np.array([[0, 0], [127, 0], [127, 127], [0, 127]], dtype=np.float32)

    samples = [
        ChessReDSample(
            image_id=1,
            image_path=img_path,
            fen="8/8/8/8/8/8/8/R6k",
            game_id=1,
            corners=corners,
            split="train",
        ),
        ChessReDSample(
            image_id=2,
            image_path=img_path,
            fen="8/8/8/8/8/8/8/R6k",
            game_id=2,
            corners=corners,
            split="val",
        ),
    ]
    squares_dir = tmp_path / "squares"
    build_square_dataset(samples, output_dir=squares_dir, board_size=128, tile_size=64)

    ds = SquareMemmapDataset(squares_dir, "train", augment=False)
    assert ds.layout == "NHWC"
    x0, y0 = ds[0]
    assert x0.shape == (3, 64, 64)
    assert x0.dtype == torch.float32
    assert float(x0.min()) >= 0.0 and float(x0.max()) <= 1.0
    assert int(y0) == 1  # a1 = White Rook

    monkeypatch.delenv("CHESS_SQUARES_DIR", raising=False)
    out_dir = tmp_path / "run"
    cfg_path = tmp_path / "cfg.yaml"
    cfg = {
        "name": "nhwc_smoke",
        "seed": 11,
        "device": "cpu",
        "data": {"squares_dir": str(squares_dir)},
        "model": {"backbone": "small_cnn", "activation": "relu", "freeze": "none", "freeze_n": 0},
        "train": {
            "epochs": 1,
            "batch_size": 32,
            "lr": 1e-3,
            "loss": "ce",
            "augment": False,
            "num_workers": 0,
            "out_dir": str(out_dir),
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    metrics = train(cfg_path)
    assert metrics["layout"] == "NHWC"
    assert len(metrics["per_square_error"]) == 64
    assert (out_dir / "model.pt").is_file()
    assert (out_dir / "metrics.json").is_file()


def test_nchw_and_nhwc_memmaps_produce_identical_tensors(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    raw_nhwc = rng.integers(0, 256, size=(4, 64, 64, 3), dtype=np.uint8)
    raw_nchw = np.transpose(raw_nhwc, (0, 3, 1, 2))
    labels = np.array([0, 1, 2, 1], dtype=np.uint8)

    nhwc_dir = tmp_path / "nhwc"
    nchw_dir = tmp_path / "nchw"
    nhwc_dir.mkdir()
    nchw_dir.mkdir()

    for directory, data, layout in (
        (nhwc_dir, raw_nhwc, "NHWC"),
        (nchw_dir, raw_nchw, "NCHW"),
    ):
        x_mm = open_memmap(directory / "x_train.npy", mode="w+", dtype=np.uint8, shape=data.shape)
        x_mm[:] = data
        x_mm.flush()
        y_mm = open_memmap(directory / "y_train.npy", mode="w+", dtype=np.uint8, shape=labels.shape)
        y_mm[:] = labels
        y_mm.flush()
        meta = {
            "split": "train",
            "layout": layout,
            "records": [{"square": i} for i in range(len(labels))],
        }
        (directory / "meta_train.json").write_text(json.dumps(meta), encoding="utf-8")

    ds_nhwc = SquareMemmapDataset(nhwc_dir, "train", augment=False)
    ds_nchw = SquareMemmapDataset(nchw_dir, "train", augment=False)
    assert ds_nhwc.layout == "NHWC"
    assert ds_nchw.layout == "NCHW"

    for i in range(len(labels)):
        t_nhwc, y_nhwc = ds_nhwc[i]
        t_nchw, y_nchw = ds_nchw[i]
        assert t_nhwc.shape == (3, 64, 64)
        assert t_nchw.shape == (3, 64, 64)
        assert t_nhwc.dtype == torch.float32
        assert t_nchw.dtype == torch.float32
        assert torch.allclose(t_nhwc, t_nchw)
        assert int(y_nhwc) == int(y_nchw)


def test_resolve_square_layout_inference_and_mismatch() -> None:
    assert resolve_square_layout((8, 64, 64, 3), None) == "NHWC"
    assert resolve_square_layout((8, 3, 64, 64), [{"square": 0}]) == "NCHW"
    assert resolve_square_layout((8, 64, 64, 3), {"layout": "HWC"}) == "NHWC"
    assert resolve_square_layout((8, 3, 64, 64), {"layout": "CHW"}) == "NCHW"

    with pytest.raises(ValueError, match="NCHW"):
        resolve_square_layout((8, 64, 64, 3), {"layout": "NCHW"})
    with pytest.raises(ValueError, match="NHWC"):
        resolve_square_layout((8, 3, 64, 64), {"layout": "NHWC"})
    with pytest.raises(ValueError, match="Unsupported"):
        resolve_square_layout((8, 64, 64, 3), {"layout": "BGR"})


def _write_tiny_squares(directory: Path, n: int = 8, seed: int = 0) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 256, size=(n, 64, 64, 3), dtype=np.uint8)
    y = np.array([i % 3 for i in range(n)], dtype=np.uint8)
    for split in ("train", "val"):
        xmm = open_memmap(directory / f"x_{split}.npy", mode="w+", dtype=np.uint8, shape=x.shape)
        xmm[:] = x
        xmm.flush()
        ymm = open_memmap(directory / f"y_{split}.npy", mode="w+", dtype=np.uint8, shape=y.shape)
        ymm[:] = y
        ymm.flush()
        meta = {
            "split": split,
            "layout": "NHWC",
            "records": [{"square": i % 64} for i in range(n)],
        }
        (directory / f"meta_{split}.json").write_text(json.dumps(meta), encoding="utf-8")


def test_train_losses_init_from_freeze_and_resolved_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CHESS_SQUARES_DIR", raising=False)
    sq_dir1 = tmp_path / "sq1"
    sq_dir2 = tmp_path / "sq2"
    _write_tiny_squares(sq_dir1, n=6, seed=1)
    _write_tiny_squares(sq_dir2, n=6, seed=2)

    # Run 1: base training with focal loss + deterministic seed check
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    base_cfg = {
        "name": "base_focal",
        "seed": 123,
        "device": "auto",
        "data": {"squares_dir": str(sq_dir1)},
        "model": {"backbone": "small_cnn", "activation": "gelu", "freeze": "none", "freeze_n": 0},
        "train": {
            "epochs": 1,
            "batch_size": 6,
            "optimizer": "adamw",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "loss": "focal",
            "focal_gamma": 2.0,
            "augment": False,
            "out_dir": str(out1),
        },
    }
    cfg1_path = tmp_path / "cfg1.yaml"
    cfg1_path.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")
    m1 = train(cfg1_path)

    base_cfg["train"]["out_dir"] = str(out2)
    cfg2_path = tmp_path / "cfg2.yaml"
    cfg2_path.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")
    train(cfg2_path)

    ckpt1 = torch.load(out1 / "model.pt", map_location="cpu", weights_only=True)
    ckpt2 = torch.load(out2 / "model.pt", map_location="cpu", weights_only=True)
    assert set(ckpt1.keys()) == {"state_dict", "model_config"}
    assert ckpt1["model_config"] == {
        "backbone": "small_cnn",
        "activation": "gelu",
        "freeze": "none",
        "freeze_n": 0,
        "num_classes": 3,
        "pretrained": False,
    }
    for k in ckpt1["state_dict"]:
        assert torch.equal(ckpt1["state_dict"][k], ckpt2["state_dict"][k])

    assert m1["device"] == "cpu"
    assert len(m1["class_accuracy"]) == 3
    assert np.array(m1["confusion_matrix"]).shape == (3, 3)
    assert m1["config"]["model"]["activation"] == "gelu"
    assert m1["config"]["train"]["optimizer"] == "adamw"
    assert m1["config"]["train"]["loss"] == "focal"
    assert m1["trainable_params"] == m1["num_params"]

    # Run 2: fine-tune from checkpoint with freeze=all_but_head, sgd, weighted_ce, multi-source
    ft_out = tmp_path / "ft_run"
    ft_cfg = {
        "name": "ft_weighted",
        "seed": 123,
        "device": "auto",
        "data": {"squares_dirs": [str(sq_dir1), str(sq_dir2)]},
        "model": {
            "backbone": "small_cnn",
            "activation": "gelu",
            "freeze": "all_but_head",
            "init_from": str(out1 / "model.pt"),
        },
        "train": {
            "epochs": 1,
            "batch_size": 6,
            "optimizer": "sgd",
            "lr": 1e-4,
            "loss": "weighted_ce",
            "class_weights": [1.0, 2.0, 2.0],
            "augment": False,
            "out_dir": str(ft_out),
        },
    }
    ft_cfg_path = tmp_path / "ft_cfg.yaml"
    ft_cfg_path.write_text(yaml.safe_dump(ft_cfg), encoding="utf-8")
    m_ft = train(ft_cfg_path)

    assert m_ft["trainable_params"] < m_ft["num_params"]
    assert m_ft["config"]["model"]["init_from"] == str(out1 / "model.pt")
    assert len(m_ft["config"]["data"]["squares_dirs"]) == 2
    assert (ft_out / "model.pt").is_file()
    assert (ft_out / "metrics.json").is_file()


def test_legacy_state_dict_checkpoint_and_expandvars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sq_dir = tmp_path / "sq"
    _write_tiny_squares(sq_dir, n=6, seed=7)
    out1 = tmp_path / "run1"
    cfg1 = {
        "name": "base",
        "seed": 1,
        "device": "cpu",
        "data": {"squares_dir": str(sq_dir)},
        "model": {"backbone": "small_cnn", "activation": "relu"},
        "train": {"epochs": 0, "batch_size": 6, "augment": False, "out_dir": str(out1)},
    }
    cfg1_path = tmp_path / "cfg1.yaml"
    cfg1_path.write_text(yaml.safe_dump(cfg1), encoding="utf-8")
    train(cfg1_path)

    # Lưu checkpoint dạng legacy (chỉ có state_dict)
    ckpt = torch.load(out1 / "model.pt", map_location="cpu", weights_only=True)
    legacy_path = tmp_path / "legacy.pt"
    torch.save(ckpt["state_dict"], legacy_path)

    monkeypatch.setenv("TEST_SQ_DIR", str(sq_dir))
    monkeypatch.setenv("TEST_OUT_DIR", str(tmp_path / "expanded_out"))
    monkeypatch.setenv("TEST_INIT_CKPT", str(legacy_path))
    cfg2 = {
        "name": "from_legacy",
        "seed": 1,
        "device": "cpu",
        "data": {"squares_dir": "$TEST_SQ_DIR"},
        "model": {"backbone": "small_cnn", "activation": "relu"},
        "train": {
            "epochs": 0,
            "batch_size": 6,
            "augment": False,
            "init_from": "$TEST_INIT_CKPT",
            "out_dir": "$TEST_OUT_DIR",
        },
    }
    cfg2_path = tmp_path / "cfg2.yaml"
    cfg2_path.write_text(yaml.safe_dump(cfg2), encoding="utf-8")
    metrics = train(cfg2_path)
    assert metrics["config"]["model"]["init_from"] == str(legacy_path)
    assert (tmp_path / "expanded_out" / "model.pt").is_file()


def test_resolve_squares_dirs_priority_and_expandvars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    yaml_dir = tmp_path / "from_yaml"
    other_dir = tmp_path / "other_yaml"
    env_dir = tmp_path / "from_env"
    monkeypatch.setenv("CHESS_SQUARES_DIR", str(env_dir))
    monkeypatch.setenv("YAML_SQ_VAR", str(yaml_dir))

    # Alias tương thích ngược
    assert _resolve_squares_dirs is resolve_squares_dirs

    # 1) squares_dirs ưu tiên cao nhất (hơn squares_dir và CHESS_SQUARES_DIR)
    assert resolve_squares_dirs(
        {
            "squares_dirs": ["${CHESS_SQUARES_DIR}/a", "$YAML_SQ_VAR"],
            "squares_dir": str(other_dir),
        }
    ) == [env_dir / "a", yaml_dir]

    # 2) squares_dir ưu tiên hơn CHESS_SQUARES_DIR và mở rộng ${CHESS_SQUARES_DIR}
    assert resolve_squares_dirs({"squares_dir": "${CHESS_SQUARES_DIR}/sub"}) == [env_dir / "sub"]
    assert resolve_squares_dirs({"squares_dir": "$YAML_SQ_VAR"}) == [yaml_dir]

    # 3) Không có trong YAML -> dùng CHESS_SQUARES_DIR
    assert resolve_squares_dirs({}) == [env_dir]

    # 4) Không có cả hai -> mặc định data/squares
    monkeypatch.delenv("CHESS_SQUARES_DIR", raising=False)
    assert resolve_squares_dirs({}) == [Path("data/squares")]


def test_val_split_num_classes_and_validation_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CHESS_SQUARES_DIR", raising=False)

    # 1) YAML không phải dict -> báo lỗi rõ ràng
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected YAML mapping"):
        train(bad_yaml)

    # 2) Thiếu x_train.npy -> báo lỗi nêu rõ đường dẫn đã tìm
    empty_dir = tmp_path / "empty_sq"
    empty_dir.mkdir()
    missing_cfg = tmp_path / "missing.yaml"
    missing_cfg.write_text(
        yaml.safe_dump({"device": "cpu", "data": {"squares_dir": str(empty_dir)}}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match=str(empty_dir / "x_train.npy")):
        train(missing_cfg)

    # 3) weighted_ce với class_weights=null -> ValueError
    sq_dir = tmp_path / "sq"
    _write_tiny_squares(sq_dir, n=6, seed=3)
    wce_cfg = tmp_path / "wce.yaml"
    wce_cfg.write_text(
        yaml.safe_dump(
            {
                "device": "cpu",
                "data": {"squares_dir": str(sq_dir)},
                "train": {"epochs": 0, "loss": "weighted_ce", "class_weights": None},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="class_weights"):
        train(wce_cfg)

    # 4) data.val_split đọc từ YAML + confusion matrix theo model.num_classes
    rng = np.random.default_rng(9)
    x_test = rng.integers(0, 256, size=(4, 64, 64, 3), dtype=np.uint8)
    y_test = np.array([0, 1, 2, 3], dtype=np.uint8)
    xmm = open_memmap(sq_dir / "x_custom_val.npy", mode="w+", dtype=np.uint8, shape=x_test.shape)
    xmm[:] = x_test
    xmm.flush()
    ymm = open_memmap(sq_dir / "y_custom_val.npy", mode="w+", dtype=np.uint8, shape=y_test.shape)
    ymm[:] = y_test
    ymm.flush()

    out_custom = tmp_path / "custom_out"
    custom_cfg = tmp_path / "custom.yaml"
    custom_cfg.write_text(
        yaml.safe_dump(
            {
                "device": "cpu",
                "data": {"squares_dir": str(sq_dir), "val_split": "custom_val"},
                "model": {"backbone": "small_cnn", "num_classes": 4},
                "train": {"epochs": 1, "batch_size": 4, "augment": False, "out_dir": str(out_custom)},
            }
        ),
        encoding="utf-8",
    )
    metrics = train(custom_cfg)
    assert metrics["config"]["data"]["val_split"] == "custom_val"
    assert np.array(metrics["confusion_matrix"]).shape == (4, 4)
    assert len(metrics["class_accuracy"]) == 4


def test_best_checkpoint_and_early_stopping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import chessvision.train as train_mod

    sq_dir = tmp_path / "sq_es"
    _write_tiny_squares(sq_dir, n=6, seed=17)

    # Giả lập val_loss cải thiện ở epoch 2 rồi xấu dần ở epoch 3, 4 -> dừng ở epoch 4 với patience=2
    loss_schedule = [0.9, 0.4, 0.6, 0.7, 0.8]
    real_evaluate = train_mod._evaluate
    snapshots: dict[int, dict[str, torch.Tensor]] = {}
    eval_calls = 0

    def fake_evaluate(model, loader, criterion, device, *, use_amp=False):
        nonlocal eval_calls
        eval_calls += 1
        _, val_acc, class_acc, cm, preds, targets, elapsed_ms = real_evaluate(
            model, loader, criterion, device, use_amp=use_amp
        )
        if eval_calls <= len(loss_schedule):
            snapshots[eval_calls] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            fake_loss = loss_schedule[eval_calls - 1]
        else:
            # Lần gọi cuối cùng sau vòng lặp để đánh giá lại model.pt tốt nhất
            fake_loss = 0.4
        return fake_loss, val_acc, class_acc, cm, preds, targets, elapsed_ms

    monkeypatch.setattr(train_mod, "_evaluate", fake_evaluate)

    out_dir = tmp_path / "run_es"
    cfg_path = tmp_path / "es.yaml"
    cfg = {
        "name": "es_test",
        "seed": 5,
        "device": "cpu",
        "data": {"squares_dir": str(sq_dir)},
        "model": {"backbone": "small_cnn", "activation": "relu"},
        "train": {
            "epochs": 10,
            "batch_size": 6,
            "lr": 1e-2,
            "augment": False,
            "early_stopping": {"patience": 2},
            "out_dir": str(out_dir),
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    metrics = train(cfg_path)

    assert metrics["best_epoch"] == 2
    assert metrics["best_val_loss"] == pytest.approx(0.4)
    assert metrics["epochs_run"] == 4
    assert metrics["config"]["train"]["early_stopping"]["patience"] == 2

    saved_metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved_metrics["best_epoch"] == 2
    assert saved_metrics["best_val_loss"] == pytest.approx(0.4)
    assert saved_metrics["epochs_run"] == 4

    # Kiểm tra model.pt lưu đúng trọng số của epoch 2, không phải epoch 4
    ckpt = torch.load(out_dir / "model.pt", map_location="cpu", weights_only=True)
    assert set(ckpt.keys()) == {"state_dict", "model_config"}
    for k, v in snapshots[2].items():
        assert torch.equal(ckpt["state_dict"][k], v)
    assert any(not torch.equal(ckpt["state_dict"][k], snapshots[4][k]) for k in snapshots[4])

    # Kiểm tra patience=0 tắt early stopping và chạy đủ toàn bộ số epoch
    eval_calls = 0
    snapshots.clear()
    loss_schedule[:] = [0.5, 0.6, 0.7, 0.8]
    out_no_es = tmp_path / "run_no_es"
    cfg["train"]["epochs"] = 4
    cfg["train"]["early_stopping"] = {"patience": 0}
    cfg["train"]["out_dir"] = str(out_no_es)
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    metrics_no_es = train(cfg_path)
    assert metrics_no_es["best_epoch"] == 1
    assert metrics_no_es["epochs_run"] == 4
    ckpt_no_es = torch.load(out_no_es / "model.pt", map_location="cpu", weights_only=True)
    for k, v in snapshots[1].items():
        assert torch.equal(ckpt_no_es["state_dict"][k], v)
