"""Unit tests CPU cho experiments/eval_checkpoint.py."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import numpy as np
import torch

from chessvision.model import build_model
from experiments.eval_checkpoint import evaluate_checkpoint, main


def _board_to_labels(board: chess.Board) -> np.ndarray:
    """Chuyển trạng thái bàn cờ thành nhãn 3 lớp (0=trống, 1=trắng, 2=đen) cho 64 ô."""
    labels = np.zeros(64, dtype=np.int64)
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece is not None:
            labels[sq] = 1 if piece.color == chess.WHITE else 2
    return labels


def _make_dummy_checkpoint(run_dir: Path) -> Path:
    """Tạo checkpoint small_cnn nhẹ trên CPU để test mà không huấn luyện."""
    torch.manual_seed(0)
    model_cfg = {
        "backbone": "small_cnn",
        "activation": "relu",
        "freeze": "none",
        "freeze_n": 0,
        "num_classes": 3,
        "imagenet_norm": False,
    }
    model = build_model(model_cfg)
    ckpt_path = run_dir / "model.pt"
    torch.save({"state_dict": model.state_dict(), "model_config": model_cfg}, ckpt_path)
    return ckpt_path


def _make_synthetic_split(
    squares_dir: Path,
    split: str,
    *,
    with_images: bool,
) -> None:
    """Tạo dữ liệu tổng hợp 2 khung hình (128 ô) từ thế xuất phát -> e2e4."""
    b0 = chess.Board()
    b1 = b0.copy()
    b1.push_uci("e2e4")

    y = np.concatenate([_board_to_labels(b0), _board_to_labels(b1)], axis=0)
    rng = np.random.default_rng(42)
    x = rng.integers(0, 256, size=(128, 64, 64, 3), dtype=np.uint8)

    np.save(squares_dir / f"x_{split}.npy", x)
    np.save(squares_dir / f"y_{split}.npy", y)

    records = [
        {"image_id": i // 64, "game_id": "g1", "square": i % 64}
        for i in range(128)
    ]
    meta: dict[str, object] = {"layout": "NHWC", "records": records}
    if with_images:
        meta["images"] = [
            {"image_id": 0, "game_id": "g1", "move_index": 0, "fen": b0.fen(), "start_index": 0},
            {"image_id": 1, "game_id": "g1", "move_index": 1, "fen": b1.fen(), "start_index": 64},
        ]
    (squares_dir / f"meta_{split}.json").write_text(json.dumps(meta), encoding="utf-8")


def test_eval_checkpoint_with_sequence_metadata(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ckpt_path = _make_dummy_checkpoint(run_dir)

    squares_dir = tmp_path / "squares"
    squares_dir.mkdir()
    _make_synthetic_split(squares_dir, "test", with_images=True)

    result = evaluate_checkpoint(ckpt_path, squares_dir, split="test", device="cpu")

    assert result["split"] == "test"
    assert result["total_squares"] == 128
    assert len(result["class_accuracy"]) == 3
    assert all(0.0 <= acc <= 1.0 for acc in result["class_accuracy"])

    cm = result["confusion_matrix"]
    assert len(cm) == 3 and all(len(row) == 3 for row in cm)
    assert sum(sum(row) for row in cm) == 128

    pse = result["per_square_error"]
    assert len(pse) == 64
    assert "a1" in pse and "h8" in pse
    assert all(0.0 <= err <= 1.0 for err in pse.values())

    seq = result["sequence_move_accuracy"]
    assert isinstance(seq, dict)
    assert seq["pairs"] == 1
    assert seq["skipped"] == 0
    assert 0.0 <= seq["move_accuracy"] <= 1.0
    assert result["sequence_move_accuracy_reason"] is None


def test_eval_checkpoint_without_images_metadata(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ckpt_path = _make_dummy_checkpoint(run_dir)

    squares_dir = tmp_path / "squares"
    squares_dir.mkdir()
    _make_synthetic_split(squares_dir, "val", with_images=False)

    result = evaluate_checkpoint(ckpt_path, squares_dir, split="val", device="cpu")

    assert result["split"] == "val"
    assert result["total_squares"] == 128
    assert len(result["per_square_error"]) == 64
    assert result["sequence_move_accuracy"] is None
    assert isinstance(result["sequence_move_accuracy_reason"], str)
    assert "images" in result["sequence_move_accuracy_reason"]


def test_eval_checkpoint_cli_out_and_preserves_metrics_json(
    tmp_path: Path, capsys
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ckpt_path = _make_dummy_checkpoint(run_dir)
    sentinel_metrics = {"sentinel": True, "val_accuracy": 0.99}
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps(sentinel_metrics), encoding="utf-8")

    squares_dir = tmp_path / "squares"
    squares_dir.mkdir()
    _make_synthetic_split(squares_dir, "test", with_images=True)

    out_path = tmp_path / "eval_out" / "test_eval.json"
    rc = main(
        [
            "--checkpoint",
            str(ckpt_path),
            "--squares_dir",
            str(squares_dir),
            "--split",
            "test",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0

    captured = capsys.readouterr()
    assert "Checkpoint:" in captured.out
    assert "sequence_move_accuracy:" in captured.out

    assert out_path.is_file()
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["total_squares"] == 128
    assert len(written["per_square_error"]) == 64
    assert written["sequence_move_accuracy"]["pairs"] == 1

    # Không bao giờ ghi đè metrics.json của run
    assert json.loads(metrics_path.read_text(encoding="utf-8")) == sentinel_metrics
