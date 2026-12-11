"""Đánh giá độc lập một checkpoint SquareNet trên tập val hoặc test."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from chessvision.live import load_model_checkpoint
from chessvision.train import SquareMemmapDataset, _square_name, extract_meta_records
from experiments.sequence_eval import sequence_move_accuracy


def _evaluate_sequence(
    probs_flat: np.ndarray,
    meta: Any,
    split: str,
) -> tuple[dict[str, float | int] | None, str | None]:
    """Tính sequence_move_accuracy nếu meta có danh sách images đủ fen và move_index."""
    images = meta.get("images") if isinstance(meta, Mapping) else None
    if not isinstance(images, list) or not images:
        return None, f"Skipped sequence_move_accuracy on {split}: missing 'images' in meta_{split}.json"

    missing: list[str] = []
    if not all(isinstance(img, Mapping) and isinstance(img.get("fen"), str) and img["fen"].strip() for img in images):
        missing.append("fen")
    if not all(
        isinstance(img, Mapping)
        and img.get("move_index") is not None
        and not isinstance(img.get("move_index"), bool)
        for img in images
    ):
        missing.append("move_index")
    if not all(isinstance(img, Mapping) and img.get("game_id") is not None for img in images):
        missing.append("game_id")
    if missing:
        return (
            None,
            f"Skipped sequence_move_accuracy on {split}: missing {', '.join(missing)} in meta_{split}.json",
        )

    probs_3d = np.empty((len(images), 64, 3), dtype=np.float64)
    for i, img in enumerate(images):
        start = int(img.get("start_index", i * 64))
        end = start + 64
        if start < 0 or end > len(probs_flat):
            return (
                None,
                f"Skipped sequence_move_accuracy on {split}: square slice [{start}:{end}] out of range ({len(probs_flat)})",
            )
        probs_3d[i] = probs_flat[start:end]

    return sequence_move_accuracy(probs_3d, images), None


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    squares_dir: str | Path,
    split: str = "test",
    *,
    batch_size: int = 128,
    device: str | None = None,
) -> dict[str, Any]:
    """Nạp checkpoint, chạy suy luận trên split và trả dict kết quả đánh giá."""
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model_checkpoint(checkpoint_path, device=resolved_device)
    model.eval()

    ds = SquareMemmapDataset(squares_dir, split, augment=False)
    loader = DataLoader(ds, batch_size=max(1, batch_size), shuffle=False, num_workers=0)

    probs_parts: list[np.ndarray] = []
    targets_parts: list[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb.to(resolved_device))
            probs_parts.append(torch.softmax(logits, dim=1).cpu().numpy())
            targets_parts.append(yb.numpy())

    probs_flat = np.concatenate(probs_parts, axis=0) if probs_parts else np.empty((0, 3), dtype=np.float32)
    targets = np.concatenate(targets_parts, axis=0) if targets_parts else np.empty(0, dtype=np.int64)
    preds = probs_flat.argmax(axis=1) if len(probs_flat) > 0 else np.empty(0, dtype=np.int64)

    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(targets, preds):
        cm[int(t), int(p)] += 1

    total_squares = int(len(targets))
    overall_acc = float(np.trace(cm) / total_squares) if total_squares > 0 else 0.0
    class_acc = [float(cm[c, c] / cm[c].sum()) if cm[c].sum() > 0 else 0.0 for c in range(3)]

    # Tính tỉ lệ lỗi cho đủ 64 ô cờ (a1..h8)
    sq_err = np.zeros(64, dtype=int)
    sq_cnt = np.zeros(64, dtype=int)
    records = extract_meta_records(ds.meta)
    use_records = len(records) == total_squares and all("square" in r for r in records)
    for idx, (t, p) in enumerate(zip(targets, preds)):
        sq = int(records[idx]["square"]) if use_records else (idx % 64)
        sq_cnt[sq] += 1
        sq_err[sq] += int(t != p)
    per_square_error = {
        _square_name(sq): (float(sq_err[sq] / sq_cnt[sq]) if sq_cnt[sq] > 0 else 0.0)
        for sq in range(64)
    }

    seq_result, seq_reason = _evaluate_sequence(probs_flat, ds.meta, split)

    return {
        "checkpoint": str(checkpoint_path),
        "squares_dir": str(squares_dir),
        "split": split,
        "total_squares": total_squares,
        "overall_accuracy": overall_acc,
        "class_accuracy": class_acc,
        "confusion_matrix": cm.tolist(),
        "per_square_error": per_square_error,
        "sequence_move_accuracy": seq_result,
        "sequence_move_accuracy_reason": seq_reason,
    }


def format_summary(result: Mapping[str, Any]) -> str:
    """Định dạng khối tóm tắt ngắn gọn để in ra stdout."""
    ca = result["class_accuracy"]
    seq = result["sequence_move_accuracy"]
    if isinstance(seq, Mapping):
        seq_line = (
            f"sequence_move_accuracy: {seq['move_accuracy']:.4f} "
            f"(pairs={seq['pairs']}, skipped={seq['skipped']})"
        )
    else:
        seq_line = f"sequence_move_accuracy: null ({result['sequence_move_accuracy_reason']})"

    return "\n".join(
        [
            f"Checkpoint: {result['checkpoint']} | Split: {result['split']} | Squares: {result['total_squares']}",
            f"Overall acc: {result['overall_accuracy']:.4f} | Class acc (empty/white/black): {ca[0]:.4f} / {ca[1]:.4f} / {ca[2]:.4f}",
            f"Confusion matrix: {result['confusion_matrix']}",
            seq_line,
        ]
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a SquareNet checkpoint on val/test split.")
    parser.add_argument("--checkpoint", required=True, help="Path to model.pt checkpoint.")
    parser.add_argument("--squares_dir", required=True, help="Directory with x_{split}.npy, y_{split}.npy, meta_{split}.json.")
    parser.add_argument("--split", choices=("val", "test"), default="test", help="Dataset split to evaluate (default: test).")
    parser.add_argument("--out", default=None, help="Optional output JSON path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result = evaluate_checkpoint(args.checkpoint, args.squares_dir, split=args.split)
    print(format_summary(result))

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
