"""Đánh giá pipeline nhận diện nước cờ trên video có sẵn mà không cần Tkinter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Callable

import chess
import chess.pgn
import cv2
import numpy as np

from chessvision.board_warp import BoardCalibration, load_calibration, save_calibration
from chessvision.decoder import MoveDecoder
from chessvision.live import LivePipeline, _select_corners_interactive, load_model_checkpoint


def load_reference_moves(pgn_path: str | Path) -> list[chess.Move]:
    """Đọc danh sách nước đi chuẩn từ file PGN."""
    path = Path(pgn_path)
    with path.open("r", encoding="utf-8") as fh:
        game = chess.pgn.read_game(fh)
    if game is None:
        raise ValueError(f"No PGN game found in {path}")
    return list(game.mainline_moves())


def compute_first_divergence_ply(
    predicted: list[chess.Move],
    reference: list[chess.Move],
) -> int:
    """Đếm số ply khớp liên tiếp từ đầu ván trước lần sai hoặc thiếu đầu tiên."""
    matched = 0
    for pred, ref in zip(predicted, reference):
        if pred != ref:
            break
        matched += 1
    return matched


def evaluate_video(
    video_path: str | Path,
    calibration_path: str | Path,
    checkpoint_path: str | Path | None = None,
    pgn_path: str | Path | None = None,
    stride: int = 3,
    start_sec: float | None = None,
    end_sec: float | None = None,
    out_path: str | Path | None = None,
    pipeline: LivePipeline | None = None,
    select_corners_fn: Callable[[np.ndarray], BoardCalibration | None] = _select_corners_interactive,
    device: str = "cpu",
    fen: str | None = None,
    margin_threshold: float = 1.0,
) -> dict[str, Any]:
    """Chạy LivePipeline trên các khung lấy mẫu từ video và xuất báo cáo JSON."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if start_sec is not None and end_sec is not None and start_sec > end_sec:
        raise ValueError(f"start_sec ({start_sec}) must be <= end_sec ({end_sec})")

    vid_path = Path(video_path)
    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        cap.release()
        raise FileNotFoundError(f"Failed to open video: {vid_path}")

    cal_file = Path(calibration_path)
    calibration = load_calibration(cal_file) if cal_file.is_file() else None
    ref_moves = load_reference_moves(pgn_path) if pgn_path is not None else None

    if pipeline is None:
        if checkpoint_path is None:
            cap.release()
            raise ValueError("checkpoint_path is required when pipeline is not provided")
        model = load_model_checkpoint(checkpoint_path, device=device)
        decoder = MoveDecoder(margin_threshold=margin_threshold)
        pipeline = LivePipeline(
            model=model,
            calibration=calibration,
            decoder=decoder,
            device=device,
            start_fen=fen,
        )
    else:
        if calibration is not None and pipeline.calibration is None:
            pipeline.set_calibration(calibration)
        if fen is not None:
            pipeline.start_fen = fen
            pipeline.board = chess.Board(fen)

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0.0:
        fps = 30.0

    recognized_moves: list[dict[str, Any]] = []
    frames_processed = 0
    uncertain_count = 0
    lost_count = 0
    hand_occluded_frames = 0
    total_proc_time = 0.0

    resync_board = chess.Board(fen if fen is not None else pipeline.start_fen)
    resync_idx = 0
    resync_correct = 0
    last_resync_probs: np.ndarray | None = None

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            timestamp_sec = frame_idx / fps
            if start_sec is not None and timestamp_sec < start_sec:
                frame_idx += 1
                continue
            if end_sec is not None and timestamp_sec > end_sec:
                break

            # Nếu chưa có calibration.json thì chọn 4 góc trên khung đầu tiên có timestamp >= start_sec và lưu lại
            if pipeline.calibration is None:
                new_cal = select_corners_fn(frame)
                if new_cal is None:
                    raise RuntimeError("Calibration cancelled by user")
                save_calibration(new_cal, cal_file)
                pipeline.set_calibration(new_cal)

            if (frame_idx % stride) != 0:
                frame_idx += 1
                continue

            t0 = time.perf_counter()
            result = pipeline.process_frame(frame, timestamp=timestamp_sec)
            total_proc_time += time.perf_counter() - t0
            frames_processed += 1

            if result.status == "uncertain":
                uncertain_count += 1
            if result.status == "lost":
                lost_count += 1
            if result.status == "hand" or (result.track is not None and result.track.hand_detected):
                hand_occluded_frames += 1

            step_moves = (
                result.moves
                if result.moves
                else ((result.move,) if result.move is not None else ())
            )
            if step_moves:
                margin = (
                    float(result.track.decode.margin)
                    if result.track is not None and result.track.decode is not None
                    else 0.0
                )
                for _ in step_moves:
                    pipeline.board.pop()
                for mv in step_moves:
                    san = pipeline.board.san(mv)
                    pipeline.board.push(mv)
                    recognized_moves.append(
                        {
                            "ply": len(recognized_moves) + 1,
                            "timestamp_sec": round(timestamp_sec, 4),
                            "uci": mv.uci(),
                            "san": san,
                            "margin": margin,
                            "status": result.status,
                        }
                    )

            # Đánh giá resync_accuracy: đồng bộ lại bàn cờ theo nước chuẩn để lỗi không lan truyền
            if (
                ref_moves is not None
                and resync_idx < len(ref_moves)
                and result.track is not None
                and result.track.stable
                and not result.track.hand_detected
                and len(result.track.changed_squares) > 0
                and result.track.probs is not None
            ):
                if last_resync_probs is None or not np.allclose(result.track.probs, last_resync_probs):
                    resync_dec = pipeline.decoder.decode(resync_board, result.track.probs)
                    if resync_dec.status != "no_change":
                        if resync_dec.status == "ok" and resync_dec.move == ref_moves[resync_idx]:
                            resync_correct += 1
                        resync_board.push(ref_moves[resync_idx])
                        resync_idx += 1
                        last_resync_probs = result.track.probs.copy()

            frame_idx += 1
    finally:
        cap.release()

    avg_ms = (total_proc_time * 1000.0 / frames_processed) if frames_processed > 0 else 0.0
    report: dict[str, Any] = {
        "video": str(vid_path),
        "frames_processed": frames_processed,
        "moves": recognized_moves,
        "predicted_pgn": str(chess.pgn.Game.from_board(pipeline.board)),
        "uncertain_count": uncertain_count,
        "lost_count": lost_count,
        "hand_occluded_frames": hand_occluded_frames,
        "total_processing_time_sec": round(total_proc_time, 6),
        "avg_ms_per_frame": round(avg_ms, 3),
    }

    if ref_moves is not None:
        pred_moves = list(pipeline.board.move_stack)
        report["reference_moves_count"] = len(ref_moves)
        report["first_divergence_ply"] = compute_first_divergence_ply(pred_moves, ref_moves)
        report["resync_accuracy"] = (
            round(resync_correct / len(ref_moves), 6) if ref_moves else 1.0
        )

    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def _format_summary(report: dict[str, Any]) -> str:
    """Tạo đúng một dòng tóm tắt ngắn gọn cho kết quả đánh giá video."""
    base = (
        f"moves={len(report['moves'])} "
        f"frames={report['frames_processed']} "
        f"avg_ms={report['avg_ms_per_frame']:.2f} "
        f"uncertain={report['uncertain_count']} "
        f"lost={report['lost_count']} "
        f"hand={report['hand_occluded_frames']}"
    )
    if "first_divergence_ply" in report:
        return (
            f"{base} "
            f"first_div={report['first_divergence_ply']} "
            f"resync_acc={report['resync_accuracy']:.3f}"
        )
    return base


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Điểm vào CLI cho công cụ đánh giá video."""
    parser = argparse.ArgumentParser(description="Evaluate ChessVision LivePipeline on a video")
    parser.add_argument("--video", required=True, help="Path to input video file")
    parser.add_argument("--checkpoint", required=True, help="Path to trained SquareNet checkpoint")
    parser.add_argument(
        "--calibration",
        default="calibration.json",
        help="Calibration JSON path (created interactively on first frame if missing)",
    )
    parser.add_argument("--pgn", default=None, help="Optional reference PGN path")
    parser.add_argument("--stride", type=int, default=3, help="Sample every N-th frame (default: 3)")
    parser.add_argument("--start_sec", type=float, default=None, help="Optional start time in seconds")
    parser.add_argument("--end_sec", type=float, default=None, help="Optional end time in seconds")
    parser.add_argument("--out", default="eval_video.json", help="Output JSON report path")
    parser.add_argument("--fen", default=None, help="Optional starting FEN for the board")
    parser.add_argument(
        "--margin-threshold",
        type=float,
        default=1.0,
        help="MoveDecoder margin threshold (default: 1.0)",
    )
    args = parser.parse_args(argv)

    report = evaluate_video(
        video_path=args.video,
        calibration_path=args.calibration,
        checkpoint_path=args.checkpoint,
        pgn_path=args.pgn,
        stride=args.stride,
        start_sec=args.start_sec,
        end_sec=args.end_sec,
        out_path=args.out,
        fen=args.fen,
        margin_threshold=args.margin_threshold,
    )
    print(_format_summary(report))
    return report


if __name__ == "__main__":
    main()
