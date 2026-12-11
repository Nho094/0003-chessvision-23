"""Kiểm thử CPU-only cho công cụ đánh giá video tools/eval_video.py."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import chess.pgn
import cv2
import numpy as np
import pytest
import torch

from chessvision.board_warp import BoardCalibration, save_calibration
from chessvision.board_view import render_board_image
from chessvision.decoder import DecodeResult
from chessvision.live import LiveFrameResult, LivePipeline
from chessvision.model import ModelConfig, build_model
from chessvision.tracker import TrackResult
from tools.eval_video import evaluate_video, main


def _fake_board_classifier(batch: torch.Tensor) -> np.ndarray:
    """Phân loại ô từ ảnh render_board_image theo độ sáng vùng tâm (0=trống, 1=trắng, 2=đen)."""
    n = batch.shape[0]
    probs = np.full((n, 3), 0.01, dtype=np.float32)
    for i in range(n):
        center = batch[i, :, 16:48, 16:48]
        brightness = center.mean(dim=0)
        dark_ratio = float((brightness < 0.28).float().mean())
        bright_ratio = float((brightness > 0.95).float().mean())
        if dark_ratio > 0.25:
            cls = 2
        elif bright_ratio > 0.25:
            cls = 1
        else:
            cls = 0
        probs[i, cls] = 0.98
    return probs


def _write_synthetic_game_video(
    video_path: Path,
    uci_moves: list[str],
    frames_per_state: int = 6,
    fps: float = 10.0,
    include_hand: bool = False,
) -> None:
    """Tạo video tổng hợp ngắn từ chuỗi nước đi UCI bằng board_view."""
    size = 512
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (size, size),
    )
    assert writer.isOpened(), "Failed to open OpenCV VideoWriter"

    board = chess.Board()
    try:
        # Khung ban đầu
        start_img = render_board_image(board, size=size)
        for _ in range(frames_per_state):
            writer.write(start_img)

        for idx, uci in enumerate(uci_moves):
            if include_hand and idx == 1:
                hand_img = render_board_image(board, size=size).copy()
                # Vẽ vùng tay che lớn (>10 ô)
                cv2.rectangle(hand_img, (40, 40), (470, 470), (20, 20, 20), -1)
                for _ in range(2):
                    writer.write(hand_img)

            board.push_uci(uci)
            img = render_board_image(board, size=size)
            for _ in range(frames_per_state):
                writer.write(img)
    finally:
        writer.release()


def _write_pgn(pgn_path: Path, uci_moves: list[str]) -> None:
    board = chess.Board()
    for uci in uci_moves:
        board.push_uci(uci)
    game = chess.pgn.Game.from_board(board)
    pgn_path.write_text(str(game) + "\n", encoding="utf-8")


def _make_identity_calibration(cal_path: Path, size: int = 512) -> BoardCalibration:
    corners = np.array(
        [[0.0, 0.0], [float(size - 1), 0.0], [float(size - 1), float(size - 1)], [0.0, float(size - 1)]],
        dtype=np.float32,
    )
    cal = BoardCalibration(corners=corners, size=size)
    save_calibration(cal, cal_path)
    return cal


def _make_pipeline(cal: BoardCalibration, classify_fn=_fake_board_classifier) -> LivePipeline:
    model = build_model(ModelConfig(backbone="small_cnn"))
    pipeline = LivePipeline(model=model, calibration=cal, device="cpu")
    pipeline._classify_fn = classify_fn
    return pipeline


def test_eval_video_recognizes_moves_and_metrics(tmp_path: Path) -> None:
    uci_moves = ["e2e4", "e7e5", "g1f3", "b8c6"]
    video_path = tmp_path / "game.avi"
    pgn_path = tmp_path / "ref.pgn"
    cal_path = tmp_path / "calibration.json"
    out_path = tmp_path / "report.json"

    _write_synthetic_game_video(video_path, uci_moves, frames_per_state=6, fps=10.0, include_hand=True)
    _write_pgn(pgn_path, uci_moves)
    cal = _make_identity_calibration(cal_path)
    pipeline = _make_pipeline(cal)

    report = evaluate_video(
        video_path=video_path,
        calibration_path=cal_path,
        pgn_path=pgn_path,
        stride=2,
        out_path=out_path,
        pipeline=pipeline,
    )

    assert [m["uci"] for m in report["moves"]] == uci_moves
    assert [m["san"] for m in report["moves"]] == ["e4", "e5", "Nf3", "Nc6"]
    assert [m["ply"] for m in report["moves"]] == [1, 2, 3, 4]
    assert all(m["status"] == "ok" and m["margin"] > 0.0 for m in report["moves"])
    assert report["first_divergence_ply"] == 4
    assert report["resync_accuracy"] == pytest.approx(1.0)
    assert report["hand_occluded_frames"] >= 1
    assert report["uncertain_count"] == 0
    assert report["avg_ms_per_frame"] >= 0.0
    assert report["total_processing_time_sec"] >= 0.0

    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["first_divergence_ply"] == 4
    assert "1. e4 e5 2. Nf3 Nc6" in saved["predicted_pgn"]


def test_eval_video_divergence_and_resync_without_cascade(tmp_path: Path) -> None:
    video_moves = ["e2e4", "e7e5", "g1f3", "b8c6"]
    ref_moves = ["e2e4", "e7e5", "b1c3", "b8c6"]
    video_path = tmp_path / "game.avi"
    pgn_path = tmp_path / "ref.pgn"
    cal_path = tmp_path / "calibration.json"

    _write_synthetic_game_video(video_path, video_moves, frames_per_state=6, fps=10.0)
    _write_pgn(pgn_path, ref_moves)
    cal = _make_identity_calibration(cal_path)
    pipeline = _make_pipeline(cal)

    report = evaluate_video(
        video_path=video_path,
        calibration_path=cal_path,
        pgn_path=pgn_path,
        stride=2,
        pipeline=pipeline,
    )

    assert report["first_divergence_ply"] == 2
    assert report["resync_accuracy"] == pytest.approx(0.75)


def test_eval_video_omitted_pgn_and_cli_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    uci_moves = ["e2e4", "e7e5", "g1f3", "b8c6"]
    video_path = tmp_path / "game.avi"
    cal_path = tmp_path / "calibration.json"
    out_path = tmp_path / "no_pgn.json"

    _write_synthetic_game_video(video_path, uci_moves, frames_per_state=4, fps=10.0)
    cal = _make_identity_calibration(cal_path)
    pipeline = _make_pipeline(cal)

    report = evaluate_video(
        video_path=video_path,
        calibration_path=cal_path,
        pgn_path=None,
        stride=2,
        out_path=out_path,
        pipeline=pipeline,
    )

    assert "1. e4 e5 2. Nf3 Nc6" in report["predicted_pgn"]
    assert "first_divergence_ply" not in report
    assert "resync_accuracy" not in report
    assert out_path.is_file()

    # Kiểm tra CLI in đúng 1 dòng tóm tắt ngắn gọn
    monkeypatch.setattr("tools.eval_video.evaluate_video", lambda **_kwargs: report)
    main(
        [
            "--video",
            str(video_path),
            "--checkpoint",
            str(tmp_path / "dummy.pt"),
            "--calibration",
            str(cal_path),
            "--out",
            str(out_path),
        ]
    )
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 1
    assert "moves=4" in lines[0]
    assert "lost=0" in lines[0]


def test_eval_video_selects_corners_at_start_sec(tmp_path: Path) -> None:
    """Chọn 4 góc phải diễn ra trên khung đầu tiên có timestamp >= start_sec."""
    video_path = tmp_path / "intro.avi"
    cal_path = tmp_path / "calibration.json"
    size = 512
    fps = 10.0

    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (size, size))
    assert writer.isOpened()
    try:
        # 5 khung đầu (0.0s .. 0.4s) tối đen; khung từ 0.5s trở đi sáng trắng
        dark = np.zeros((size, size, 3), dtype=np.uint8)
        bright = np.full((size, size, 3), 240, dtype=np.uint8)
        for _ in range(5):
            writer.write(dark)
        for _ in range(5):
            writer.write(bright)
    finally:
        writer.release()

    captured_means: list[float] = []

    def _select_corners(frame: np.ndarray) -> BoardCalibration:
        captured_means.append(float(frame.mean()))
        corners = np.array(
            [[0.0, 0.0], [float(size - 1), 0.0], [float(size - 1), float(size - 1)], [0.0, float(size - 1)]],
            dtype=np.float32,
        )
        return BoardCalibration(corners=corners, size=size)

    model = build_model(ModelConfig(backbone="small_cnn"))
    pipeline = LivePipeline(model=model, calibration=None, device="cpu")
    pipeline._classify_fn = _fake_board_classifier

    evaluate_video(
        video_path=video_path,
        calibration_path=cal_path,
        stride=2,
        start_sec=0.5,
        pipeline=pipeline,
        select_corners_fn=_select_corners,
    )

    assert len(captured_means) == 1
    assert captured_means[0] > 200.0
    assert cal_path.is_file()


def test_eval_video_records_multi_move_and_lost_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Ghi nhận đủ mọi nước trong result.moves và đếm lost_count trong báo cáo + summary."""
    video_path = tmp_path / "short.avi"
    cal_path = tmp_path / "calibration.json"
    _write_synthetic_game_video(video_path, [], frames_per_state=3, fps=10.0)
    cal = _make_identity_calibration(cal_path)
    pipeline = _make_pipeline(cal)

    mv1 = chess.Move.from_uci("e2e4")
    mv2 = chess.Move.from_uci("e7e5")
    call_idx = 0

    def _fake_process_frame(_frame: np.ndarray, timestamp: float | None = None) -> LiveFrameResult:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            pipeline.board.push(mv1)
            pipeline.board.push(mv2)
            dec = DecodeResult(move=mv2, score=-1.0, margin=2.5, status="ok", moves=(mv1, mv2))
            track = TrackResult(
                stable=True,
                hand_detected=False,
                changed_squares=(12, 28, 52, 36),
                probs=None,
                decode=dec,
                status="ok",
                frame_diff=0.0,
            )
            return LiveFrameResult(
                warped=None,
                track=track,
                move=mv2,
                fen=pipeline.board.fen(),
                status="ok",
                fps=10.0,
                moves=(mv1, mv2),
            )
        return LiveFrameResult(
            warped=None,
            track=None,
            move=None,
            fen=pipeline.board.fen(),
            status="lost",
            fps=10.0,
            moves=(),
        )

    pipeline.process_frame = _fake_process_frame  # type: ignore[method-assign]

    report = evaluate_video(
        video_path=video_path,
        calibration_path=cal_path,
        stride=1,
        pipeline=pipeline,
    )

    assert [m["uci"] for m in report["moves"]] == ["e2e4", "e7e5"]
    assert [m["san"] for m in report["moves"]] == ["e4", "e5"]
    assert [m["ply"] for m in report["moves"]] == [1, 2]
    assert report["lost_count"] == 2

    monkeypatch.setattr("tools.eval_video.evaluate_video", lambda **_kwargs: report)
    main(["--video", str(video_path), "--checkpoint", str(tmp_path / "dummy.pt")])
    summary = capsys.readouterr().out.strip()
    assert "lost=2" in summary
    assert "moves=2" in summary


def test_eval_video_custom_fen_and_resync_board(tmp_path: Path) -> None:
    """--fen khởi tạo cả pipeline.board và resync_board từ thế cờ tùy chỉnh."""
    # Thế cờ sau 1. e4 e5
    start_board = chess.Board()
    start_board.push_uci("e2e4")
    start_board.push_uci("e7e5")
    custom_fen = start_board.fen()

    follow_moves = ["g1f3", "b8c6"]
    video_path = tmp_path / "midgame.avi"
    pgn_path = tmp_path / "midgame.pgn"
    cal_path = tmp_path / "calibration.json"

    size = 512
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (size, size))
    assert writer.isOpened()
    try:
        board = chess.Board(custom_fen)
        for _ in range(6):
            writer.write(render_board_image(board, size=size))
        for uci in follow_moves:
            board.push_uci(uci)
            for _ in range(6):
                writer.write(render_board_image(board, size=size))
    finally:
        writer.release()

    game = chess.pgn.Game()
    game.setup(custom_fen)
    node = game
    for uci in follow_moves:
        node = node.add_variation(chess.Move.from_uci(uci))
    pgn_path.write_text(str(game) + "\n", encoding="utf-8")

    cal = _make_identity_calibration(cal_path)
    pipeline = _make_pipeline(cal)

    report = evaluate_video(
        video_path=video_path,
        calibration_path=cal_path,
        pgn_path=pgn_path,
        stride=2,
        pipeline=pipeline,
        fen=custom_fen,
    )

    assert [m["uci"] for m in report["moves"]] == follow_moves
    assert report["first_divergence_ply"] == 2
    assert report["resync_accuracy"] == pytest.approx(1.0)


def test_eval_video_cli_fen_and_margin_threshold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI truyền --fen và --margin-threshold (mặc định 1.0) xuống MoveDecoder."""
    video_path = tmp_path / "tiny.avi"
    cal_path = tmp_path / "calibration.json"
    ckpt_path = tmp_path / "model.pt"
    _write_synthetic_game_video(video_path, [], frames_per_state=2, fps=10.0)
    _make_identity_calibration(cal_path)

    model = build_model(ModelConfig(backbone="small_cnn"))
    torch.save(
        {"state_dict": model.state_dict(), "model_config": {"backbone": "small_cnn"}},
        ckpt_path,
    )

    seen_thresholds: list[float] = []
    seen_fens: list[str | None] = []
    orig_init = LivePipeline.__init__

    def _spy_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        seen_thresholds.append(self.decoder.margin_threshold)
        seen_fens.append(kwargs.get("start_fen"))

    monkeypatch.setattr(LivePipeline, "__init__", _spy_init)

    custom_fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
    main(
        [
            "--video",
            str(video_path),
            "--checkpoint",
            str(ckpt_path),
            "--calibration",
            str(cal_path),
            "--out",
            str(tmp_path / "out.json"),
            "--fen",
            custom_fen,
            "--margin-threshold",
            "2.25",
        ]
    )

    assert seen_thresholds == [pytest.approx(2.25)]
    assert seen_fens == [custom_fen]

    # Kiểm tra giá trị mặc định của --margin-threshold là 1.0
    captured: dict[str, object] = {}

    def _fake_eval(**kwargs):
        captured.update(kwargs)
        return {
            "moves": [],
            "frames_processed": 0,
            "avg_ms_per_frame": 0.0,
            "uncertain_count": 0,
            "lost_count": 0,
            "hand_occluded_frames": 0,
        }

    monkeypatch.setattr("tools.eval_video.evaluate_video", _fake_eval)
    main(["--video", str(video_path), "--checkpoint", str(ckpt_path)])
    assert captured["margin_threshold"] == pytest.approx(1.0)
    assert captured["fen"] is None
