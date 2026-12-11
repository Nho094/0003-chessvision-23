from __future__ import annotations

from pathlib import Path
import threading
from typing import Any
import warnings

import chess
import cv2
import numpy as np
import pytest
import torch

from chessvision.board_warp import BoardCalibration
from chessvision.decoder import DecodeResult, MoveDecoder
from chessvision.live import (
    CameraError,
    CheckpointError,
    LiveFrameResult,
    LivePipeline,
    handle_key,
    load_model_checkpoint,
    lock_camera_controls,
    main,
    open_camera,
    read_frame,
    render_display,
    run_live,
)
from chessvision.model import SquareNet
from chessvision.tracker import FrameTracker, TrackResult


def _draw_board_frame(board: chess.Board, size: int = 512) -> np.ndarray:
    """Vẽ ảnh bàn cờ tổng hợp BGR 512x512: ô trống xám, quân trắng sáng, quân đen tối."""
    img = np.full((size, size, 3), 128, dtype=np.uint8)
    cell = size // 8
    for sq in chess.SQUARES:
        f = chess.square_file(sq)
        r = 7 - chess.square_rank(sq)
        x0, y0 = f * cell, r * cell
        piece = board.piece_at(sq)
        if piece is not None:
            color = (240, 240, 240) if piece.color == chess.WHITE else (15, 15, 15)
            cv2.circle(img, (x0 + cell // 2, y0 + cell // 2), cell // 3, color, -1)
    return img


class _CountingSquareNet(SquareNet):
    """SquareNet giả lập phân loại theo độ sáng trung bình và đếm số ô được suy luận."""

    def __init__(self) -> None:
        super().__init__(backbone="small_cnn", activation="relu")
        self.batch_sizes: list[int] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.batch_sizes.append(int(x.shape[0]))
        means = x.mean(dim=(1, 2, 3))
        logits = torch.zeros((x.shape[0], 3), dtype=torch.float32, device=x.device)
        # Sáng -> trắng (1), tối -> đen (2), trung bình -> trống (0)
        logits[:, 0] = 6.0 - 20.0 * torch.abs(means - 0.5)
        logits[:, 1] = 20.0 * (means - 0.52)
        logits[:, 2] = 20.0 * (0.48 - means)
        return logits


class _FakeCapture:
    def __init__(self, opened: bool = True, set_ok: bool = True, frame: np.ndarray | None = None) -> None:
        self._opened = opened
        self._set_ok = set_ok
        self._frame = frame
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def set(self, _prop: int, _value: float) -> bool:
        return self._set_ok

    def read(self) -> tuple[bool, np.ndarray | None]:
        return (self._frame is not None, self._frame)

    def release(self) -> None:
        self.released = True


def test_load_model_checkpoint_errors_and_success(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError, match="not found"):
        load_model_checkpoint(tmp_path / "missing.pt")

    bad_file = tmp_path / "corrupt.pt"
    bad_file.write_text("not a torch checkpoint", encoding="utf-8")
    with pytest.raises(CheckpointError):
        load_model_checkpoint(bad_file)

    model = SquareNet(backbone="small_cnn", activation="gelu")
    ckpt = tmp_path / "model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": {"backbone": "small_cnn", "activation": "gelu"},
        },
        ckpt,
    )
    loaded = load_model_checkpoint(ckpt)
    assert isinstance(loaded, SquareNet)
    assert not loaded.training
    assert loaded.activation_name == "gelu"


def test_camera_controls_and_error_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_unsupported = _FakeCapture(opened=True, set_ok=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        msgs = lock_camera_controls(fake_unsupported)
    assert len(msgs) == 2
    assert len(caught) == 2

    fake_supported = _FakeCapture(opened=True, set_ok=True)
    assert lock_camera_controls(fake_supported) == []

    monkeypatch.setattr(cv2, "VideoCapture", lambda _src: _FakeCapture(opened=False))
    with pytest.raises(CameraError, match="Failed to open camera"):
        open_camera(0)

    with pytest.raises(CameraError, match="Failed to read frame"):
        read_frame(_FakeCapture(opened=True, frame=None))


def test_live_pipeline_changed_squares_only_and_controls(tmp_path: Path) -> None:
    model = _CountingSquareNet()
    corners = np.array([[0, 0], [511, 0], [511, 511], [0, 511]], dtype=np.float32)
    cal = BoardCalibration(corners=corners, white_side="bottom", size=512)
    tracker = FrameTracker(stable_frames=2, change_threshold=10.0, noise_threshold=0.0)
    pipeline = LivePipeline(model=model, calibration=None, decoder=MoveDecoder(), tracker=tracker)

    board_ref = chess.Board()
    frame0 = _draw_board_frame(board_ref)

    res_uncal = pipeline.process_frame(frame0, timestamp=1.0)
    assert res_uncal.status == "no_calibration"
    assert model.batch_sizes == []

    pipeline.set_calibration(cal)
    # 2 khung ổn định đầu tiên -> phân loại 64 ô
    pipeline.process_frame(frame0, timestamp=1.1)
    res_init = pipeline.process_frame(frame0, timestamp=1.2)
    assert res_init.status == "no_change"
    assert model.batch_sizes == [64]

    # Khung giống hệt -> không gọi SquareNet
    res_same = pipeline.process_frame(frame0, timestamp=1.3)
    assert res_same.status == "no_change"
    assert model.batch_sizes == [64]

    # Đi nước e2e4 -> chỉ 2 ô thay đổi, SquareNet chỉ chạy trên 2 ô đó
    board_ref.push_uci("e2e4")
    frame1 = _draw_board_frame(board_ref)
    res_move = pipeline.process_frame(frame1, timestamp=1.4)
    assert res_move.status == "ok"
    assert res_move.move == chess.Move.from_uci("e2e4")
    assert pipeline.board.fen() == board_ref.fen()
    assert model.batch_sizes == [64, 2]

    # Kiểm tra các thao tác điều khiển ván cờ
    assert pipeline.undo_move() == chess.Move.from_uci("e2e4")
    assert pipeline.push_uci("d2d4") == chess.Move.from_uci("d2d4")
    pipeline.flip_board()
    assert pipeline.calibration is not None and pipeline.calibration.white_side == "top"

    pgn_file = pipeline.export_pgn(tmp_path / "out.pgn")
    assert "d4" in pgn_file.read_text(encoding="utf-8")

    pipeline.reset_game()
    assert pipeline.board.fen() == chess.STARTING_FEN


class _UniformSquareNet(SquareNet):
    """SquareNet giả lập luôn trả xác suất đều để kiểm tra trạng thái uncertain."""

    def __init__(self) -> None:
        super().__init__(backbone="small_cnn", activation="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros((x.shape[0], 3), dtype=torch.float32, device=x.device)


def test_live_pipeline_status_reporting_hand_and_uncertain() -> None:
    corners = np.array([[0, 0], [511, 0], [511, 511], [0, 511]], dtype=np.float32)
    cal = BoardCalibration(corners=corners, white_side="bottom", size=512)
    board_ref = chess.Board()
    frame0 = _draw_board_frame(board_ref)

    # Trạng thái hand: che phủ một vùng lớn (>= 10 ô) trên bàn cờ
    tracker_hand = FrameTracker(stable_frames=1, change_threshold=10.0, noise_threshold=0.0)
    pipe_hand = LivePipeline(model=_CountingSquareNet(), calibration=cal, decoder=MoveDecoder(), tracker=tracker_hand)
    pipe_hand.process_frame(frame0, timestamp=1.0)
    occluded = frame0.copy()
    occluded[64:448, 64:448] = 250
    res_hand = pipe_hand.process_frame(occluded, timestamp=1.1)
    assert res_hand.status == "hand"
    assert pipe_hand.status == "hand"
    assert res_hand.move is None
    assert pipe_hand.board.fen() == chess.STARTING_FEN

    # Trạng thái uncertain: xác suất đều khiến biên độ decoder dưới ngưỡng
    tracker_unc = FrameTracker(stable_frames=1, change_threshold=10.0, noise_threshold=0.0)
    pipe_unc = LivePipeline(
        model=_UniformSquareNet(),
        calibration=cal,
        decoder=MoveDecoder(margin_threshold=1.0),
        tracker=tracker_unc,
    )
    pipe_unc.process_frame(frame0, timestamp=2.0)
    board_ref.push_uci("e2e4")
    frame1 = _draw_board_frame(board_ref)
    res_unc = pipe_unc.process_frame(frame1, timestamp=2.1)
    assert res_unc.status == "uncertain"
    assert pipe_unc.status == "uncertain"
    assert res_unc.move is None
    assert pipe_unc.board.fen() == chess.STARTING_FEN


def test_render_display_and_keyboard_controls(tmp_path: Path) -> None:
    model = _CountingSquareNet()
    pipeline = LivePipeline(model=model, calibration=None, decoder=MoveDecoder())
    frame = np.full((240, 320, 3), 80, dtype=np.uint8)
    cal_path = tmp_path / "calibration.json"
    pgn_path = tmp_path / "game.pgn"

    # Kiểm tra render khi chưa hiệu chuẩn và khi đã warp với các trạng thái ok/uncertain/hand
    for status, warped in (
        ("no_calibration", None),
        ("ok", np.full((512, 512, 3), 128, dtype=np.uint8)),
        ("uncertain", np.full((512, 512, 3), 128, dtype=np.uint8)),
        ("hand", np.full((512, 512, 3), 128, dtype=np.uint8)),
    ):
        res = LiveFrameResult(warped, None, None, pipeline.board.fen(), status, 30.0)
        canvas = render_display(frame, res, pipeline.last_move, message="test")
        assert canvas.dtype == np.uint8
        assert canvas.shape[0] == 512 + 96
        assert canvas.shape[1] > 512

    # Phím c: chọn 4 góc và lưu calibration.json
    corners = np.array([[0, 0], [319, 0], [319, 239], [0, 239]], dtype=np.float32)
    quit_flag, msg = handle_key(
        ord("c"),
        pipeline,
        frame,
        cal_path,
        pgn_path,
        select_corners_fn=lambda _f: BoardCalibration(corners=corners),
    )
    assert not quit_flag and "Saved calibration" in msg
    assert cal_path.is_file()

    # Phím m: nhập nước UCI hợp lệ và không hợp lệ
    quit_flag, msg = handle_key(
        ord("m"), pipeline, frame, cal_path, pgn_path, prompt_uci_fn=lambda: "e2e4"
    )
    assert not quit_flag and "e2e4" in msg
    assert pipeline.last_move == chess.Move.from_uci("e2e4")

    quit_flag, msg = handle_key(
        ord("m"), pipeline, frame, cal_path, pgn_path, prompt_uci_fn=lambda: "e2e5"
    )
    assert not quit_flag and "Invalid move" in msg

    # Phím s: lưu PGN
    quit_flag, msg = handle_key(ord("s"), pipeline, frame, cal_path, pgn_path)
    assert not quit_flag and pgn_path.is_file()
    assert "e4" in pgn_path.read_text(encoding="utf-8")

    # Phím u: hoàn tác
    quit_flag, msg = handle_key(ord("u"), pipeline, frame, cal_path, pgn_path)
    assert not quit_flag and "Undid e2e4" in msg
    assert pipeline.board.fen() == chess.STARTING_FEN

    # Phím f: lật bàn
    quit_flag, _ = handle_key(ord("f"), pipeline, frame, cal_path, pgn_path)
    assert not quit_flag
    assert pipeline.calibration is not None and pipeline.calibration.white_side == "top"

    # Phím r: ván mới
    pipeline.push_uci("d2d4")
    quit_flag, _ = handle_key(ord("r"), pipeline, frame, cal_path, pgn_path)
    assert not quit_flag and pipeline.board.fen() == chess.STARTING_FEN

    # Phím q: thoát
    quit_flag, _ = handle_key(ord("q"), pipeline, frame, cal_path, pgn_path)
    assert quit_flag


def test_run_live_and_cli_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = SquareNet(backbone="small_cnn", activation="relu")
    ckpt = tmp_path / "model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": {"backbone": "small_cnn", "activation": "relu"},
        },
        ckpt,
    )

    frame = np.full((240, 320, 3), 100, dtype=np.uint8)
    fake_cap = _FakeCapture(opened=True, set_ok=True, frame=frame)
    shown: list[tuple[str, tuple[int, ...]]] = []
    destroyed = {"count": 0}
    keys = iter([ord("r"), ord("q")])

    monkeypatch.setattr(cv2, "VideoCapture", lambda _src: fake_cap)
    monkeypatch.setattr(cv2, "imshow", lambda name, img: shown.append((name, img.shape)))
    monkeypatch.setattr(cv2, "waitKey", lambda _ms: next(keys))
    monkeypatch.setattr(
        cv2, "destroyAllWindows", lambda: destroyed.__setitem__("count", destroyed["count"] + 1)
    )

    main(
        [
            "--checkpoint",
            str(ckpt),
            "--source",
            "0",
            "--calibration",
            str(tmp_path / "cal.json"),
            "--pgn",
            str(tmp_path / "out.pgn"),
        ]
    )
    assert len(shown) == 2
    assert shown[0][0] == "ChessVision Live"
    assert fake_cap.released
    assert destroyed["count"] == 1


def test_load_model_checkpoint_prefers_model_config_and_warns_on_fallback(tmp_path: Path) -> None:
    model_gelu = SquareNet(backbone="small_cnn", activation="gelu")
    ckpt_with_cfg = tmp_path / "with_cfg.pt"
    torch.save(
        {
            "state_dict": model_gelu.state_dict(),
            "model_config": {"backbone": "small_cnn", "activation": "gelu"},
        },
        ckpt_with_cfg,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = load_model_checkpoint(
            ckpt_with_cfg,
            config={"backbone": "small_cnn", "activation": "silu"},
        )
    assert loaded.activation_name == "gelu"
    assert caught == []

    model_silu = SquareNet(backbone="small_cnn", activation="silu")
    ckpt_no_cfg = tmp_path / "no_cfg.pt"
    torch.save({"state_dict": model_silu.state_dict()}, ckpt_no_cfg)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded_fb = load_model_checkpoint(
            ckpt_no_cfg,
            config={"backbone": "small_cnn", "activation": "silu"},
        )
    assert loaded_fb.activation_name == "silu"
    assert any("model_config" in str(w.message) and "--config" in str(w.message) for w in caught)


def test_run_live_displays_open_camera_warnings_on_status_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = SquareNet(backbone="small_cnn", activation="relu")
    ckpt = tmp_path / "model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": {"backbone": "small_cnn", "activation": "relu"},
        },
        ckpt,
    )
    frame = np.full((240, 320, 3), 100, dtype=np.uint8)
    fake_cap = _FakeCapture(opened=True, set_ok=False, frame=frame)
    rendered_messages: list[str] = []
    orig_render = render_display

    def _spy_render(*args: Any, **kwargs: Any) -> np.ndarray:
        rendered_messages.append(str(kwargs.get("message", "")))
        return orig_render(*args, **kwargs)

    monkeypatch.setattr("chessvision.live.render_display", _spy_render)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _src: fake_cap)
    monkeypatch.setattr(cv2, "imshow", lambda _name, _img: None)
    monkeypatch.setattr(cv2, "waitKey", lambda _ms: ord("q"))
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        run_live(
            checkpoint=ckpt,
            source=0,
            calibration_path=tmp_path / "cal.json",
            pgn_path=tmp_path / "out.pgn",
        )

    assert rendered_messages
    assert "auto_exposure" in rendered_messages[0]
    assert "autofocus" in rendered_messages[0]


def test_key_m_non_blocking_and_eof_handling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) handle_key xử lý EOFError sạch sẽ khi không có stdin tương tác
    pipeline = LivePipeline(model=_CountingSquareNet(), calibration=None, decoder=MoveDecoder())
    frame = np.full((240, 320, 3), 90, dtype=np.uint8)

    def _raise_eof() -> str:
        raise EOFError

    quit_flag, msg = handle_key(
        ord("m"),
        pipeline,
        frame,
        tmp_path / "cal.json",
        tmp_path / "out.pgn",
        prompt_uci_fn=_raise_eof,
    )
    assert not quit_flag
    assert "cancelled" in msg.lower()

    # 2) Trong run_live, phím 'm' không chặn vòng lặp chính khi chờ nhập UCI
    model = SquareNet(backbone="small_cnn", activation="relu")
    ckpt = tmp_path / "model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": {"backbone": "small_cnn", "activation": "relu"},
        },
        ckpt,
    )
    fake_cap = _FakeCapture(opened=True, set_ok=True, frame=frame)
    allow_input = threading.Event()
    frames_while_blocked = 0
    rendered_messages: list[str] = []
    orig_render = render_display

    def _blocking_prompt() -> str:
        allow_input.wait(timeout=2.0)
        return "e2e4"

    def _spy_render(*args: Any, **kwargs: Any) -> np.ndarray:
        rendered_messages.append(str(kwargs.get("message", "")))
        return orig_render(*args, **kwargs)

    def _next_key(_ms: int) -> int:
        nonlocal frames_while_blocked
        idx = len(rendered_messages)
        if idx == 1:
            return ord("m")
        if idx <= 3:
            frames_while_blocked += 1
            if idx == 3:
                allow_input.set()
            return 255
        if any("Manual move: e2e4" in m for m in rendered_messages) or idx > 50:
            return ord("q")
        return 255

    monkeypatch.setattr("chessvision.live.render_display", _spy_render)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _src: fake_cap)
    monkeypatch.setattr(cv2, "imshow", lambda _name, _img: None)
    monkeypatch.setattr(cv2, "waitKey", _next_key)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)

    run_live(
        checkpoint=ckpt,
        source=0,
        calibration_path=tmp_path / "cal.json",
        pgn_path=tmp_path / "out.pgn",
        prompt_uci_fn=_blocking_prompt,
    )
    assert frames_while_blocked >= 2
    assert any("Manual move: e2e4" in m for m in rendered_messages)

    # 3) Trong run_live, EOFError từ prompt_uci_fn được xử lý sạch sẽ trên thanh trạng thái
    eof_messages: list[str] = []

    def _spy_eof_render(*args: Any, **kwargs: Any) -> np.ndarray:
        eof_messages.append(str(kwargs.get("message", "")))
        return orig_render(*args, **kwargs)

    def _eof_key(_ms: int) -> int:
        idx = len(eof_messages)
        if idx == 1:
            return ord("m")
        if any("cancelled" in m.lower() for m in eof_messages) or idx > 50:
            return ord("q")
        return 255

    monkeypatch.setattr("chessvision.live.render_display", _spy_eof_render)
    monkeypatch.setattr(cv2, "waitKey", _eof_key)

    run_live(
        checkpoint=ckpt,
        source=0,
        calibration_path=tmp_path / "cal.json",
        pgn_path=tmp_path / "out.pgn",
        prompt_uci_fn=_raise_eof,
    )
    assert any("cancelled" in m.lower() for m in eof_messages)


def test_live_pipeline_multi_move_and_start_fen() -> None:
    e2e4 = chess.Move.from_uci("e2e4")
    e7e5 = chess.Move.from_uci("e7e5")

    class _MultiMoveTracker(FrameTracker):
        def update(self, frame_rgb: np.ndarray, **kwargs: Any) -> TrackResult:
            return TrackResult(
                "ok",
                True,
                False,
                (12, 28, 52, 36),
                None,
                DecodeResult(
                    move=e7e5,
                    score=-0.1,
                    margin=5.0,
                    status="ok",
                    moves=(e2e4, e7e5),
                ),
                0.0,
            )

    corners = np.array([[0, 0], [511, 0], [511, 511], [0, 511]], dtype=np.float32)
    cal = BoardCalibration(corners=corners, white_side="bottom", size=512)
    pipe = LivePipeline(model=_CountingSquareNet(), calibration=cal, tracker=_MultiMoveTracker())
    frame = np.zeros((512, 512, 3), dtype=np.uint8)

    res = pipe.process_frame(frame, timestamp=1.0)
    assert res.status == "ok"
    assert res.moves == (e2e4, e7e5)
    assert res.move == e7e5
    assert pipe.last_move == e7e5

    expected = chess.Board()
    expected.push(e2e4)
    expected.push(e7e5)
    assert pipe.board.fen() == expected.fen()
    assert res.fen == expected.fen()

    # Kiểm tra start_fen tùy chỉnh và reset_game quay về start_fen
    custom_fen = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"
    pipe_fen = LivePipeline(model=_CountingSquareNet(), calibration=cal, start_fen=custom_fen)
    assert pipe_fen.board.fen() == custom_fen
    pipe_fen.push_uci("e2e4")
    assert pipe_fen.board.fen() != custom_fen
    pipe_fen.reset_game()
    assert pipe_fen.board.fen() == custom_fen
    assert pipe_fen.last_move is None
    assert pipe_fen.board.move_stack == []
