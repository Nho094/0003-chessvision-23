from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import threading
import time
from typing import Any, Iterator

import chess
import chess.engine
import numpy as np
import torch
from torch import nn

from chessvision.analysis import EngineNotFoundError
from chessvision.app_state import AppState, DisplayState
from chessvision.board_warp import BoardCalibration
from chessvision.decoder import DecodeResult
from chessvision.live import LivePipeline
from chessvision.tracker import FrameTracker, TrackResult


class _DummyModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros((x.shape[0], 3), dtype=torch.float32)


class _ScriptedTracker(FrameTracker):
    """Tracker giả lập trả về chuỗi TrackResult định sẵn cho mỗi khung hình."""

    def __init__(self, results: list[TrackResult]) -> None:
        super().__init__()
        self._results = list(results)
        self._idx = 0

    def update(self, frame_rgb: np.ndarray, **kwargs: Any) -> TrackResult:
        if self._idx < len(self._results):
            res = self._results[self._idx]
            self._idx += 1
            return res
        return TrackResult("no_change", True, False, (), None, None, 0.0)


class _FakeEngine:
    """Engine giả lập hỗ trợ cả analyze_position (multipv) và analyze_game."""

    def __init__(
        self,
        cp_by_fen: dict[str, int] | None = None,
        delay_by_fen: dict[str, float] | None = None,
        gate_by_fen: dict[str, threading.Event] | None = None,
        default_cp: int = 35,
    ) -> None:
        self.cp_by_fen = cp_by_fen or {}
        self.delay_by_fen = delay_by_fen or {}
        self.gate_by_fen = gate_by_fen or {}
        self.default_cp = default_cp
        self.calls: list[dict[str, Any]] = []

    def analyse(
        self,
        board: chess.Board,
        limit: chess.engine.Limit,
        multipv: int | None = None,
    ) -> Any:
        fen = board.fen()
        self.calls.append({"fen": fen, "depth": limit.depth, "multipv": multipv})

        if fen in self.gate_by_fen:
            self.gate_by_fen[fen].wait(timeout=2.0)
        if fen in self.delay_by_fen:
            time.sleep(self.delay_by_fen[fen])

        cp = self.cp_by_fen.get(fen, self.default_cp)
        legal = list(board.legal_moves)
        score = chess.engine.PovScore(chess.engine.Cp(cp), chess.WHITE)

        if multipv is None:
            return {"score": score, "pv": legal[:1]}

        infos = []
        for idx, mv in enumerate(legal[:multipv]):
            cand_score = chess.engine.PovScore(chess.engine.Cp(cp - idx * 10), chess.WHITE)
            infos.append({"score": cand_score, "pv": [mv]})
        return infos


def _make_pipeline(track_results: list[TrackResult] | None = None) -> LivePipeline:
    corners = np.array([[0, 0], [511, 0], [511, 511], [0, 511]], dtype=np.float32)
    calib = BoardCalibration(corners=corners, white_side="bottom", size=512)
    tracker = _ScriptedTracker(track_results or [])
    return LivePipeline(model=_DummyModel(), calibration=calib, tracker=tracker)  # type: ignore[arg-type]


def _blank_frame() -> np.ndarray:
    return np.zeros((512, 512, 3), dtype=np.uint8)


def _engine_factory(engine: _FakeEngine):
    @contextmanager
    def _open() -> Iterator[_FakeEngine]:
        yield engine

    return _open


def test_tick_maps_statuses_and_records_san_moves(tmp_path: Path) -> None:
    e2e4 = chess.Move.from_uci("e2e4")
    results = [
        TrackResult("hand", False, True, (), None, None, 20.0),
        TrackResult("uncertain", True, False, (12, 28), None, DecodeResult(None, -1.0, 0.2, "uncertain"), 1.0),
        TrackResult("no_change", True, False, (), None, DecodeResult(None, -0.1, 5.0, "no_change"), 0.0),
        TrackResult("ok", True, False, (12, 28), None, DecodeResult(e2e4, -0.1, 5.0, "ok"), 0.0),
    ]
    pipeline = _make_pipeline(results)
    state = AppState(
        pipeline,
        games_dir=tmp_path / "games",
        enable_suggestions=False,
    )
    try:
        frame = _blank_frame()
        d1 = state.tick(frame)
        assert isinstance(d1, DisplayState)
        assert d1.status == "hand"
        assert d1.moves == []

        d2 = state.tick(frame)
        assert d2.status == "uncertain"

        d3 = state.tick(frame)
        assert d3.status == "no_change"

        d4 = state.tick(frame)
        assert d4.status == "stable"
        assert d4.last_move == "e4"
        assert len(d4.moves) == 1
        assert d4.moves[0].san == "e4"
        assert d4.moves[0].uci == "e2e4"
        assert d4.fen == pipeline.board.fen()
    finally:
        state.close()


def test_undo_flip_manual_uci_and_pgn_autosave(tmp_path: Path) -> None:
    games_dir = tmp_path / "games"
    pipeline = _make_pipeline()
    state = AppState(pipeline, games_dir=games_dir, enable_suggestions=False)

    # Reset khi chưa có nước đi không tạo file PGN
    assert state.reset() is None
    assert not games_dir.exists()

    rec1 = state.push_uci("e2e4")
    rec2 = state.push_uci("e7e5")
    assert rec1.san == "e4"
    assert rec2.san == "e5"

    # Flip đổi white_side của calibration
    assert pipeline.calibration is not None
    assert pipeline.calibration.white_side == "bottom"
    state.flip()
    assert pipeline.calibration.white_side == "top"

    # Undo hoàn tác e5
    undone = state.undo()
    assert undone is not None and undone.san == "e5"
    assert [m.san for m in state.snapshot().moves] == ["e4"]

    # Lưu PGN thủ công
    manual_pgn = state.save_pgn(tmp_path / "manual.pgn")
    assert manual_pgn.is_file()
    assert "1. e4" in manual_pgn.read_text(encoding="utf-8")

    # Reset khi có nước đi tự động lưu vào games/
    autosaved_reset = state.reset()
    assert autosaved_reset is not None
    assert autosaved_reset.parent == games_dir
    assert autosaved_reset.is_file()
    assert state.snapshot().moves == []

    # Close khi có nước đi tự động lưu vào games/
    state.push_uci("d2d4")
    autosaved_close = state.close()
    assert autosaved_close is not None
    assert autosaved_close.parent == games_dir
    assert autosaved_close.is_file()


def test_request_analysis_attaches_cp_loss_and_classification(tmp_path: Path) -> None:
    pipeline = _make_pipeline()
    board_after_e4 = chess.Board()
    board_after_e4.push_uci("e2e4")

    # Điểm Trắng giảm từ +150 xuống -100 -> cp_loss = 250 -> blunder
    engine = _FakeEngine(
        cp_by_fen={
            chess.Board().fen(): 150,
            board_after_e4.fen(): -100,
        }
    )
    state = AppState(
        pipeline,
        games_dir=tmp_path / "games",
        engine_factory=_engine_factory(engine),
        enable_suggestions=False,
    )
    try:
        state.push_uci("e2e4")
        fut = state.request_analysis()
        assert fut is not None
        fut.result(timeout=2.0)

        snap = state.snapshot()
        assert len(snap.moves) == 1
        assert snap.moves[0].cp_loss == 250
        assert snap.moves[0].classification == "blunder"
    finally:
        state.close()


def test_live_suggestions_keeps_only_latest_position(tmp_path: Path) -> None:
    pipeline = _make_pipeline()
    b1 = chess.Board()
    b1.push_uci("e2e4")
    b2 = b1.copy()
    b2.push_uci("e7e5")

    gate_b1 = threading.Event()
    engine = _FakeEngine(
        cp_by_fen={b1.fen(): 999, b2.fen(): 42},
        gate_by_fen={b1.fen(): gate_b1},
    )
    state = AppState(
        pipeline,
        games_dir=tmp_path / "games",
        engine_factory=_engine_factory(engine),
        suggestion_depth=10,
        suggestion_multipv=3,
        enable_suggestions=True,
    )
    try:
        state.push_uci("e2e4")
        # Nước thứ 2 đến trước khi gợi ý nước 1 xong
        state.push_uci("e7e5")
        gate_b1.set()

        assert state._last_suggestion_future is not None
        state._last_suggestion_future.result(timeout=2.0)

        snap = state.snapshot()
        assert snap.eval_cp == 42
        assert snap.win_pct is not None
        assert len(snap.candidates) == 3
        assert any(c["depth"] == 10 and c["multipv"] == 3 for c in engine.calls)
    finally:
        state.close()


def test_missing_stockfish_disables_suggestions_with_warning(tmp_path: Path) -> None:
    pipeline = _make_pipeline()

    @contextmanager
    def _missing_engine() -> Iterator[Any]:
        raise EngineNotFoundError("STOCKFISH_PATH not set")
        yield  # pragma: no cover

    state = AppState(
        pipeline,
        games_dir=tmp_path / "games",
        engine_factory=_missing_engine,
        enable_suggestions=True,
    )
    try:
        state.push_uci("e2e4")
        assert state._last_suggestion_future is not None
        state._last_suggestion_future.result(timeout=2.0)

        snap = state.snapshot()
        assert state.suggestions_enabled is False
        assert snap.warning is not None
        assert "Stockfish" in snap.warning
    finally:
        state.close()


def test_tick_records_multi_move_san_and_handles_lost_status(tmp_path: Path) -> None:
    e2e4 = chess.Move.from_uci("e2e4")
    e7e5 = chess.Move.from_uci("e7e5")
    results = [
        TrackResult(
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
        ),
        TrackResult("lost", True, False, (0, 1), None, None, 0.0),
    ]
    pipeline = _make_pipeline(results)
    state = AppState(
        pipeline,
        games_dir=tmp_path / "games",
        enable_suggestions=False,
    )
    try:
        frame = _blank_frame()
        d1 = state.tick(frame)
        assert d1.status == "stable"
        assert d1.last_move == "e5"
        assert [m.san for m in d1.moves] == ["e4", "e5"]
        assert [m.uci for m in d1.moves] == ["e2e4", "e7e5"]
        assert [m.ply for m in d1.moves] == [1, 2]
        assert [m.turn for m in d1.moves] == ["white", "black"]

        d2 = state.tick(frame)
        assert d2.status == "lost"
        assert d2.warning == "Mất đồng bộ: kiểm tra bàn, bấm Hoàn tác hoặc gõ nước đi vào khung chat"
    finally:
        state.close()


def test_resync_notice_expires_after_8s_and_no_force_resync(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    import chessvision.app_state as app_state_mod

    now = [100.0]
    monkeypatch.setattr(app_state_mod.time, "monotonic", lambda: now[0])

    pipeline = _make_pipeline()
    state = AppState(pipeline, games_dir=tmp_path / "games", enable_suggestions=False)
    try:
        assert not hasattr(state, "force_resync")
        assert state.snapshot().notice is None

        pipeline.last_resync_notice = "Đã tự đồng bộ: lùi 1 nước, đi Nf3"
        d1 = state.tick(_blank_frame())
        assert d1.notice == "Đã tự đồng bộ: lùi 1 nước, đi Nf3"
        assert pipeline.last_resync_notice is None

        now[0] = 107.5
        assert state.snapshot().notice == "Đã tự đồng bộ: lùi 1 nước, đi Nf3"

        now[0] = 108.1
        assert state.snapshot().notice is None
    finally:
        state.close()
