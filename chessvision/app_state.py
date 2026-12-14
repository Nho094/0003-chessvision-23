"""Quản lý trạng thái ứng dụng độc lập Tkinter cho ChessVision."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
import threading
import time
from typing import Any, Callable, Literal

import chess
import chess.engine
import chess.pgn
import numpy as np

from .analysis import (
    AnalysisConfig,
    EngineNotFoundError,
    analyze_game,
    analyze_position,
    configure_engine_options,
    open_engine,
    resolve_stockfish_path,
)
from .live import LivePipeline

AppStatus = Literal["stable", "hand", "uncertain", "no_change", "lost"]
LOST_WARNING_MESSAGE = "Mất đồng bộ: kiểm tra bàn, bấm Hoàn tác hoặc gõ nước đi vào khung chat"
NOTICE_DURATION_S = 8.0
EngineFactory = Callable[[], AbstractContextManager[Any]]


@dataclass
class MoveRecord:
    """Bản ghi một nước đi (1 ply) kèm kết quả phân tích nếu có."""

    ply: int
    move_number: int
    turn: str
    uci: str
    san: str
    cp_loss: int | None = None
    classification: str | None = None
    best_move: str | None = None
    score_before: int | None = None
    score_after: int | None = None


@dataclass(frozen=True)
class DisplayState:
    """Mô hình hiển thị trả về cho giao diện sau mỗi khung hình."""

    fen: str
    last_move: str | None
    status: AppStatus
    moves: list[MoveRecord]
    warning: str | None
    eval_cp: int | None
    win_pct: float | None
    candidates: list[dict[str, Any]]
    notice: str | None = None


def _map_status(raw_status: str, hand_detected: bool = False) -> AppStatus:
    """Ánh xạ trạng thái tracker/pipeline về các trạng thái hiển thị chuẩn."""
    if hand_detected or raw_status == "hand":
        return "hand"
    if raw_status == "lost":
        return "lost"
    if raw_status == "uncertain":
        return "uncertain"
    if raw_status == "ok":
        return "stable"
    return "no_change"


class AppState:
    """Trạng thái ván cờ độc lập UI: bọc LivePipeline, danh sách nước SAN và phân tích nền."""

    def __init__(
        self,
        pipeline: LivePipeline,
        games_dir: str | Path = "games",
        stockfish_path: str | Path | None = None,
        analysis_config: AnalysisConfig | None = None,
        engine_factory: EngineFactory | None = None,
        suggestion_depth: int = 10,
        suggestion_multipv: int = 3,
        enable_suggestions: bool = True,
    ) -> None:
        self.pipeline = pipeline
        self.games_dir = Path(games_dir)
        self.stockfish_path = stockfish_path
        self.analysis_config = analysis_config or AnalysisConfig()
        self._use_persistent_suggest_engine: bool = engine_factory is None
        self._persistent_suggest_engine: chess.engine.SimpleEngine | None = None
        self._engine_factory: EngineFactory = engine_factory or (
            lambda: open_engine(self.stockfish_path, self.analysis_config.engine)
        )
        self.suggestion_depth = int(suggestion_depth)
        self.suggestion_multipv = int(suggestion_multipv)

        self._lock = threading.Lock()
        self._moves: list[MoveRecord] = []
        self._status: AppStatus = "no_change"
        self._warning: str | None = None
        self._notice: str | None = None
        self._notice_until: float = 0.0
        self._eval_cp: int | None = None
        self._win_pct: float | None = None
        self._candidates: list[dict[str, Any]] = []

        self._suggestions_enabled: bool = bool(enable_suggestions)
        self._game_gen: int = 0
        self._suggestion_seq: int = 0
        self._closed: bool = False

        self._suggest_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cv-suggest")
        self._analysis_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cv-analysis")
        self._last_suggestion_future: Future[None] | None = None
        self._last_analysis_future: Future[None] | None = None

    @property
    def suggestions_enabled(self) -> bool:
        with self._lock:
            return self._suggestions_enabled

    def _record_move_san(self, board_before: chess.Board, move: chess.Move) -> MoveRecord:
        """Tạo MoveRecord từ thế cờ trước khi đi và nước đi hợp lệ."""
        return MoveRecord(
            ply=len(self._moves) + 1,
            move_number=board_before.fullmove_number,
            turn="white" if board_before.turn == chess.WHITE else "black",
            uci=move.uci(),
            san=board_before.san(move),
        )

    def _clear_eval_locked(self) -> None:
        self._eval_cp = None
        self._win_pct = None
        self._candidates = []

    def _snapshot_locked(self) -> DisplayState:
        notice: str | None = None
        if self._notice is not None:
            if time.monotonic() < self._notice_until:
                notice = self._notice
            else:
                self._notice = None
                self._notice_until = 0.0
        return DisplayState(
            fen=self.pipeline.board.fen(),
            last_move=self._moves[-1].san if self._moves else None,
            status=self._status,
            moves=[replace(m) for m in self._moves],
            warning=self._warning,
            eval_cp=self._eval_cp,
            win_pct=self._win_pct,
            candidates=[dict(c) for c in self._candidates],
            notice=notice,
        )

    def snapshot(self) -> DisplayState:
        """Lấy bản chụp DisplayState hiện tại không cần khung hình mới."""
        with self._lock:
            return self._snapshot_locked()

    def _schedule_suggestion_locked(self) -> None:
        """Đẩy tác vụ gợi ý nước đi nền cho thế cờ mới nhất."""
        if not self._suggestions_enabled or self._closed:
            return
        self._suggestion_seq += 1
        seq = self._suggestion_seq
        board_copy = self.pipeline.board.copy()
        self._last_suggestion_future = self._suggest_executor.submit(
            self._run_suggestion, seq, board_copy
        )

    def _get_or_open_suggest_engine(self) -> chess.engine.SimpleEngine:
        """Giữ sống 1 tiến trình Stockfish xuyên suốt ván cờ để tận dụng bảng nhớ Hash 2GB."""
        if self._persistent_suggest_engine is not None:
            return self._persistent_suggest_engine
        resolved = resolve_stockfish_path(self.stockfish_path)
        try:
            eng = chess.engine.SimpleEngine.popen_uci(resolved)
        except (OSError, chess.engine.EngineError) as exc:
            raise RuntimeError(f"Không thể khởi chạy Stockfish tại '{resolved}': {exc}") from exc
        configure_engine_options(eng, self.analysis_config.engine)
        self._persistent_suggest_engine = eng
        return eng

    def _close_persistent_suggest_engine(self) -> None:
        eng = self._persistent_suggest_engine
        self._persistent_suggest_engine = None
        if eng is not None:
            try:
                eng.quit()
            except Exception:
                pass

    def _apply_suggestion_result(self, seq: int, result: dict[str, Any]) -> bool:
        with self._lock:
            if seq != self._suggestion_seq:
                return False
            self._eval_cp = int(result["cp"]) if result.get("cp") is not None else None
            self._win_pct = float(result["win_pct"]) if result.get("win_pct") is not None else None
            self._candidates = [dict(c) for c in result.get("candidates", [])]
            return True

    def _run_suggestion(self, seq: int, board: chess.Board) -> None:
        try:
            if self._use_persistent_suggest_engine:
                engine = self._get_or_open_suggest_engine()
                # Tầng 1: phản hồi tức thì Top-3 gợi ý trong ~0.25s để hiện mũi tên ngay
                fast_depth = min(14, self.suggestion_depth)
                fast_res = analyze_position(
                    engine,
                    board,
                    depth=fast_depth,
                    multipv=self.suggestion_multipv,
                    time_limit=0.25,
                )
                if not self._apply_suggestion_result(seq, fast_res):
                    return
                if self.suggestion_depth <= fast_depth:
                    return

                # Tầng 2: dồn MultiPV=1 (12 nhân thực Xeon + 2GB Hash) tìm nước SỐ 1 mạnh nhất trong 1.5s
                deep_res = analyze_position(
                    engine,
                    board,
                    depth=max(26, self.suggestion_depth),
                    multipv=1,
                    time_limit=1.5,
                )
                deep_cands = [dict(c) for c in deep_res.get("candidates", [])]
                if deep_cands:
                    best_uci = deep_cands[0].get("move_uci")
                    deep_cands[0]["depth"] = deep_res.get("depth", self.suggestion_depth)
                    merged = list(deep_cands)
                    for old_c in fast_res.get("candidates", []):
                        if old_c.get("move_uci") != best_uci and len(merged) < self.suggestion_multipv:
                            merged.append(dict(old_c))
                    deep_res = dict(deep_res)
                    deep_res["candidates"] = merged
                self._apply_suggestion_result(seq, deep_res)
                return

            with self._engine_factory() as engine:
                result = analyze_position(
                    engine,
                    board,
                    depth=self.suggestion_depth,
                    multipv=self.suggestion_multipv,
                )
        except (EngineNotFoundError, FileNotFoundError) as exc:
            self._close_persistent_suggest_engine()
            with self._lock:
                self._suggestions_enabled = False
                self._warning = f"Stockfish unavailable; live suggestions disabled ({exc})"
            return
        except Exception as exc:
            self._close_persistent_suggest_engine()
            with self._lock:
                if seq == self._suggestion_seq:
                    self._warning = f"Live suggestion failed: {exc}"
            return

        self._apply_suggestion_result(seq, result)

    def _sync_moves_with_pipeline_locked(self) -> None:
        """Đồng bộ lại danh sách MoveRecord khi lịch sử nước phong cấp được tự động đính chính."""
        start_fen = getattr(self.pipeline, "start_fen", chess.STARTING_FEN)
        replay = chess.Board(start_fen)
        old_by_ply = {m.ply: m for m in self._moves}
        rebuilt: list[MoveRecord] = []
        prefix_same = True
        for idx, mv in enumerate(self.pipeline.board.move_stack, start=1):
            rec = MoveRecord(
                ply=idx,
                move_number=replay.fullmove_number,
                turn="white" if replay.turn == chess.WHITE else "black",
                uci=mv.uci(),
                san=replay.san(mv),
            )
            old = old_by_ply.get(idx)
            if prefix_same and old is not None and old.uci == rec.uci:
                rec.cp_loss = old.cp_loss
                rec.classification = old.classification
                rec.best_move = old.best_move
                rec.score_before = old.score_before
                rec.score_after = old.score_after
            else:
                prefix_same = False
            rebuilt.append(rec)
            replay.push(mv)
        self._moves = rebuilt

    def override_promotion(self, piece_type: int) -> bool:
        """Đổi quân phong cấp gần nhất theo lựa chọn chuột (Q/N/R/B) và cập nhật gợi ý Stockfish."""
        ok = self.pipeline.override_last_promotion(piece_type)
        if not ok:
            return False
        with self._lock:
            self._sync_moves_with_pipeline_locked()
            self._status = "stable"
            self._warning = None
            self._clear_eval_locked()
            self._schedule_suggestion_locked()
        return True

    def tick(self, frame: np.ndarray, timestamp: float | None = None) -> DisplayState:
        """Xử lý một khung hình BGR và trả về DisplayState mới nhất."""
        board_before = self.pipeline.board.copy()
        result = self.pipeline.process_frame(frame, timestamp=timestamp)
        hand_detected = bool(result.track.hand_detected) if result.track is not None else False
        mapped_status = _map_status(result.status, hand_detected=hand_detected)

        with self._lock:
            self._status = mapped_status
            resync_notice = getattr(self.pipeline, "last_resync_notice", None)
            if resync_notice:
                self._notice = str(resync_notice)
                self._notice_until = time.monotonic() + NOTICE_DURATION_S
                self.pipeline.last_resync_notice = None
            if result.status == "no_calibration":
                self._warning = "Board calibration is not set"
            elif result.status == "lost":
                self._warning = LOST_WARNING_MESSAGE
            moves_to_record = (
                result.moves
                if result.moves
                else ((result.move,) if result.move is not None else ())
            )
            if getattr(result, "rewritten", False):
                self._sync_moves_with_pipeline_locked()
                self._warning = None
                self._clear_eval_locked()
                self._schedule_suggestion_locked()
                return self._snapshot_locked()

            if moves_to_record:
                stack_ucis = [m.uci() for m in self.pipeline.board.move_stack]
                prev_ucis = [m.uci for m in self._moves]
                n_new = len(moves_to_record)
                if (
                    len(stack_ucis) == len(prev_ucis) + n_new
                    and stack_ucis[:-n_new] != prev_ucis
                ):
                    # Lịch sử trước đó vừa được tự động lật lại quân phong cấp (vd: =Q -> =N)
                    self._sync_moves_with_pipeline_locked()
                    self._warning = None
                else:
                    replay = board_before.copy()
                    for mv in moves_to_record:
                        record = self._record_move_san(replay, mv)
                        self._moves.append(record)
                        replay.push(mv)
                self._clear_eval_locked()
                self._schedule_suggestion_locked()
            return self._snapshot_locked()

    def push_uci(self, uci: str) -> MoveRecord:
        """Nhập tay một nước đi UCI hợp lệ và kích hoạt gợi ý nền."""
        self.pipeline.push_uci(uci)
        with self._lock:
            self._sync_moves_with_pipeline_locked()
            self._status = "stable"
            self._warning = None
            self._clear_eval_locked()
            self._schedule_suggestion_locked()
            return replace(self._moves[-1])

    def undo(self) -> MoveRecord | None:
        """Hoàn tác nước đi gần nhất."""
        popped = self.pipeline.undo_move()
        if popped is None:
            return None
        with self._lock:
            removed = self._moves.pop() if self._moves else None
            self._status = "no_change"
            self._clear_eval_locked()
            self._schedule_suggestion_locked()
            return replace(removed) if removed is not None else None

    def flip(self) -> None:
        """Lật hướng bàn cờ 180 độ."""
        self.pipeline.flip_board()
        with self._lock:
            self._status = "no_change"

    def save_pgn(self, path: str | Path | None = None) -> Path:
        """Lưu ván cờ hiện tại ra file PGN (mặc định vào games/ kèm dấu thời gian)."""
        if path is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            target = self.games_dir / f"game_{stamp}.pgn"
        else:
            target = Path(path)
        return self.pipeline.export_pgn(target)

    def _auto_save_if_needed(self) -> Path | None:
        if not self.pipeline.board.move_stack:
            return None
        return self.save_pgn(None)

    def reset(self) -> Path | None:
        """Tự động lưu PGN nếu đã có nước đi, rồi đặt lại ván mới."""
        saved = self._auto_save_if_needed()
        self.pipeline.reset_game()
        with self._lock:
            self._game_gen += 1
            self._suggestion_seq += 1
            self._moves.clear()
            self._status = "no_change"
            self._notice = None
            self._notice_until = 0.0
            self._clear_eval_locked()
        return saved

    def request_suggestion(self) -> Future[None] | None:
        """Yêu cầu chạy gợi ý Stockfish ở nền cho thế cờ hiện tại."""
        with self._lock:
            self._schedule_suggestion_locked()
            return self._last_suggestion_future

    def request_analysis(self) -> Future[None] | None:
        """Chạy phân tích Stockfish cho toàn ván ở nền và gắn cp_loss/classification vào moves."""
        if not self.pipeline.board.move_stack or self._closed:
            return None

        game = chess.pgn.Game.from_board(self.pipeline.board)
        with self._lock:
            game_gen = self._game_gen

        future = self._analysis_executor.submit(self._run_analysis, game_gen, game)
        self._last_analysis_future = future
        return future

    def _run_analysis(self, game_gen: int, game: chess.pgn.Game) -> None:
        try:
            with self._engine_factory() as engine:
                report = analyze_game(game, engine, config=self.analysis_config)
        except (EngineNotFoundError, FileNotFoundError) as exc:
            with self._lock:
                self._suggestions_enabled = False
                self._warning = f"Stockfish unavailable; analysis disabled ({exc})"
            return
        except Exception as exc:
            with self._lock:
                self._warning = f"Game analysis failed: {exc}"
            return

        by_ply = {item.ply: item for item in report}
        with self._lock:
            if game_gen != self._game_gen:
                return
            for rec in self._moves:
                item = by_ply.get(rec.ply)
                if item is not None and item.move_uci == rec.uci:
                    rec.cp_loss = item.centipawn_loss
                    rec.classification = item.classification
                    rec.best_move = item.best_move
                    rec.score_before = item.score_before
                    rec.score_after = item.score_after

    def close(self) -> Path | None:
        """Tự động lưu PGN nếu có nước đi và đóng các luồng nền."""
        with self._lock:
            if self._closed:
                return None
            self._closed = True
            self._suggestion_seq += 1
            self._game_gen += 1
        saved = self._auto_save_if_needed()
        self._suggest_executor.shutdown(wait=True, cancel_futures=True)
        self._close_persistent_suggest_engine()
        self._analysis_executor.shutdown(wait=True, cancel_futures=True)
        return saved
