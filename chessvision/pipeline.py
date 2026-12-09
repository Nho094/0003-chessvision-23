from __future__ import annotations

import io
import json
import os
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch

from chessvision.game import BoardTracker, DecodeResult, MoveDecoder, TrackResult
from chessvision.vision import SquareNet, board_warp, squares

try:
    import cv2
except ImportError:  # shortcut: cho phép chạy test trên môi trường chưa cài opencv-python
    cv2 = None

try:
    import chess
    import chess.engine
    import chess.pgn
except ImportError:  # shortcut: cho phép chạy test trên môi trường chưa cài python-chess
    chess = None


@dataclass(frozen=True)
class FrameResult:
    status: str
    warped: np.ndarray
    track: TrackResult
    decode: DecodeResult | None
    move_uci: str | None
    fen: str
    fps: float


@dataclass(frozen=True)
class AnalysisThresholds:
    inaccuracy: int = 50
    mistake: int = 100
    blunder: int = 200


class LiveSession:
    """Phiên theo dõi bàn cờ trực tiếp: warp -> tracker -> SquareNet (chỉ ô đổi) -> MoveDecoder."""

    def __init__(
        self,
        model: torch.nn.Module,
        corners: np.ndarray,
        board: Any | None = None,
        tracker: BoardTracker | None = None,
        decoder: MoveDecoder | None = None,
        warp_size: int = 512,
        margin: float = 0.2,
        extra_top: float = 0.0,
        tile_size: int = 64,
    ) -> None:
        if board is None:
            if chess is None:
                raise ImportError("python-chess is required when board is not provided")
            board = chess.Board()
        self.model = model
        self.model.eval()
        self.corners = np.asarray(corners, dtype=np.float32)
        if self.corners.shape != (4, 2):
            raise ValueError(f"corners must have shape (4, 2), got {self.corners.shape}")
        self.board = board
        self.tracker = tracker if tracker is not None else BoardTracker()
        self.decoder = decoder if decoder is not None else MoveDecoder()
        self.warp_size = warp_size
        self.margin = margin
        self.extra_top = extra_top
        self.tile_size = tile_size
        self.probs: np.ndarray | None = None
        self.last_move_uci: str | None = None
        self.inferred_squares: int = 0

    def _predict_squares(self, warped: np.ndarray, changed_mask: np.ndarray) -> np.ndarray:
        """Chỉ chạy SquareNet trên các ô thay đổi; ô giữ nguyên dùng lại xác suất cũ."""
        if self.probs is None:
            changed_idx = np.arange(64)
            probs = np.empty((64, 3), dtype=np.float32)
        else:
            changed_idx = np.flatnonzero(changed_mask)
            probs = self.probs.copy()

        if changed_idx.size > 0:
            tiles = squares(
                warped,
                margin=self.margin,
                extra_top=self.extra_top,
                tile_size=self.tile_size,
            )
            batch = torch.from_numpy(tiles[changed_idx])
            with torch.no_grad():
                logits = self.model(batch)
                updated = torch.softmax(logits, dim=-1).cpu().numpy()
            probs[changed_idx] = updated
            self.inferred_squares += int(changed_idx.size)

        self.probs = probs
        return probs

    def process_frame(self, frame: np.ndarray, fps: float = 0.0) -> FrameResult:
        warped = board_warp(frame, self.corners, size=self.warp_size)
        track = self.tracker.update(warped)
        if track.status != "stable":
            return FrameResult(
                status=track.status,
                warped=warped,
                track=track,
                decode=None,
                move_uci=self.last_move_uci,
                fen=self.board.fen(),
                fps=fps,
            )

        probs = self._predict_squares(warped, track.changed_squares)
        dec = self.decoder.decode(self.board, probs)
        if dec.status == "ok" and dec.move is not None:
            self.board.push(dec.move)
            self.last_move_uci = dec.move.uci()

        return FrameResult(
            status=dec.status,
            warped=warped,
            track=track,
            decode=dec,
            move_uci=self.last_move_uci,
            fen=self.board.fen(),
            fps=fps,
        )

    def undo(self) -> bool:
        if not self.board.move_stack:
            return False
        self.board.pop()
        self.last_move_uci = self.board.move_stack[-1].uci() if self.board.move_stack else None
        self.tracker.reset()
        self.probs = None
        return True

    def push_uci(self, uci: str) -> bool:
        move = self.board.parse_uci(uci.strip())
        if move not in self.board.legal_moves:
            return False
        self.board.push(move)
        self.last_move_uci = move.uci()
        self.tracker.reset()
        self.probs = None
        return True

    def flip_board(self) -> None:
        # Xoay 4 góc 180 độ: (TL, TR, BR, BL) -> (BR, BL, TL, TR)
        self.corners = self.corners[[2, 3, 0, 1]].copy()
        self.tracker.reset()
        self.probs = None

    def reset_game(self) -> None:
        self.board.reset()
        self.last_move_uci = None
        self.tracker.reset()
        self.probs = None

    def save_pgn(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if chess is not None and isinstance(self.board, chess.Board):
            game = chess.pgn.Game.from_board(self.board)
            text = str(game) + "\n"
        else:
            moves = " ".join(m.uci() for m in self.board.move_stack)
            text = f"{moves}\n"
        out.write_text(text, encoding="utf-8")
        return out

    def handle_key(
        self,
        key: int,
        *,
        uci_provider: Callable[[], str] | None = None,
        corners_provider: Callable[[], np.ndarray] | None = None,
        pgn_path: str | Path = "game.pgn",
    ) -> bool:
        """Xử lý phím điều khiển; trả False nếu cần thoát ('q')."""
        ch = chr(key & 0xFF).lower() if key >= 0 else ""
        if ch == "q":
            return False
        if ch == "u":
            self.undo()
        elif ch == "f":
            self.flip_board()
        elif ch == "r":
            self.reset_game()
        elif ch == "s":
            self.save_pgn(pgn_path)
        elif ch == "m" and uci_provider is not None:
            uci = uci_provider()
            if uci:
                try:
                    self.push_uci(uci)
                except ValueError:
                    pass
        elif ch == "c" and corners_provider is not None:
            new_corners = np.asarray(corners_provider(), dtype=np.float32)
            if new_corners.shape == (4, 2):
                self.corners = new_corners
                self.tracker.reset()
                self.probs = None
        return True


def _lock_camera_controls(cap: Any) -> None:
    """Khóa phơi sáng và lấy nét tự động nếu camera hỗ trợ; nếu không thì cảnh báo."""
    if cv2 is None or not hasattr(cap, "set"):
        return
    for name, prop, value in (
        ("auto_exposure", cv2.CAP_PROP_AUTO_EXPOSURE, 0.25),
        ("autofocus", cv2.CAP_PROP_AUTOFOCUS, 0),
    ):
        if not cap.set(prop, value):
            warnings.warn(f"Camera does not support locking {name}", RuntimeWarning, stacklevel=2)


def _iter_frames(source: int | str | Iterable[np.ndarray] | Any) -> tuple[Iterable[np.ndarray], Any | None]:
    if hasattr(source, "read"):
        def _gen() -> Iterable[np.ndarray]:
            while True:
                ok, frame = source.read()
                if not ok or frame is None:
                    break
                yield frame
        return _gen(), source

    if isinstance(source, (int, str)):
        if cv2 is None:
            raise ImportError("opencv-python is required to open camera/video source")
        cap = cv2.VideoCapture(source)
        _lock_camera_controls(cap)
        def _gen() -> Iterable[np.ndarray]:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                yield frame
        return _gen(), cap

    return source, None


def _draw_overlay(frame: np.ndarray, result: FrameResult) -> np.ndarray:
    if cv2 is None:
        return frame
    canvas = frame.copy()
    text = f"status={result.status} move={result.move_uci or '-'} fps={result.fps:.1f}"
    cv2.putText(canvas, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(canvas, result.fen, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return canvas


def live(
    source: int | str | Iterable[np.ndarray] | Any,
    corners: np.ndarray,
    model: torch.nn.Module | None = None,
    board: Any | None = None,
    tracker: BoardTracker | None = None,
    decoder: MoveDecoder | None = None,
    *,
    display: bool = True,
    max_frames: int | None = None,
    pgn_path: str | Path = "game.pgn",
    key_source: Callable[[], int] | None = None,
    uci_provider: Callable[[], str] | None = None,
    corners_provider: Callable[[], np.ndarray] | None = None,
) -> list[FrameResult]:
    """Vòng lặp camera cố định: warp, cắt ô, suy luận SquareNet, giải mã nước đi."""
    session = LiveSession(
        model=model if model is not None else SquareNet(),
        corners=corners,
        board=board,
        tracker=tracker,
        decoder=decoder,
    )
    frames, cap = _iter_frames(source)
    results: list[FrameResult] = []
    prev_t = time.perf_counter()

    try:
        for idx, frame in enumerate(frames):
            if max_frames is not None and idx >= max_frames:
                break
            now = time.perf_counter()
            dt = max(now - prev_t, 1e-6)
            prev_t = now
            res = session.process_frame(frame, fps=1.0 / dt)
            results.append(res)

            key = -1
            if key_source is not None:
                key = key_source()
            elif display and cv2 is not None:
                cv2.imshow("ChessVision Camera", _draw_overlay(frame, res))
                cv2.imshow("ChessVision Board", res.warped)
                key = cv2.waitKey(1)

            if key >= 0 and not session.handle_key(
                key,
                uci_provider=uci_provider,
                corners_provider=corners_provider,
                pgn_path=pgn_path,
            ):
                break
    finally:
        if cap is not None and hasattr(cap, "release"):
            cap.release()
        if display and cv2 is not None:
            cv2.destroyAllWindows()

    return results


def _score_to_cp(score: Any, turn: bool, mate_score: int = 10000) -> int:
    """Quy đổi điểm Stockfish (chess.engine.PovScore hoặc int) sang centipawn theo phía đi."""
    if isinstance(score, (int, float)):
        return int(round(score))
    pov = score.pov(turn) if hasattr(score, "pov") else score
    if hasattr(pov, "score"):
        val = pov.score(mate_score=mate_score)
        if val is not None:
            return int(val)
    raise ValueError(f"Unsupported engine score object: {score!r}")


def classify_cp_loss(cp_loss: int, thresholds: AnalysisThresholds | None = None) -> str:
    """Phân loại nước đi theo centipawn loss."""
    t = thresholds if thresholds is not None else AnalysisThresholds()
    if cp_loss >= t.blunder:
        return "blunder"
    if cp_loss >= t.mistake:
        return "mistake"
    if cp_loss >= t.inaccuracy:
        return "inaccuracy"
    return "good"


def _load_game(pgn_source: str | Path | Any) -> tuple[Any, list[Any]]:
    if hasattr(pgn_source, "board") and hasattr(pgn_source, "mainline_moves"):
        return pgn_source.board(), list(pgn_source.mainline_moves())

    if chess is None:
        raise ImportError("python-chess is required to parse PGN text or files")

    if isinstance(pgn_source, Path) or (
        isinstance(pgn_source, str) and "\n" not in pgn_source and Path(pgn_source).is_file()
    ):
        text = Path(pgn_source).read_text(encoding="utf-8")
    elif isinstance(pgn_source, str):
        text = pgn_source
    else:
        raise ValueError("pgn_source must be a file path, PGN string, or chess.pgn.Game")

    game = chess.pgn.read_game(io.StringIO(text))
    if game is None:
        raise ValueError("Could not parse a valid PGN game")
    return game.board(), list(game.mainline_moves())


def analysis(
    pgn_source: str | Path | Any,
    output_json: str | Path | None = None,
    *,
    engine: Any | None = None,
    stockfish_path: str | None = None,
    depth: int = 12,
    thresholds: AnalysisThresholds | None = None,
) -> list[dict[str, Any]]:
    """Phân tích từng nước của ván PGN bằng Stockfish và xuất JSON."""
    board, moves = _load_game(pgn_source)
    owns_engine = engine is None

    if owns_engine:
        if chess is None:
            raise ImportError("python-chess is required to run Stockfish")
        path = stockfish_path or os.environ.get("STOCKFISH_PATH")
        if not path:
            raise ValueError("STOCKFISH_PATH is not set and stockfish_path was not provided")
        engine = chess.engine.SimpleEngine.popen_uci(path)

    limit = chess.engine.Limit(depth=depth) if chess is not None else {"depth": depth}
    records: list[dict[str, Any]] = []

    try:
        for ply, move in enumerate(moves, start=1):
            mover = board.turn
            fen_before = board.fen()
            info_before = engine.analyse(board, limit)
            score_before = _score_to_cp(info_before["score"], mover)
            pv = info_before.get("pv") or []
            best_move = pv[0].uci() if pv and hasattr(pv[0], "uci") else (str(pv[0]) if pv else None)

            board.push(move)
            info_after = engine.analyse(board, limit)
            score_after = _score_to_cp(info_after["score"], mover)

            cp_loss = max(0, score_before - score_after)
            records.append(
                {
                    "ply": ply,
                    "fen_before": fen_before,
                    "move": move.uci() if hasattr(move, "uci") else str(move),
                    "best_move": best_move,
                    "score_before": score_before,
                    "score_after": score_after,
                    "cp_loss": cp_loss,
                    "classification": classify_cp_loss(cp_loss, thresholds),
                }
            )
    finally:
        if owns_engine and hasattr(engine, "quit"):
            engine.quit()

    if output_json is not None:
        out = Path(output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(records, indent=2), encoding="utf-8")

    return records
