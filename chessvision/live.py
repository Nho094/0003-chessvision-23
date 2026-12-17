#AI!: giải thích code dưới;
"""Vòng lặp suy luận thời gian thực từ camera và quản lý trạng thái ván cờ."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, Callable, Mapping
import warnings

import chess
import chess.pgn
import cv2
import numpy as np
import torch
import yaml

from .board_warp import BoardCalibration, DEFAULT_CORNER_ORDER, load_calibration, save_calibration
from .decoder import DecodeResult, MoveDecoder, board_to_states
from .model import ModelConfig, SquareNet, build_model
from .resync import ResyncResult, resync_search
from .squares import slice_squares
from .tracker import ClassifyFn, FrameTracker, TrackResult

_FLIP_SIDE: dict[str, str] = {
    "bottom": "top",
    "top": "bottom",
    "left": "right",
    "right": "left",
}
_PROMO_ALTERNATIVES: tuple[int, ...] = (chess.KNIGHT, chess.ROOK, chess.BISHOP)
_MAX_HYPOTHESIS_BOARDS = 16


class CameraError(RuntimeError):
    """Lỗi khi mở hoặc đọc khung hình từ camera."""


class CheckpointError(RuntimeError):
    """Lỗi khi file checkpoint mô hình bị thiếu hoặc không hợp lệ."""


@dataclass(frozen=True)
class LiveFrameResult:
    """Kết quả xử lý một khung hình trong pipeline thời gian thực."""

    warped: np.ndarray | None
    track: TrackResult | None
    move: chess.Move | None
    fen: str
    status: str
    fps: float
    moves: tuple[chess.Move, ...] = ()
    rewritten: bool = False


def load_model_checkpoint(
    checkpoint_path: str | Path,
    config: ModelConfig | Mapping[str, Any] | None = None,
    device: str = "cpu",
) -> SquareNet:
    """Nạp SquareNet từ file checkpoint; báo CheckpointError rõ ràng nếu thiếu hoặc hỏng."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise CheckpointError(f"Model checkpoint not found: {path}")

    try:
        payload = torch.load(path, map_location=device, weights_only=True)
    except Exception as exc:
        raise CheckpointError(f"Failed to load checkpoint {path}: {exc}") from exc

    if not isinstance(payload, Mapping):
        raise CheckpointError(f"Invalid checkpoint format in {path}: expected a mapping")

    state_dict = payload.get("model_state_dict", payload.get("state_dict", payload))
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise CheckpointError(f"Checkpoint {path} does not contain a valid state_dict")

    raw_full_cfg: Mapping[str, Any] | None = (
        payload.get("config") if isinstance(payload.get("config"), Mapping) else None
    )
    if raw_full_cfg is None:
        metrics_path = path.parent / "metrics.json"
        if metrics_path.is_file():
            try:
                metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
                if isinstance(metrics_data, Mapping) and isinstance(metrics_data.get("config"), Mapping):
                    raw_full_cfg = metrics_data["config"]
            except Exception:
                pass

    raw_cfg = payload.get("model_config")
    if isinstance(raw_cfg, Mapping):
        # Checkpoint đã lưu model_config tường minh -> giữ mặc định imagenet_norm=False nếu khóa chưa tồn tại
        model_cfg: ModelConfig | Mapping[str, Any] | None = {
            "imagenet_norm": False,
            **raw_cfg,
        }
    elif config is not None:
        warnings.warn(
            f"Checkpoint {path} is missing 'model_config'; falling back to --config.",
            RuntimeWarning,
            stacklevel=2,
        )
        model_cfg = config
    elif raw_full_cfg is not None:
        sec = raw_full_cfg.get("model") if isinstance(raw_full_cfg.get("model"), Mapping) else raw_full_cfg
        model_cfg = {"imagenet_norm": False, **dict(sec)}  # type: ignore[arg-type]
    else:
        model_cfg = None

    if isinstance(model_cfg, ModelConfig):
        if model_cfg.init_from is not None:
            model_cfg = ModelConfig(
                backbone=model_cfg.backbone,
                activation=model_cfg.activation,
                freeze=model_cfg.freeze,
                freeze_n=model_cfg.freeze_n,
                num_classes=model_cfg.num_classes,
                init_from=None,
            )
    elif isinstance(model_cfg, Mapping):
        section = (
            model_cfg["model"]
            if "model" in model_cfg and isinstance(model_cfg["model"], Mapping)
            else model_cfg
        )
        model_cfg = {**section, "init_from": None}

    try:
        model = build_model(model_cfg)
        model.load_state_dict(state_dict)  # type: ignore[arg-type]
    except Exception as exc:
        raise CheckpointError(f"Incompatible model weights in {path}: {exc}") from exc

    if isinstance(raw_full_cfg, Mapping) and isinstance(raw_full_cfg.get("data"), Mapping):
        data_sec = raw_full_cfg["data"]
        setattr(
            model,
            "_loaded_data_config",
            {
                "margin": float(data_sec.get("margin", 0.2)),
                "extra_top": float(data_sec.get("extra_top", 0.0)),
                "tile_size": int(data_sec.get("tile_size", 64)),
            },
        )
    model.to(device)
    model.eval()
    return model


def make_square_classifier(model: SquareNet, device: str = "cpu") -> ClassifyFn:
    """Tạo hàm phân loại chỉ chạy SquareNet trên batch các ô đã thay đổi."""
    model.eval()

    def _classify(batch: torch.Tensor) -> np.ndarray:
        if batch.shape[0] == 0:
            return np.empty((0, 3), dtype=np.float32)
        with torch.no_grad():
            logits = model(batch.to(device))
            probs = torch.softmax(logits, dim=-1)
        return probs.detach().cpu().numpy().astype(np.float32, copy=False)

    return _classify


def lock_camera_controls(cap: Any) -> list[str]:
    """Cố gắng khóa phơi sáng và lấy nét tự động; trả về cảnh báo nếu camera không hỗ trợ."""
    warnings_list: list[str] = []
    controls = (
        ("auto_exposure", cv2.CAP_PROP_AUTO_EXPOSURE, 0.25),
        ("autofocus", cv2.CAP_PROP_AUTOFOCUS, 0.0),
    )
    for name, prop, value in controls:
        supported = False
        try:
            supported = bool(cap.set(prop, value))
        except Exception:
            supported = False
        if not supported:
            msg = f"Camera does not support locking {name}; continuing with default settings."
            warnings_list.append(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return warnings_list


def open_camera(source: int | str = 0, lock_controls: bool = True) -> tuple[cv2.VideoCapture, list[str]]:
    """Mở nguồn camera và khóa phơi sáng/lấy nét nếu hỗ trợ."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise CameraError(f"Failed to open camera source: {source!r}")
    cam_warnings = lock_camera_controls(cap) if lock_controls else []
    return cap, cam_warnings


def read_frame(cap: Any) -> np.ndarray:
    """Đọc một khung hình từ camera; báo CameraError nếu thất bại."""
    ok, frame = cap.read()
    if not ok or frame is None:
        raise CameraError("Failed to read frame from camera")
    return frame


class LivePipeline:
    """Pipeline thời gian thực: warp -> cắt ô đổi -> SquareNet -> MoveDecoder -> chess.Board."""

    def __init__(
        self,
        model: SquareNet,
        calibration: BoardCalibration | None = None,
        decoder: MoveDecoder | None = None,
        tracker: FrameTracker | None = None,
        device: str = "cpu",
        margin: float | None = None,
        extra_top: float | None = None,
        tile_size: int | None = None,
        start_fen: str | None = None,
    ) -> None:
        loaded_data = getattr(model, "_loaded_data_config", None) or {}
        resolved_margin = float(loaded_data.get("margin", 0.2) if margin is None else margin)
        resolved_extra_top = float(loaded_data.get("extra_top", 0.0) if extra_top is None else extra_top)
        resolved_tile_size = int(loaded_data.get("tile_size", 64) if tile_size is None else tile_size)
        self.model = model
        self.device = device
        self.calibration = calibration
        self.decoder = decoder if decoder is not None else MoveDecoder()
        # BoardCalibration.warp đã xoay quân trắng về cạnh dưới nên tracker giữ white_side="bottom"
        self.tracker = (
            tracker
            if tracker is not None
            else FrameTracker(
                white_side="bottom",
                margin=resolved_margin,
                extra_top=resolved_extra_top,
                tile_size=resolved_tile_size,
            )
        )
        self._classify_fn = make_square_classifier(model, device=device)
        self.start_fen: str = start_fen if start_fen is not None else chess.STARTING_FEN
        self.board = chess.Board(self.start_fen)
        self.last_move: chess.Move | None = None
        self.status: str = "no_calibration" if calibration is None else "no_change"
        self.fps: float = 0.0
        self._last_ts: float | None = None
        self._alt_boards: list[chess.Board] = []
        self._mismatch_streak: int = 0
        self._last_resync_ts: float | None = None
        self._pending_resync: tuple[int, tuple[chess.Move, ...]] | None = None
        self._resync_cooldown_until: float = 0.0
        self._last_resync_replaced_fen: str | None = None
        self._last_resync_replaced_until: float = 0.0
        self.last_resync_notice: str | None = None

    def set_calibration(self, calibration: BoardCalibration) -> None:
        """Cập nhật hiệu chuẩn 4 góc và đặt lại bộ đệm tracker."""
        self.calibration = calibration
        self.tracker.reset()
        self.status = "no_change"

    def set_model(self, model: SquareNet) -> None:
        """Thay nóng mô hình SquareNet mới (ví dụ sau khi Fine-tune trên GUI)."""
        self.model = model
        self._classify_fn = make_square_classifier(model, device=self.device)
        self.tracker.reset()

    def undo_move(self) -> chess.Move | None:
        """Hoàn tác nước đi gần nhất và đặt lại tracker."""
        if not self.board.move_stack:
            return None
        popped = self.board.pop()
        kept_alts: list[chess.Board] = []
        for alt in self._alt_boards:
            if len(alt.move_stack) > len(self.board.move_stack):
                alt.pop()
                if list(alt.move_stack) != list(self.board.move_stack):
                    kept_alts.append(alt)
        self._alt_boards = kept_alts
        self.last_move = self.board.move_stack[-1] if self.board.move_stack else None
        self._mismatch_streak = 0
        self._pending_resync = None
        self.tracker.reset()
        self.status = "no_change"
        return popped

    def push_uci(self, uci: str) -> chess.Move:
        """Nhập tay một nước đi UCI hợp lệ vào bàn cờ (vẫn giữ/tách 4 nhánh giả thuyết nếu liên quan phong cấp)."""
        raw = uci.strip()
        move = chess.Move.from_uci(raw)
        if move not in self.board.legal_moves:
            # Thử tìm trên các nhánh giả thuyết phong cấp đang sống (vd: vừa phong tạm =Q nhưng gõ nước chữ L của Mã!)
            for alt_b in self._alt_boards:
                if move in alt_b.legal_moves:
                    self.board = alt_b
                    break
            else:
                raise ValueError(f"Illegal move for current position: {uci!r}")

        surviving_alts: list[chess.Board] = []
        for alt_b in self._alt_boards:
            if list(alt_b.move_stack) != list(self.board.move_stack) and move in alt_b.legal_moves:
                surviving_alts.extend(self._expand_promotion_Step([alt_b], move))

        primary_branches = self._expand_promotion_Step([self.board], move)
        self.board = primary_branches[0]
        self.last_move = self.board.move_stack[-1] if self.board.move_stack else move
        seen = {tuple(self.board.move_stack)}
        self._alt_boards = []
        for cand_b in (*primary_branches[1:], *surviving_alts):
            key = tuple(cand_b.move_stack)
            if key not in seen and len(self._alt_boards) < _MAX_HYPOTHESIS_BOARDS:
                seen.add(key)
                self._alt_boards.append(cand_b)
        self._mismatch_streak = 0
        self._pending_resync = None
        self.tracker.reset()
        self.status = "ok"
        return move

    def override_last_promotion(self, piece_type: int) -> bool:
        """Đổi quân phong cấp của nước phong cấp gần nhất sang piece_type (Q/N/R/B)."""
        if piece_type not in (chess.QUEEN, chess.KNIGHT, chess.ROOK, chess.BISHOP):
            raise ValueError(f"Unsupported promotion piece type: {piece_type}")
        stack = list(self.board.move_stack)
        promo_idx = -1
        for idx in range(len(stack) - 1, -1, -1):
            if stack[idx].promotion is not None:
                promo_idx = idx
                break
        if promo_idx < 0:
            return False

        rebuilt = chess.Board(self.start_fen)
        for idx, mv in enumerate(stack):
            if idx == promo_idx:
                mv = chess.Move(mv.from_square, mv.to_square, promotion=piece_type)
            if mv not in rebuilt.legal_moves:
                return False
            rebuilt.push(mv)

        self.board = rebuilt
        self.last_move = rebuilt.move_stack[-1] if rebuilt.move_stack else None
        self._alt_boards = [
            alt
            for alt in self._alt_boards
            if len(alt.move_stack) == len(rebuilt.move_stack)
            and alt.move_stack[promo_idx].promotion == piece_type
            and list(alt.move_stack) != list(rebuilt.move_stack)
        ]
        self.status = "ok"
        return True

    def flip_board(self) -> None:
        """Lật hướng bàn cờ 180 độ và đặt lại tracker."""
        if self.calibration is not None:
            self.calibration = BoardCalibration(
                corners=self.calibration.corners,
                corner_order=self.calibration.corner_order,
                white_side=_FLIP_SIDE[self.calibration.white_side],
                size=self.calibration.size,
            )
        self.tracker.reset()
        self.status = "no_change"

    def reset_game(self) -> None:
        """Bắt đầu ván mới từ thế cờ xuất phát (hoặc start_fen nếu được cấu hình)."""
        self.board.set_fen(self.start_fen)
        self._alt_boards.clear()
        self._mismatch_streak = 0
        self._last_resync_ts = None
        self._pending_resync = None
        self._resync_cooldown_until = 0.0
        self._last_resync_replaced_fen = None
        self._last_resync_replaced_until = 0.0
        self.last_resync_notice = None
        self.last_move = None
        self.tracker.reset()
        self.status = "no_calibration" if self.calibration is None else "no_change"

    def export_pgn(self, path: str | Path) -> Path:
        """Lưu ván cờ hiện tại ra file PGN."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        game = chess.pgn.Game.from_board(self.board)
        target.write_text(str(game) + "\n", encoding="utf-8")
        return target

    def classify_all_squares(self, warped_bgr: np.ndarray) -> np.ndarray:
        """Phân loại toàn bộ 64 ô từ ảnh bàn cờ đã warp (tiện ích kiểm tra/khởi tạo)."""
        warped_rgb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB)
        batch = slice_squares(
            warped_rgb,
            margin=self.tracker.margin,
            extra_top=self.tracker.extra_top,
            tile_size=self.tracker.tile_size,
            white_side="bottom",
        )
        return self._classify_fn(batch)

    def _update_fps(self, now: float) -> float:
        if self._last_ts is not None:
            dt = now - self._last_ts
            if dt > 0.0:
                inst = 1.0 / dt
                self.fps = inst if self.fps == 0.0 else 0.8 * self.fps + 0.2 * inst
        self._last_ts = now
        return self.fps

    def _expand_promotion_Step(self, boards: list[chess.Board], mv: chess.Move) -> list[chess.Board]:
        """Đẩy 1 nước đi vào danh sách nhánh; nếu là phong cấp thì sinh cả 4 nhánh Q/N/R/B."""
        expanded: list[chess.Board] = []
        pieces = (
            (mv.promotion, *(p for p in _PROMO_ALTERNATIVES if p != mv.promotion))
            if mv.promotion is not None
            else (None,)
        )
        for b in boards:
            for pt in pieces:
                cand_mv = (
                    chess.Move(mv.from_square, mv.to_square, promotion=pt)
                    if pt is not None
                    else mv
                )
                if cand_mv in b.legal_moves:
                    nb = b.copy()
                    nb.push(cand_mv)
                    expanded.append(nb)
                    if len(expanded) >= _MAX_HYPOTHESIS_BOARDS:
                        return expanded
        return expanded

    def _decode_on_board(
        self,
        cand_board: chess.Board,
        probs: np.ndarray,
        allow_two_plies: bool,
    ) -> Any:
        res = self.decoder.decode(cand_board, probs)
        if res.status == "uncertain" and allow_two_plies:
            seq_res = self.decoder.decode_sequence(cand_board, probs, max_plies=2)
            if seq_res.status == "ok":
                return seq_res
        return res

    def _apply_resync_result(
        self,
        res: ResyncResult,
        probs: np.ndarray,
        warped_rgb: np.ndarray | None = None,
    ) -> None:
        """Áp dụng kết quả ResyncResult vào bàn cờ hiện tại và đồng bộ lại tracker."""
        cand_base = self.board.copy()
        for _ in range(res.back_steps):
            cand_base.pop()

        branches = [cand_base]
        for mv in res.moves:
            branches = self._expand_promotion_Step(branches, mv)

        self.board = branches[0]
        self.last_move = self.board.move_stack[-1] if self.board.move_stack else None
        self._alt_boards = branches[1:] if res.moves else []
        self._mismatch_streak = 0
        if warped_rgb is not None:
            self.tracker._last_stable_gray = cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        self.tracker._last_probs = probs.copy()
        self.tracker._settle_count = 0
        self.tracker._pending_activity = False

    def force_resync(self, frame_bgr: np.ndarray | None = None) -> bool:
        """Chủ động đồng bộ lại thế cờ từ khung hình hiện tại hoặc xác suất mới nhất."""
        warped_rgb: np.ndarray | None = None
        if frame_bgr is not None:
            if self.calibration is None:
                return False
            warped_bgr = self.calibration.warp(frame_bgr)
            warped_rgb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB)
            probs = self.classify_all_squares(warped_bgr)
        else:
            probs = self.tracker.last_probs
            if probs is None or probs.shape != (64, 3):
                return False

        self._last_resync_ts = time.perf_counter()
        res = resync_search(
            self.board,
            probs,
            margin_threshold=float(self.decoder.margin_threshold),
        )
        if res is None:
            return False

        prev_fen = self.board.fen()
        prev_stack = tuple(self.board.move_stack)
        notice = self._format_resync_notice(res)
        self._apply_resync_result(res, probs, warped_rgb=warped_rgb)
        self._pending_resync = None
        changed = self.board.fen() != prev_fen or tuple(self.board.move_stack) != prev_stack
        if changed:
            self.last_resync_notice = notice
            self.status = "ok" if res.moves else "no_change"
        return changed

    def _format_resync_notice(self, res: ResyncResult) -> str:
        """Tạo chuỗi thông báo ngắn tiếng Việt mô tả thao tác tự đồng bộ."""
        parts: list[str] = []
        if res.back_steps > 0:
            parts.append(f"lùi {res.back_steps} nước")
        if res.moves:
            tmp = self.board.copy()
            for _ in range(res.back_steps):
                tmp.pop()
            sans: list[str] = []
            for mv in res.moves:
                sans.append(tmp.san(mv))
                tmp.push(mv)
            parts.append(f"đi {' '.join(sans)}")
        detail = ", ".join(parts) if parts else "cập nhật thế cờ"
        return f"Đã tự đồng bộ: {detail}"

    def _try_auto_rollback_or_amend(
        self,
        warped_bgr: np.ndarray,
        warped_rgb: np.ndarray,
        track: TrackResult,
    ) -> tuple[bool, tuple[chess.Move, ...], TrackResult]:
        """Tự động hoàn tác / bù nước bị sót khi ảnh bàn cờ ổn định lệch khỏi thế hiện tại."""
        if (
            not track.stable
            or track.hand_detected
            or track.status == "ok"
        ):
            self._mismatch_streak = 0
            self._pending_resync = None
            return False, (), track

        probs = track.probs if (track.probs is not None and track.probs.shape == (64, 3)) else None
        if probs is None:
            probs = self.classify_all_squares(warped_bgr)

        cur_states = board_to_states(self.board)
        pred_states = probs.argmax(axis=1)
        mismatched_cells = int((pred_states != cur_states).sum())
        if mismatched_cells == 0:
            self._mismatch_streak = 0
            self._pending_resync = None
            return False, (), track

        # Chỉ chạy khi lệch ít nhất 5 khung liên tiếp, hết thời gian nghỉ 3 s và cách lần chạy trước >= 1.0 s
        self._mismatch_streak += 1
        if self._mismatch_streak < 5:
            return False, (), track

        now = time.perf_counter()
        if now < self._resync_cooldown_until:
            return False, (), track
        if self._last_resync_ts is not None and (now - self._last_resync_ts) < 1.0:
            return False, (), track
        self._last_resync_ts = now

        res = resync_search(
            self.board,
            probs,
            margin_threshold=float(self.decoder.margin_threshold),
        )
        if res is None:
            self._pending_resync = None
            return False, (), track

        # Chống nhảy qua lại: không áp dụng kết quả quay về đúng thế cờ vừa bị thay đi trong 10 s
        if self._last_resync_replaced_fen is not None and now < self._last_resync_replaced_until:
            cand_board = self.board.copy()
            for _ in range(res.back_steps):
                cand_board.pop()
            for mv in res.moves:
                cand_board.push(mv)
            if cand_board.epd() == self._last_resync_replaced_fen:
                self._pending_resync = None
                return False, (), track

        # Chỉ áp dụng khi hai lần gọi liên tiếp trả cùng một kết quả
        res_key = (res.back_steps, res.moves)
        if self._pending_resync is None:
            self._pending_resync = res_key
            return False, (), track
        if self._pending_resync != res_key:
            self._pending_resync = None
            return False, (), track

        replaced_epd = self.board.epd()
        notice = self._format_resync_notice(res)
        self._apply_resync_result(res, probs, warped_rgb=warped_rgb)
        self._pending_resync = None
        self._resync_cooldown_until = now + 3.0
        self._last_resync_replaced_fen = replaced_epd
        self._last_resync_replaced_until = now + 10.0
        self.last_resync_notice = notice

        if res.moves:
            dec_obj = DecodeResult(
                move=res.moves[-1],
                score=res.score,
                margin=res.margin,
                status="ok",
                moves=res.moves,
            )
            new_track = TrackResult(
                status="ok",
                stable=True,
                hand_detected=False,
                changed_squares=tuple(range(64)),
                probs=probs.copy(),
                decode=dec_obj,
                frame_diff=track.frame_diff,
            )
            return True, res.moves, new_track

        undone_track = TrackResult(
            status="no_change",
            stable=True,
            hand_detected=False,
            changed_squares=tuple(range(64)),
            probs=probs.copy(),
            decode=None,
            frame_diff=track.frame_diff,
        )
        return True, (), undone_track

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp: float | None = None,
    ) -> LiveFrameResult:
        """Xử lý một khung hình BGR từ camera và cập nhật trạng thái ván cờ."""
        now = time.perf_counter() if timestamp is None else float(timestamp)
        fps = self._update_fps(now)

        if self.calibration is None:
            self.status = "no_calibration"
            return LiveFrameResult(None, None, None, self.board.fen(), self.status, fps)

        warped_bgr = self.calibration.warp(frame_bgr)
        warped_rgb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB)
        track = self.tracker.update(
            warped_rgb,
            board=self.board,
            classify_fn=self._classify_fn,
            decoder=self.decoder,
        )

        applied_moves: tuple[chess.Move, ...] = ()
        rewritten: bool = False
        if track.status == "ok" and track.decode is not None:
            self._mismatch_streak = 0
            self._pending_resync = None
            seq = (
                track.decode.moves
                if track.decode.moves
                else ((track.decode.move,) if track.decode.move is not None else ())
            )
            probs = track.probs if track.probs is not None else self.tracker.last_probs

            # Nếu tracker nhảy 2 nước tới (decode_sequence), ưu tiên lùi sửa nước trước đó nếu khớp hơn hẳn
            # (tránh bịa thêm nước đối thủ như 29. Qh4 a5 30. Qh5 khi thực tế chỉ nhận nhầm 29. Qh4 -> 29. Qh5)
            if len(seq) > 1 and self.board.move_stack and probs is not None:
                res = resync_search(
                    self.board,
                    probs,
                    margin_threshold=min(float(self.decoder.margin_threshold), 0.5),
                )
                if res is not None and res.back_steps > 0:
                    notice = self._format_resync_notice(res)
                    self._apply_resync_result(res, probs, warped_rgb=warped_rgb)
                    self.last_resync_notice = notice
                    applied_moves = res.moves
                    rewritten = True

            if not rewritten:
                # Cập nhật các nhánh giả thuyết phụ cũ trước khi đẩy nước mới của nhánh chính
                surviving_alts: list[chess.Board] = []
                if self._alt_boards and probs is not None:
                    for alt_b in self._alt_boards:
                        alt_dec = self._decode_on_board(alt_b, probs, allow_two_plies=len(seq) > 1)
                        if alt_dec.status == "ok" and alt_dec.score >= track.decode.score - 0.5:
                            alt_seq = (
                                alt_dec.moves
                                if alt_dec.moves
                                else ((alt_dec.move,) if alt_dec.move is not None else ())
                            )
                            cur_list = [alt_b]
                            for amv in alt_seq:
                                cur_list = self._expand_promotion_Step(cur_list, amv)
                            surviving_alts.extend(cur_list)

                # Đẩy nước mới trên nhánh chính (tự tách thành 4 nhánh Q/N/R/B nếu có phong cấp)
                primary_branches = [self.board]
                for mv in seq:
                    primary_branches = self._expand_promotion_Step(primary_branches, mv)

                self.board = primary_branches[0]
                self.last_move = self.board.move_stack[-1] if self.board.move_stack else None
                seen_stacks = {tuple(self.board.move_stack)}
                new_alts: list[chess.Board] = []
                for cand_b in (*primary_branches[1:], *surviving_alts):
                    key = tuple(cand_b.move_stack)
                    if key not in seen_stacks and len(new_alts) < _MAX_HYPOTHESIS_BOARDS:
                        seen_stacks.add(key)
                        new_alts.append(cand_b)
                self._alt_boards = new_alts
                applied_moves = tuple(seq)

        elif (
            self._alt_boards
            and track.stable
            and not track.hand_detected
            and track.status in ("uncertain", "lost", "no_change")
        ):
            # Nhánh mặc định (=Q) bị bí hoặc tưởng nhầm no_change (vd: quân phong đi chữ L, =Q bị Pat, =Q chiếu Vua khác thực tế)
            probs = track.probs if track.probs is not None else self.tracker.last_probs
            if probs is None or probs.shape != (64, 3):
                probs = self.classify_all_squares(warped_bgr)

            log_p = self.decoder._prepare_log_probs(probs)
            from .decoder import board_to_states as _b2s

            primary_stay_score = float(log_p[np.arange(64), _b2s(self.board)].sum())

            scored_alts: list[tuple[float, chess.Board, tuple[chess.Move, ...], Any]] = []
            for alt_b in self._alt_boards:
                alt_dec = self._decode_on_board(
                    alt_b,
                    probs,
                    allow_two_plies=(track.status == "lost" or self.tracker.full_scan_on_activity),
                )
                if alt_dec.status == "ok" and float(alt_dec.score) >= primary_stay_score + self.decoder.margin_threshold:
                    alt_seq = (
                        alt_dec.moves
                        if alt_dec.moves
                        else ((alt_dec.move,) if alt_dec.move is not None else ())
                    )
                    if alt_seq:
                        scored_alts.append((float(alt_dec.score), alt_b, tuple(alt_seq), alt_dec))

            if scored_alts:
                scored_alts.sort(key=lambda item: item[0], reverse=True)
                best_sc, _, best_seq, best_dec = scored_alts[0]
                promoted_branches: list[chess.Board] = []
                for sc, alt_b, alt_seq, _ in scored_alts:
                    if sc >= best_sc - 0.5:
                        cur_list = [alt_b]
                        for amv in alt_seq:
                            cur_list = self._expand_promotion_Step(cur_list, amv)
                        promoted_branches.extend(cur_list)

                if promoted_branches:
                    self.board = promoted_branches[0]
                    self.last_move = self.board.move_stack[-1] if self.board.move_stack else None
                    seen_stacks = {tuple(self.board.move_stack)}
                    self._alt_boards = []
                    for cand_b in promoted_branches[1:]:
                        key = tuple(cand_b.move_stack)
                        if key not in seen_stacks and len(self._alt_boards) < _MAX_HYPOTHESIS_BOARDS:
                            seen_stacks.add(key)
                            self._alt_boards.append(cand_b)

                    # Đồng bộ lại trạng thái ổn định cho tracker để không kẹt ở uncertain/lost
                    self.tracker._last_stable_gray = cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
                    self.tracker._last_probs = probs.copy()
                    self.tracker._settle_count = 0
                    self.tracker._pending_activity = False

                    applied_moves = best_seq
                    rewritten = True
                    track = TrackResult(
                        status="ok",
                        stable=True,
                        hand_detected=False,
                        changed_squares=track.changed_squares,
                        probs=probs.copy(),
                        decode=best_dec,
                        frame_diff=track.frame_diff,
                    )

        if not applied_moves and not rewritten:
            did_rollback, amended_moves, track = self._try_auto_rollback_or_amend(
                warped_bgr, warped_rgb, track
            )
            if did_rollback:
                rewritten = True
                applied_moves = amended_moves

        applied_move = applied_moves[-1] if applied_moves else None

        self.status = track.status
        return LiveFrameResult(
            warped=warped_bgr,
            track=track,
            move=applied_move,
            fen=self.board.fen(),
            status=self.status,
            fps=fps,
            moves=applied_moves,
            rewritten=rewritten,
        )


_STATUS_COLORS: dict[str, tuple[int, int, int]] = {
    "ok": (0, 220, 0),
    "uncertain": (0, 200, 255),
    "hand": (0, 60, 255),
    "lost": (0, 0, 255),
    "no_change": (200, 200, 200),
    "waiting": (200, 200, 200),
    "no_calibration": (0, 165, 255),
}


def render_display(
    frame_bgr: np.ndarray,
    result: LiveFrameResult,
    last_move: chess.Move | None,
    message: str = "",
    panel_height: int = 512,
) -> np.ndarray:
    """Ghép ảnh camera gốc, bàn cờ đã warp và thanh thông tin FEN/nước đi/FPS/trạng thái."""
    cam_h, cam_w = frame_bgr.shape[:2]
    scaled_w = max(1, int(round(cam_w * (panel_height / max(cam_h, 1)))))
    cam_panel = cv2.resize(frame_bgr, (scaled_w, panel_height), interpolation=cv2.INTER_AREA)

    if result.warped is not None:
        board_panel = cv2.resize(
            result.warped, (panel_height, panel_height), interpolation=cv2.INTER_AREA
        )
    else:
        board_panel = np.full((panel_height, panel_height, 3), 30, dtype=np.uint8)
        cv2.putText(
            board_panel,
            "Press 'c' to select 4 corners",
            (40, panel_height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (180, 180, 180),
            2,
            cv2.LINE_AA,
        )

    top_row = np.hstack([cam_panel, board_panel])
    bar_h = 96
    info_bar = np.full((bar_h, top_row.shape[1], 3), 24, dtype=np.uint8)

    status_color = _STATUS_COLORS.get(result.status, (220, 220, 220))
    move_txt = last_move.uci() if last_move is not None else "-"
    header = f"Status: {result.status}  |  Move: {move_txt}  |  FPS: {result.fps:.1f}"
    cv2.putText(
        info_bar, header, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2, cv2.LINE_AA
    )
    cv2.putText(
        info_bar,
        f"FEN: {result.fen}",
        (12, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    footer = "Keys: [c]alibrate [u]ndo [m]ove [f]lip [r]eset [s]ave [q]uit"
    if message:
        footer = f"{footer}  |  {message}"
    cv2.putText(
        info_bar, footer, (12, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160, 210, 255), 1, cv2.LINE_AA
    )

    return np.vstack([top_row, info_bar])


def _select_corners_interactive(frame_bgr: np.ndarray, window_name: str = "Calibrate 4 Corners") -> BoardCalibration | None:
    """Cho người dùng bấm 4 góc bàn cờ theo thứ tự TL, TR, BR, BL."""
    points: list[tuple[float, float]] = []

    def _on_click(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((float(x), float(y)))

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, _on_click)
    try:
        while len(points) < 4:
            preview = frame_bgr.copy()
            for pt in points:
                cv2.circle(preview, (int(pt[0]), int(pt[1])), 5, (0, 0, 255), -1)
            cv2.putText(
                preview,
                f"Click {DEFAULT_CORNER_ORDER[len(points)]} (ESC to cancel)",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, preview)
            if (cv2.waitKey(20) & 0xFF) == 27:
                return None
    finally:
        cv2.destroyWindow(window_name)

    return BoardCalibration(corners=np.asarray(points, dtype=np.float32))


def _apply_manual_uci(pipeline: LivePipeline, raw_uci: str) -> str:
    """Áp dụng chuỗi nước đi UCI nhập tay vào pipeline và trả về thông báo trạng thái."""
    uci = raw_uci.strip()
    if not uci:
        return ""
    try:
        move = pipeline.push_uci(uci)
        return f"Manual move: {move.uci()}"
    except ValueError as exc:
        return f"Invalid move: {exc}"


class _AsyncUciPrompt:
    """Đọc nước đi UCI ở luồng nền để phím 'm' không làm treo vòng lặp camera."""

    def __init__(self, prompt_fn: Callable[[], str] | None = None) -> None:
        self._prompt_fn = prompt_fn
        self._queue: queue.SimpleQueue[tuple[str, str]] = queue.SimpleQueue()
        self._active = False

    def start(self) -> str:
        if self._active:
            return "Waiting for UCI move..."
        if self._prompt_fn is None and (sys.stdin is None or sys.stdin.closed):
            return "Manual move cancelled (stdin unavailable)"
        self._active = True
        fn = self._prompt_fn if self._prompt_fn is not None else lambda: input("Enter UCI move (e.g. e2e4): ")

        def _worker() -> None:
            try:
                raw = fn()
            except (EOFError, OSError):
                self._queue.put(("eof", ""))
            else:
                self._queue.put(("ok", raw))

        threading.Thread(target=_worker, daemon=True).start()
        return "Enter UCI move in terminal..."

    def poll(self, pipeline: LivePipeline) -> str | None:
        try:
            kind, value = self._queue.get_nowait()
        except queue.Empty:
            return None
        self._active = False
        if kind == "eof":
            return "Manual move cancelled (stdin unavailable)"
        return _apply_manual_uci(pipeline, value)


def handle_key(
    key: int,
    pipeline: LivePipeline,
    frame_bgr: np.ndarray,
    calibration_path: Path,
    pgn_path: Path,
    select_corners_fn: Callable[[np.ndarray], BoardCalibration | None] = _select_corners_interactive,
    prompt_uci_fn: Callable[[], str] | None = None,
) -> tuple[bool, str]:
    """Xử lý phím điều khiển (c/u/m/f/r/s/q); trả về (should_quit, message)."""
    code = key & 0xFF
    if code == ord("q"):
        return True, "Quitting"
    if code == ord("c"):
        new_cal = select_corners_fn(frame_bgr)
        if new_cal is not None:
            pipeline.set_calibration(new_cal)
            save_calibration(new_cal, calibration_path)
            return False, f"Saved calibration to {calibration_path}"
        return False, "Calibration cancelled"
    if code == ord("u"):
        undone = pipeline.undo_move()
        return False, f"Undid {undone.uci()}" if undone is not None else "Nothing to undo"
    if code == ord("m"):
        if prompt_uci_fn is None and (sys.stdin is None or sys.stdin.closed):
            return False, "Manual move cancelled (stdin unavailable)"
        try:
            raw_uci = prompt_uci_fn() if prompt_uci_fn is not None else input("Enter UCI move (e.g. e2e4): ")
        except (EOFError, OSError):
            return False, "Manual move cancelled (stdin unavailable)"
        return False, _apply_manual_uci(pipeline, raw_uci)
    if code == ord("f"):
        pipeline.flip_board()
        if pipeline.calibration is not None:
            save_calibration(pipeline.calibration, calibration_path)
        return False, "Flipped board"
    if code == ord("r"):
        pipeline.reset_game()
        return False, "Started new game"
    if code == ord("s"):
        saved = pipeline.export_pgn(pgn_path)
        return False, f"Saved PGN to {saved}"
    return False, ""


def run_live(
    checkpoint: str | Path,
    source: int | str = 0,
    calibration_path: str | Path = "calibration.json",
    pgn_path: str | Path = "game.pgn",
    device: str = "cpu",
    window_name: str = "ChessVision Live",
    config: ModelConfig | Mapping[str, Any] | str | Path | None = None,
    prompt_uci_fn: Callable[[], str] | None = None,
) -> None:
    """Chạy vòng lặp camera trực tiếp với cửa sổ OpenCV và phím điều khiển."""
    resolved_cfg: ModelConfig | Mapping[str, Any] | None = None
    if isinstance(config, (str, Path)):
        raw = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise CheckpointError(f"Expected YAML mapping in model config {config}")
        resolved_cfg = raw
    else:
        resolved_cfg = config
    model = load_model_checkpoint(checkpoint, config=resolved_cfg, device=device)
    cal_file = Path(calibration_path)
    pgn_file = Path(pgn_path)
    calibration = load_calibration(cal_file) if cal_file.is_file() else None
    pipeline = LivePipeline(model=model, calibration=calibration, device=device)

    cap, cam_warnings = open_camera(source=source, lock_controls=True)
    message = "; ".join(cam_warnings)
    uci_prompt = _AsyncUciPrompt(prompt_fn=prompt_uci_fn)
    try:
        while True:
            frame = read_frame(cap)
            result = pipeline.process_frame(frame)
            prompt_msg = uci_prompt.poll(pipeline)
            if prompt_msg is not None and prompt_msg:
                message = prompt_msg
            canvas = render_display(frame, result, pipeline.last_move, message=message)
            cv2.imshow(window_name, canvas)

            key = cv2.waitKey(1)
            if (key & 0xFF) == ord("m"):
                should_quit, new_msg = False, uci_prompt.start()
            else:
                should_quit, new_msg = handle_key(
                    key=key,
                    pipeline=pipeline,
                    frame_bgr=frame,
                    calibration_path=cal_file,
                    pgn_path=pgn_file,
                    prompt_uci_fn=prompt_uci_fn,
                )
            if new_msg:
                message = new_msg
            if should_quit:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> None:
    """Điểm vào CLI cho chế độ camera trực tiếp."""
    parser = argparse.ArgumentParser(description="ChessVision real-time camera pipeline")
    parser.add_argument("--checkpoint", required=True, help="Path to trained SquareNet checkpoint")
    parser.add_argument("--source", default="0", help="Camera index or video path")
    parser.add_argument("--calibration", default="calibration.json", help="Calibration JSON path")
    parser.add_argument("--pgn", default="game.pgn", help="Output PGN path")
    parser.add_argument("--device", default="cpu", help="Inference device (default: cpu)")
    parser.add_argument("--config", default=None, help="Optional YAML config path for model architecture")
    args = parser.parse_args(argv)

    source: int | str = int(args.source) if args.source.isdigit() else args.source
    run_live(
        checkpoint=args.checkpoint,
        source=source,
        calibration_path=args.calibration,
        pgn_path=args.pgn,
        device=args.device,
        config=args.config,
    )


if __name__ == "__main__":
    main()
