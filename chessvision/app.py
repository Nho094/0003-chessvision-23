"""Ứng dụng desktop Tkinter cho ChessVision."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
import os
from pathlib import Path
import queue
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any

import chess
import cv2
import numpy as np
import torch

from .analysis import optimal_analysis_config, summarize_weak_moves
from .app_state import AppState, DisplayState, MoveRecord
from .board_view import load_piece_images, render_board_image, render_eval_bar
from .board_warp import BoardCalibration, DEFAULT_CORNER_ORDER, auto_detect_board, load_calibration, save_calibration
from .camera_utils import (
    CameraInfo,
    camera_label,
    list_cameras,
    load_camera_preference,
    normalize_source,
    save_camera_preference,
)
from .chatbot import ChessCoach
from .decoder import MoveDecoder, board_to_states
from .gui_finetune import FineTuneDialog
from .live import CameraError, LivePipeline, _select_corners_interactive, load_model_checkpoint, open_camera, read_frame
from .paths import (
    assets_pieces_dir,
    calibration_path as default_calibration_path,
    find_checkpoint,
    find_stockfish,
    finetune_model_dir,
    games_dir as default_games_dir,
)

WRONG_CLASSIFICATIONS = frozenset({"inaccuracy", "mistake", "blunder"})
BOARD_SIZE = 480
EVAL_BAR_WIDTH = 28
PREVIEW_SIZE = (320, 180)
POLL_INTERVAL_MS = 35
CUSTOM_CAMERA_OPTION = "Nhập URL/đường dẫn…"


def bgr_to_ppm_bytes(image: np.ndarray) -> bytes:
    """Chuyển ảnh BGR uint8 sang định dạng PPM (P6) để nạp vào tk.PhotoImage."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    header = f"P6 {w} {h} 255\n".encode("ascii")
    return header + rgb.tobytes()


def _parse_legal_move(
    board: chess.Board,
    text: str,
    alt_boards: Sequence[chess.Board] = (),
) -> chess.Move | None:
    """Phân tích chuỗi UCI hoặc SAN thành nước đi hợp lệ trên bàn cờ hiện tại (hoặc nhánh giả thuyết phong cấp)."""
    boards_to_try = [board, *alt_boards]
    for cand_board in boards_to_try:
        try:
            uci_move = chess.Move.from_uci(text)
            if uci_move in cand_board.legal_moves:
                return uci_move
        except ValueError:
            pass
        try:
            return cand_board.parse_san(text)
        except ValueError:
            continue
    return None


def build_coach(
    report: Sequence[dict[str, Any]],
    env: Mapping[str, str] | None = None,
) -> ChessCoach:
    """Khởi tạo ChessCoach dùng câu mẫu từ dữ liệu Stockfish."""
    _ = env
    return ChessCoach(list(report))


def moves_to_report_rows(
    moves: Sequence[MoveRecord],
    start_fen: str | None = None,
) -> list[dict[str, Any]]:
    """Chuyển danh sách MoveRecord sang dạng dict báo cáo cho ChessCoach và summarize_weak_moves."""
    board = chess.Board(start_fen) if start_fen else chess.Board()
    rows: list[dict[str, Any]] = []
    for rec in moves:
        fen_before = board.fen()
        cp_loss = rec.cp_loss if rec.cp_loss is not None else 0
        score_before = rec.score_before if rec.score_before is not None else 0
        score_after = rec.score_after if rec.score_after is not None else -cp_loss
        rows.append(
            {
                "ply": rec.ply,
                "move_number": rec.move_number,
                "turn": rec.turn,
                "fen_before": fen_before,
                "move_uci": rec.uci,
                "move_san": rec.san,
                "best_move": rec.best_move,
                "centipawn_loss": cp_loss,
                "score_before": score_before,
                "score_after": score_after,
                "classification": rec.classification or "good",
            }
        )
        try:
            board.push_uci(rec.uci)
        except ValueError:
            break
    return rows


def board_at_ply(moves: Sequence[MoveRecord], ply: int) -> tuple[chess.Board, chess.Move | None]:
    """Tái dựng bàn cờ tại nước thứ ply (1-based) và trả về (board, last_move)."""
    board = chess.Board()
    last_move: chess.Move | None = None
    limit = max(0, min(int(ply), len(moves)))
    for rec in moves[:limit]:
        mv = chess.Move.from_uci(rec.uci)
        if mv not in board.legal_moves:
            break
        board.push(mv)
        last_move = mv
    return board, last_move


def format_suggestions(candidates: Sequence[dict[str, Any]], max_items: int = 3) -> list[str]:
    """Định dạng tối đa 3 nước gợi ý kèm điểm số và chuỗi PV mở đầu."""
    lines: list[str] = []
    for idx, cand in enumerate(candidates[:max_items], start=1):
        san = str(cand.get("san") or cand.get("move_uci") or "?")
        cp = cand.get("cp")
        score_txt = f"{cp / 100.0:+.2f}" if isinstance(cp, (int, float)) else "N/A"
        pv = cand.get("pv_san") or [san]
        pv_txt = " ".join(str(m) for m in pv[:4])
        lines.append(f"{idx}. {san} ({score_txt}) — {pv_txt}")
    return lines


def format_game_summary(moves: Sequence[MoveRecord], coach: ChessCoach | None = None) -> str:
    """Tạo bản tổng kết ván cờ dựa trên summarize_weak_moves và ChessCoach."""
    if not moves:
        return "Chưa có nước đi nào để tổng kết."

    rows = moves_to_report_rows(moves)
    weak = summarize_weak_moves(rows, top_n=5)
    lines = [f"Tổng số nước (ply): {len(moves)}"]
    if not weak:
        lines.append("Chưa có nước yếu nào được ghi nhận (hãy bấm Phân tích trước nếu chưa chạy Stockfish).")
    else:
        lines.append("Các nước yếu cần xem lại:")
        for item in weak:
            turn_vi = "Trắng" if item.get("turn") == "white" else "Đen"
            lines.append(
                f"- Nước {item.get('move_number')} ({turn_vi}): {item.get('san')} "
                f"[{item.get('classification')}, -{item.get('cp_loss')} cp]"
            )
    if coach is not None and moves:
        lines.append("")
        lines.append(coach.ask("Tóm tắt ván cờ này"))
    return "\n".join(lines)


def draw_camera_preview(
    frame: np.ndarray | None,
    corners: np.ndarray | None = None,
    size: tuple[int, int] = PREVIEW_SIZE,
) -> np.ndarray:
    """Tạo ảnh xem trước camera kích thước nhỏ và vẽ 4 góc hiệu chuẩn nếu có."""
    w, h = size
    if frame is None or frame.size == 0:
        blank = np.full((h, w, 3), 30, dtype=np.uint8)
        cv2.putText(
            blank,
            "No camera",
            (max(10, w // 4), h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )
        return blank

    src_h, src_w = frame.shape[:2]
    preview = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    if corners is not None and len(corners) == 4 and src_w > 0 and src_h > 0:
        sx = w / float(src_w)
        sy = h / float(src_h)
        pts = np.round(np.asarray(corners, dtype=np.float32) * np.array([sx, sy], dtype=np.float32)).astype(np.int32)
        cv2.polylines(preview, [pts.reshape((-1, 1, 2))], isClosed=True, color=(0, 220, 0), thickness=2)
        for idx, (px, py) in enumerate(pts):
            cv2.circle(preview, (int(px), int(py)), 4, (0, 0, 255), -1)
            cv2.putText(
                preview,
                str(idx + 1),
                (int(px) + 5, int(py) - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return preview


class ChessVisionApp:
    """Giao diện Tkinter chính nối AppState, board_view, ChessCoach và camera."""

    def __init__(
        self,
        root: tk.Tk,
        app_state: AppState,
        cap: Any | None = None,
        calibration_path: str | Path | None = None,
        pieces_dir: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        auto_poll: bool = True,
        camera_source: int | str | None = None,
        camera_warning: str | None = None,
    ) -> None:
        self.root = root
        self.app_state = app_state
        self.cap = cap
        self.camera_source: int | str | None = camera_source
        self._camera_warning: str | None = camera_warning
        self.calibration_path = Path(calibration_path) if calibration_path is not None else default_calibration_path()
        self.pieces_dir = Path(pieces_dir) if pieces_dir is not None else assets_pieces_dir()
        self._env = env

        self.piece_images = load_piece_images(self.pieces_dir, size=BOARD_SIZE)
        self._pieces_warning: str | None = (
            None
            if self.piece_images is not None
            else f"Thiếu ảnh quân cờ tại {self.pieces_dir} (dùng hình thay thế)"
        )

        self.flipped: bool = False
        self.selected_ply: int | None = None
        self.last_frame: np.ndarray | None = None
        self.last_state: DisplayState = app_state.snapshot()
        self.coach: ChessCoach = build_coach([], env=self._env)

        self._board_photo: Any | None = None
        self._eval_photo: Any | None = None
        self._cam_photo: Any | None = None
        self._after_id: str | None = None
        self._auto_poll: bool = bool(auto_poll)
        self._ui_queue: queue.Queue[Callable[[], None]] = queue.Queue()
        self._chat_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cv-chat")
        self._camera_scan_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cv-camscan")
        self._camera_scanning: bool = False
        self._camera_options: list[tuple[str, int | str | None]] = []
        self._pending_analysis_future: Future[None] | None = None
        self._auto_calib_attempted: bool = False
        self._lost_streak: int = 0
        self._finetune_dialog: FineTuneDialog | None = None
        self._last_move_entries: list[tuple[str, bool]] | None = None
        self._last_sugg_content: str | None = None
        self._last_board_render_key: tuple[Any, ...] | None = None
        self._last_eval_render_key: tuple[float, bool] | None = None
        self._promo_visible: bool = False
        self._promo_dismissed_ply: int | None = None

        self.show_suggestions_var = tk.BooleanVar(master=self.root, value=True)
        self.status_var = tk.StringVar(master=self.root, value="Trạng thái: sẵn sàng")
        self.chat_input_var = tk.StringVar(master=self.root, value="")

        self._build_ui()
        self.refresh_display(self.last_state)

        if auto_poll:
            self._schedule_poll()
            self.on_refresh_cameras()

    def _build_ui(self) -> None:
        self.root.title("ChessVision")
        main = ttk.Frame(self.root, padding=8)
        main.pack(fill=tk.BOTH, expand=True)

        # Cột trái: bàn cờ ảo + thanh eval dọc + ảnh camera nhỏ có vẽ 4 góc
        left = ttk.Frame(main)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))

        board_row = ttk.Frame(left)
        board_row.pack(side=tk.TOP)

        self.eval_label = tk.Label(board_row, bg="#222222")
        self.eval_label.pack(side=tk.LEFT, padx=(0, 6))

        self.board_label = tk.Label(board_row, bg="#222222")
        self.board_label.pack(side=tk.LEFT)

        cam_frame = ttk.LabelFrame(left, text="Camera (4 góc)")
        cam_frame.pack(side=tk.TOP, pady=(8, 0), fill=tk.X)

        cam_ctrl = ttk.Frame(cam_frame)
        cam_ctrl.pack(side=tk.TOP, fill=tk.X, padx=4, pady=(4, 0))
        ttk.Label(cam_ctrl, text="Camera:").pack(side=tk.LEFT, padx=(0, 4))
        combobox_cls = getattr(ttk, "Combobox", None)
        if combobox_cls is not None:
            self.camera_combo: Any | None = combobox_cls(cam_ctrl, state="readonly", width=24)
            self.camera_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
            self.camera_combo.bind("<<ComboboxSelected>>", self.on_camera_selected)
        else:
            self.camera_combo = None
        self.refresh_camera_button = ttk.Button(cam_ctrl, text="Làm mới", command=self.on_refresh_cameras)
        self.refresh_camera_button.pack(side=tk.LEFT)
        self._populate_camera_options(())

        self.camera_label = tk.Label(cam_frame, bg="#1e1e1e")
        self.camera_label.pack(padx=4, pady=4)

        # Cột phải: nút điều khiển, thanh trạng thái, danh sách nước, gợi ý, chatbot
        right = ttk.Frame(main)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        btn_frame = ttk.Frame(right)
        btn_frame.pack(side=tk.TOP, fill=tk.X, pady=(0, 6))
        buttons = [
            ("Chọn 4 góc", self.on_calibrate),
            ("Hoàn tác", self.on_undo),
            ("Lật bàn", self.on_flip),
            ("Ván mới", self.on_new_game),
            ("Lưu PGN", self.on_save_pgn),
            ("Phân tích", self.on_analyze),
            ("Tổng kết ván", self.on_summary),
        ]
        self.buttons: dict[str, ttk.Button] = {}
        for idx, (label, cmd) in enumerate(buttons):
            btn = ttk.Button(btn_frame, text=label, command=cmd)
            btn.grid(row=idx // 4, column=idx % 4, padx=2, pady=2, sticky="ew")
            self.buttons[label] = btn

        self.extra_buttons: dict[str, ttk.Button] = {}
        extra_actions = [
            ("Tự tìm góc", self.on_auto_calibrate),
            ("Học bộ cờ", self.on_open_finetune),
        ]
        for offset, (label, cmd) in enumerate(extra_actions, start=len(buttons)):
            btn = ttk.Button(btn_frame, text=label, command=cmd)
            btn.grid(row=offset // 4, column=offset % 4, padx=2, pady=2, sticky="ew")
            self.extra_buttons[label] = btn

        # Thanh 4 nút quân phong cấp ẩn mặc định, chỉ hiện ngay trước thanh trạng thái khi nước cuối là phong cấp
        self.promo_frame = ttk.LabelFrame(right, text="Quân phong cấp (Tự động hoặc chọn 1-click)")
        promo_options = (
            ("♛ Hậu (mặc định)", chess.QUEEN),
            ("♞ Mã", chess.KNIGHT),
            ("♜ Xe", chess.ROOK),
            ("♝ Tượng", chess.BISHOP),
        )
        self.promo_buttons: dict[int, ttk.Button] = {}
        for col_idx, (p_label, p_type) in enumerate(promo_options):
            p_btn = ttk.Button(
                self.promo_frame,
                text=p_label,
                command=lambda pt=p_type: self.on_select_promotion(pt),
            )
            p_btn.grid(row=0, column=col_idx, padx=3, pady=3, sticky="ew")
            self.promo_buttons[p_type] = p_btn

        self._status_bar = ttk.Label(right, textvariable=self.status_var, relief=tk.SUNKEN, anchor="w", padding=4)
        self._status_bar.pack(side=tk.TOP, fill=tk.X, pady=(0, 6))

        # Danh sách nước đi (có thanh cuộn + lăn chuột Linux, nước sai tô đỏ, bấm vào xem lại thế cờ)
        moves_frame = ttk.LabelFrame(right, text="Danh sách nước đi")
        moves_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=False, pady=(0, 6))
        self.moves_listbox = tk.Listbox(moves_frame, height=10, exportselection=False)
        scrollbar_cls = getattr(ttk, "Scrollbar", None) or getattr(tk, "Scrollbar", None)
        if scrollbar_cls is not None and hasattr(self.moves_listbox, "yview"):
            moves_scroll = scrollbar_cls(moves_frame, orient="vertical", command=self.moves_listbox.yview)
            self.moves_listbox.configure(yscrollcommand=moves_scroll.set)
            moves_scroll.pack(side=tk.RIGHT, fill=tk.Y, pady=4, padx=(0, 4))
            self._bind_linux_mousewheel(self.moves_listbox)
        self.moves_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.moves_listbox.bind("<<ListboxSelect>>", self.on_select_move)

        # Bảng gợi ý nước đi (tối đa 3 nước + checkbox bật/tắt mặc định bật)
        sugg_frame = ttk.LabelFrame(right, text="Gợi ý (Suggestions)")
        sugg_frame.pack(side=tk.TOP, fill=tk.X, pady=(0, 6))
        self.suggestions_check = ttk.Checkbutton(
            sugg_frame,
            text="Hiển thị gợi ý",
            variable=self.show_suggestions_var,
            command=self.on_toggle_suggestions,
        )
        self.suggestions_check.pack(anchor="w", padx=4, pady=(2, 0))
        self.suggestions_text = tk.Text(sugg_frame, height=5, state=tk.DISABLED, wrap=tk.WORD)
        self.suggestions_text.pack(fill=tk.X, padx=4, pady=4)

        # Khung chatbot (kèm thanh cuộn dọc)
        chat_frame = ttk.LabelFrame(right, text="Chatbot phân tích")
        chat_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        chat_body = ttk.Frame(chat_frame)
        chat_body.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.chat_log = tk.Text(chat_body, height=9, state=tk.DISABLED, wrap=tk.WORD)
        if scrollbar_cls is not None and hasattr(self.chat_log, "yview"):
            chat_scroll = scrollbar_cls(chat_body, orient="vertical", command=self.chat_log.yview)
            self.chat_log.configure(yscrollcommand=chat_scroll.set)
            chat_scroll.pack(side=tk.RIGHT, fill=tk.Y)
            self._bind_linux_mousewheel(self.chat_log)
        self.chat_log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        chat_input_row = ttk.Frame(chat_frame)
        chat_input_row.pack(fill=tk.X, padx=4, pady=(0, 4))
        self.chat_entry = ttk.Entry(chat_input_row, textvariable=self.chat_input_var)
        self.chat_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.chat_entry.bind("<Return>", lambda _e: self.on_send_chat())
        self.send_button = ttk.Button(chat_input_row, text="Gửi", command=self.on_send_chat)
        self.send_button.pack(side=tk.LEFT)

    def _bind_linux_mousewheel(self, widget: Any) -> None:
        """Hỗ trợ lăn con lăn chuột mượt mà trên Linux X11/Wayland (Button-4/Button-5) và MouseWheel."""
        if not hasattr(widget, "bind") or not hasattr(widget, "yview_scroll"):
            return
        widget.bind("<Button-4>", lambda _e: (widget.yview_scroll(-3, "units"), "break")[1])
        widget.bind("<Button-5>", lambda _e: (widget.yview_scroll(3, "units"), "break")[1])
        widget.bind(
            "<MouseWheel>",
            lambda e: (widget.yview_scroll(-1 if e.delta > 0 else 1, "units"), "break")[1],
        )

    def _schedule_poll(self) -> None:
        self._after_id = self.root.after(POLL_INTERVAL_MS, self._poll_camera)

    def _poll_camera(self) -> None:
        self._drain_ui_queue()
        if self._pending_analysis_future is not None and self._pending_analysis_future.done():
            self._pending_analysis_future = None
            done_state = self.app_state.snapshot()
            self.refresh_display(done_state)
            weak_cnt = sum(1 for m in done_state.moves if m.classification in WRONG_CLASSIFICATIONS)
            self.status_var.set(
                f"Đã phân tích xong {len(done_state.moves)} nước ({weak_cnt} nước cần xem lại)."
            )
            self.append_chat(
                "Hệ thống",
                f"Stockfish đã phân tích xong {len(done_state.moves)} nước "
                f"(phát hiện {weak_cnt} nước chưa tối ưu, đã tô đỏ trong danh sách). "
                "Bạn có thể bấm 'Tổng kết ván' hoặc đặt câu hỏi phân tích.",
            )
        if self.cap is not None:
            try:
                frame = read_frame(self.cap)
                self.last_frame = frame
                if self.app_state.pipeline.calibration is None and not self._auto_calib_attempted:
                    self._auto_calib_attempted = True
                    self.on_auto_calibrate()
                state = self.app_state.tick(frame)
                if state.status == "lost":
                    self._lost_streak += 1
                    # Tự động căn lại 4 góc bằng OpenCV nếu bàn cờ bị xê dịch dẫn tới lost liên tục
                    if self._lost_streak == 20:
                        if self.on_auto_calibrate():
                            state = self.app_state.snapshot()
                else:
                    self._lost_streak = 0
                self.refresh_display(state)
            except Exception as exc:
                self.status_var.set(f"Lỗi camera: {exc}")
        else:
            self.refresh_display(self.app_state.snapshot())
        self._schedule_poll()

    def _drain_ui_queue(self) -> None:
        while True:
            try:
                cb = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            try:
                cb()
            except Exception:
                pass

    def _set_text_widget(self, widget: tk.Text, content: str) -> None:
        widget.configure(state=tk.NORMAL)
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, content)
        widget.configure(state=tk.DISABLED)

    def append_chat(self, speaker: str, message: str) -> None:
        """Thêm một dòng hội thoại vào khung chatbot."""
        self.chat_log.configure(state=tk.NORMAL)
        self.chat_log.insert(tk.END, f"{speaker}: {message}\n\n")
        self.chat_log.see(tk.END)
        self.chat_log.configure(state=tk.DISABLED)

    def _sync_coach(self, moves: Sequence[MoveRecord]) -> None:
        start_fen = getattr(self.app_state.pipeline, "start_fen", None)
        self.coach = build_coach(moves_to_report_rows(moves, start_fen=start_fen), env=self._env)

    def refresh_display(self, state: DisplayState) -> None:
        """Cập nhật toàn bộ bàn cờ, thanh eval, camera preview, danh sách nước và gợi ý."""
        self.last_state = state
        if self.selected_ply is not None and self.selected_ply > len(state.moves):
            self.selected_ply = None

        if self.selected_ply is not None:
            board, last_mv = board_at_ply(state.moves, self.selected_ply)
        else:
            board = chess.Board(state.fen)
            last_mv = chess.Move.from_uci(state.moves[-1].uci) if state.moves else None

        wrong_moves: list[str] = []
        if self.selected_ply is not None and 1 <= self.selected_ply <= len(state.moves):
            rec = state.moves[self.selected_ply - 1]
            if rec.classification in WRONG_CLASSIFICATIONS:
                wrong_moves.append(rec.uci)
        elif state.moves and state.moves[-1].classification in WRONG_CLASSIFICATIONS:
            wrong_moves.append(state.moves[-1].uci)

        arrows: list[str] = []
        if self.selected_ply is None and self.show_suggestions_var.get() and state.candidates:
            top_uci = state.candidates[0].get("move_uci")
            if top_uci:
                arrows.append(str(top_uci))

        board_key = (
            board.fen(),
            last_mv.uci() if last_mv is not None else None,
            self.flipped,
            tuple(wrong_moves),
            tuple(arrows),
        )
        if board_key != self._last_board_render_key or self._board_photo is None:
            self._last_board_render_key = board_key
            board_img = render_board_image(
                board,
                last_move=last_mv,
                flipped=self.flipped,
                size=BOARD_SIZE,
                wrong_moves=wrong_moves or None,
                arrows=arrows or None,
                piece_images=self.piece_images,
            )
            self._board_photo = tk.PhotoImage(master=self.root, data=bgr_to_ppm_bytes(board_img))
            self.board_label.configure(image=self._board_photo)

        win_pct = round(50.0 if state.win_pct is None else float(state.win_pct), 1)
        eval_key = (win_pct, self.flipped)
        if eval_key != self._last_eval_render_key or self._eval_photo is None:
            self._last_eval_render_key = eval_key
            eval_img = render_eval_bar(win_pct, height=BOARD_SIZE, flipped=self.flipped, width=EVAL_BAR_WIDTH)
            self._eval_photo = tk.PhotoImage(master=self.root, data=bgr_to_ppm_bytes(eval_img))
            self.eval_label.configure(image=self._eval_photo)

        corners = (
            self.app_state.pipeline.calibration.corners
            if self.app_state.pipeline.calibration is not None
            else None
        )
        cam_img = draw_camera_preview(self.last_frame, corners=corners, size=PREVIEW_SIZE)
        self._cam_photo = tk.PhotoImage(master=self.root, data=bgr_to_ppm_bytes(cam_img))
        self.camera_label.configure(image=self._cam_photo)

        # Chỉ cập nhật danh sách nước đi khi thực sự có thay đổi (không xóa/giật cuộn mỗi 50ms)
        move_entries: list[tuple[str, bool]] = []
        for rec in state.moves:
            prefix = f"{rec.move_number}." if rec.turn == "white" else f"{rec.move_number}..."
            is_wrong = rec.classification in WRONG_CLASSIFICATIONS
            if is_wrong:
                loss_txt = f", -{rec.cp_loss} cp" if rec.cp_loss is not None else ""
                tag = f" [{rec.classification}{loss_txt}]"
            else:
                tag = ""
            move_entries.append((f"{prefix} {rec.san}{tag}", is_wrong))

        if move_entries != self._last_move_entries:
            prev_len = len(self._last_move_entries) if self._last_move_entries is not None else 0
            self._last_move_entries = move_entries
            self.moves_listbox.delete(0, tk.END)
            for idx, (line_txt, is_wrong) in enumerate(move_entries):
                self.moves_listbox.insert(tk.END, line_txt)
                if is_wrong:
                    self.moves_listbox.itemconfig(idx, fg="red")
            if self.selected_ply is not None and 1 <= self.selected_ply <= len(move_entries):
                if hasattr(self.moves_listbox, "selection_set"):
                    self.moves_listbox.selection_set(self.selected_ply - 1)
                if hasattr(self.moves_listbox, "see"):
                    self.moves_listbox.see(self.selected_ply - 1)
            elif len(move_entries) > prev_len and hasattr(self.moves_listbox, "see"):
                self.moves_listbox.see(tk.END)

        # Chỉ cập nhật bảng gợi ý khi nội dung thay đổi và ghi rõ đang gợi ý cho bên nào
        if not self.show_suggestions_var.get():
            sugg_content = "Gợi ý đang tắt."
        elif state.candidates:
            live_board = chess.Board(state.fen)
            turn_label = "TRẮNG" if live_board.turn == chess.WHITE else "ĐEN"
            reached = state.candidates[0].get("depth") or getattr(self.app_state, "suggestion_depth", 24)
            header = f"[Lượt {turn_label} đi — Stockfish depth {reached}]"
            sugg_content = "\n".join([header, *format_suggestions(state.candidates, max_items=3)])
        else:
            sugg_content = "Chưa có gợi ý từ engine."

        if sugg_content != self._last_sugg_content:
            self._last_sugg_content = sugg_content
            self._set_text_widget(self.suggestions_text, sugg_content)

        # Hiện/ẩn hàng nút phong cấp chỉ khi nước cuối cùng của ván là phong cấp
        last_rec = state.moves[-1] if state.moves else None
        last_ply = last_rec.ply if last_rec is not None else 0
        is_promo = last_rec is not None and len(last_rec.uci) == 5
        if self._promo_dismissed_ply is not None and last_ply != self._promo_dismissed_ply:
            self._promo_dismissed_ply = None
        should_show_promo = is_promo and self._promo_dismissed_ply != last_ply
        if should_show_promo and not self._promo_visible:
            self.promo_frame.pack(side=tk.TOP, fill=tk.X, pady=(0, 6), before=self._status_bar)
            self._promo_visible = True
        elif not should_show_promo and self._promo_visible:
            self.promo_frame.pack_forget()
            self._promo_visible = False

        # Cập nhật thanh trạng thái
        status_parts = [f"Trạng thái: {state.status}"]
        if state.last_move:
            status_parts.append(f"Nước gần nhất: {state.last_move}")
        if self.selected_ply is not None:
            status_parts.append(f"Đang xem ply {self.selected_ply}")
        if state.notice:
            status_parts.append(state.notice)
        if state.warning:
            status_parts.append(f"Cảnh báo: {state.warning}")
        if self._camera_warning:
            status_parts.append(f"Cảnh báo camera: {self._camera_warning}")
        if self._pieces_warning:
            status_parts.append(f"Cảnh báo: {self._pieces_warning}")
        self.status_var.set(" | ".join(status_parts))

    # --- Quản lý chọn camera ---

    def _populate_camera_options(self, cameras: Sequence[CameraInfo]) -> None:
        """Cập nhật danh sách camera trong Combobox và giữ mục chọn hiện tại."""
        options: list[tuple[str, int | str | None]] = [(camera_label(info), info.index) for info in cameras]
        known_sources = {src for _, src in options}
        if self.camera_source is not None and self.camera_source not in known_sources:
            suffix = " — đang dùng" if self.cap is not None else ""
            options.insert(0, (f"{self.camera_source}{suffix}", self.camera_source))
        options.append((CUSTOM_CAMERA_OPTION, None))
        self._camera_options = options

        if self.camera_combo is None:
            return
        labels = [lbl for lbl, _ in options]
        self.camera_combo.configure(values=labels)
        selected_idx: int | None = None
        for idx, (_lbl, src) in enumerate(options):
            if src is not None and src == self.camera_source:
                selected_idx = idx
                break
        if selected_idx is not None and hasattr(self.camera_combo, "current"):
            self.camera_combo.current(selected_idx)
        elif selected_idx is not None and hasattr(self.camera_combo, "set"):
            self.camera_combo.set(labels[selected_idx])
        elif labels and hasattr(self.camera_combo, "set"):
            self.camera_combo.set(labels[0] if self.camera_source is None else str(self.camera_source))

    def on_refresh_cameras(self) -> None:
        """Quét danh sách camera khả dụng ở luồng nền và cập nhật Combobox qua _ui_queue."""
        if self._camera_scanning:
            return
        self._camera_scanning = True
        skip: tuple[int, ...] = (
            (self.camera_source,)
            if self.cap is not None and isinstance(self.camera_source, int)
            else ()
        )

        def _worker() -> None:
            try:
                found = list_cameras(skip_indices=skip)
            except Exception:
                found = []

            def _apply() -> None:
                self._camera_scanning = False
                self._populate_camera_options(found)

            self._ui_queue.put(_apply)

        self._camera_scan_executor.submit(_worker)

    def on_camera_selected(self, _event: Any = None) -> None:
        """Xử lý khi người dùng chọn một mục trong Combobox camera."""
        if self.camera_combo is None:
            return
        selected_label = self.camera_combo.get()
        if selected_label == CUSTOM_CAMERA_OPTION:
            raw = simpledialog.askstring(
                "Nguồn camera",
                "Nhập URL (http/rtsp) hoặc đường dẫn video:",
                parent=self.root,
            )
            if not raw:
                self._populate_camera_options(())
                return
            self.switch_camera(raw)
            return

        for label, src in self._camera_options:
            if label == selected_label and src is not None:
                if src == self.camera_source and self.cap is not None:
                    return
                self.switch_camera(src)
                return

    def switch_camera(self, source: int | str) -> bool:
        """Đổi sang nguồn camera mới; chỉ đóng camera cũ nếu mở mới thành công."""
        try:
            normalized = normalize_source(source)
        except ValueError as exc:
            self._camera_warning = str(exc)
            self.status_var.set(f"Cảnh báo camera: {exc}")
            return False

        try:
            new_cap, _ = open_camera(normalized)
        except (CameraError, Exception) as exc:
            self._camera_warning = f"Không mở được camera {normalized}: {exc}"
            self.status_var.set(f"Cảnh báo camera: {self._camera_warning}")
            return False

        old_cap = self.cap
        self.cap = new_cap
        self.camera_source = normalized
        self._camera_warning = None
        self.last_frame = None
        if old_cap is not None and old_cap is not new_cap:
            try:
                old_cap.release()
            except Exception:
                pass

        # Đặt lại hiệu chuẩn trong bộ nhớ để tự tìm 4 góc cho camera mới (không ghi đè calibration.json)
        self.app_state.pipeline.tracker.reset()
        self.app_state.pipeline.calibration = None
        self.app_state.pipeline.status = "no_calibration"
        self._auto_calib_attempted = False
        self._lost_streak = 0

        try:
            save_camera_preference(normalized)
        except Exception:
            pass

        self._populate_camera_options(())
        self.refresh_display(self.app_state.snapshot())
        self.status_var.set(f"Đã chuyển sang camera: {normalized}")
        return True

    # --- Các callback nút bấm và sự kiện UI ---

    def on_select_promotion(self, piece_type: int) -> None:
        """Đổi quân phong cấp gần nhất bằng 1 click chuột, hoặc chọn sẵn quân mặc định cho lần phong cấp tới."""
        names = {
            chess.QUEEN: "Hậu (Q)",
            chess.KNIGHT: "Mã (N)",
            chess.ROOK: "Xe (R)",
            chess.BISHOP: "Tượng (B)",
        }
        self.app_state.pipeline.decoder.default_promotion = piece_type
        snap_before = self.app_state.snapshot()
        if snap_before.moves:
            self._promo_dismissed_ply = snap_before.moves[-1].ply
        if self.app_state.override_promotion(piece_type):
            snap = self.app_state.snapshot()
            self.refresh_display(snap)
            self.status_var.set(f"Đã đổi quân phong cấp thành {names.get(piece_type, '')}!")
        else:
            self.refresh_display(snap_before)
            self.status_var.set(
                f"Đã chọn mặc định phong {names.get(piece_type, '')} cho lần tốt chạm hàng cuối tiếp theo."
            )

    def on_select_move(self, _event: Any = None) -> None:
        """Hiển thị thế cờ tại nước đi được người dùng bấm chọn."""
        sel = self.moves_listbox.curselection()
        if not sel:
            return
        idx = int(sel[0])
        self.selected_ply = idx + 1
        self.refresh_display(self.last_state)

    def on_toggle_suggestions(self) -> None:
        """Bật/tắt hiển thị gợi ý nước đi."""
        self.refresh_display(self.last_state)

    def _score_warped_against_current_board(self, warped_bgr: np.ndarray) -> float:
        """Chấm điểm hướng xoay bàn cờ dựa trên xác suất SquareNet khớp thế cờ hiện tại."""
        pipe = self.app_state.pipeline
        probs = pipe.classify_all_squares(warped_bgr)
        expected = np.asarray(board_to_states(pipe.board), dtype=np.int64)
        return float(probs[np.arange(64), expected].sum())

    def on_auto_calibrate(self) -> bool:
        """Tự động phát hiện 4 góc bàn cờ bằng OpenCV + SquareNet mà không cần bấm tay."""
        if self.last_frame is None or self.last_frame.size == 0:
            self.status_var.set("Chưa có khung hình từ camera để tự tìm góc.")
            return False
        cal = auto_detect_board(
            self.last_frame,
            score_warped_fn=self._score_warped_against_current_board,
        )
        if cal is None:
            self.status_var.set("OpenCV chưa thấy rõ 4 góc bàn cờ — hãy để bàn cờ đủ sáng hoặc bấm 'Chọn 4 góc'.")
            return False
        self.app_state.pipeline.set_calibration(cal)
        save_calibration(cal, self.calibration_path)
        self._lost_streak = 0
        self.refresh_display(self.app_state.snapshot())
        self.status_var.set(f"Đã tự động nhận diện 4 góc bàn cờ & lưu vào {self.calibration_path}")
        return True

    def _get_warped_for_finetune(self) -> tuple[np.ndarray | None, bool]:
        cal = self.app_state.pipeline.calibration
        if self.last_frame is None or cal is None:
            return None, False
        warped = cal.warp(self.last_frame)
        hand = self.last_state.status == "hand"
        return warped, hand

    def _apply_finetuned_checkpoint(self, ckpt_path: Path) -> None:
        new_model = load_model_checkpoint(ckpt_path, device=self.app_state.pipeline.device)
        self.app_state.pipeline.set_model(new_model)
        self.refresh_display(self.app_state.snapshot())
        self.append_chat(
            "Hệ thống",
            f"Đã học xong & nạp tự động mô hình bộ cờ mới từ {ckpt_path}!",
        )

    def on_open_finetune(self) -> None:
        """Mở cửa sổ học bộ cờ mới hoàn toàn bằng giao diện chuột."""
        if self._finetune_dialog is not None:
            try:
                if self._finetune_dialog.win.winfo_exists():
                    self._finetune_dialog.win.lift()
                    return
            except Exception:
                pass
        self._finetune_dialog = FineTuneDialog(
            parent=self.root,
            get_warped_frame=self._get_warped_for_finetune,
            get_base_model=lambda: self.app_state.pipeline.model,
            on_model_updated=self._apply_finetuned_checkpoint,
            on_auto_calibrate=self.on_auto_calibrate,
            piece_images=self.piece_images,
            bgr_to_ppm=bgr_to_ppm_bytes,
            out_checkpoint=finetune_model_dir() / "custom_board.pt",
        )

    def on_calibrate(self) -> None:
        """Chọn 4 góc trực tiếp bằng chuột trên khung camera (hoặc nhập tọa độ khi chạy không camera)."""
        if self.last_frame is not None and self.last_frame.size > 0:
            try:
                cal = _select_corners_interactive(self.last_frame)
            except Exception as exc:
                messagebox.showerror("Lỗi hiệu chuẩn", str(exc), parent=self.root)
                return
            if cal is None:
                return
            self.app_state.pipeline.set_calibration(cal)
            save_calibration(cal, self.calibration_path)
            self.status_var.set(f"Đã lưu hiệu chuẩn 4 góc vào {self.calibration_path}")
            self.refresh_display(self.app_state.snapshot())
            return

        raw = simpledialog.askstring(
            "Chọn 4 góc",
            "Nhập 4 góc x1,y1;x2,y2;x3,y3;x4,y4 (TL;TR;BR;BL):",
            parent=self.root,
        )
        if not raw:
            return
        try:
            pts = []
            for pair in raw.split(";"):
                xs, ys = pair.strip().split(",")
                pts.append([float(xs), float(ys)])
            if len(pts) != 4:
                raise ValueError("Cần đúng 4 cặp tọa độ.")
            cal = BoardCalibration(
                corners=np.asarray(pts, dtype=np.float32),
                corner_order=DEFAULT_CORNER_ORDER,
                white_side="bottom",
            )
            self.app_state.pipeline.set_calibration(cal)
            save_calibration(cal, self.calibration_path)
            self.status_var.set(f"Đã lưu hiệu chuẩn 4 góc vào {self.calibration_path}")
            self.refresh_display(self.app_state.snapshot())
        except Exception as exc:
            messagebox.showerror("Lỗi hiệu chuẩn", str(exc), parent=self.root)

    def on_undo(self) -> None:
        """Hoàn tác nước đi gần nhất."""
        self.selected_ply = None
        self.app_state.undo()
        self.refresh_display(self.app_state.snapshot())

    def on_flip(self) -> None:
        """Lật hướng bàn cờ 180 độ."""
        self.flipped = not self.flipped
        self.app_state.flip()
        self.refresh_display(self.app_state.snapshot())

    def on_new_game(self) -> None:
        """Bắt đầu ván mới (tự lưu PGN nếu đã có nước đi)."""
        self.selected_ply = None
        self.app_state.reset()
        if self._auto_poll and self.app_state.suggestions_enabled:
            self.app_state.request_suggestion()
        self.refresh_display(self.app_state.snapshot())

    def on_save_pgn(self) -> Path | None:
        """Lưu ván cờ hiện tại ra file PGN."""
        target = filedialog.asksaveasfilename(
            parent=self.root,
            defaultextension=".pgn",
            filetypes=[("PGN files", "*.pgn"), ("All files", "*.*")],
        )
        if not target:
            return None
        saved = self.app_state.save_pgn(target)
        self.status_var.set(f"Đã lưu PGN: {saved}")
        return saved

    def on_analyze(self) -> None:
        """Yêu cầu chạy phân tích Stockfish toàn ván ở nền."""
        fut = self.app_state.request_analysis()
        if fut is None:
            self.status_var.set("Chưa có nước đi để phân tích.")
        else:
            self._pending_analysis_future = fut
            self.status_var.set("Đang phân tích ván cờ bằng Stockfish...")

    def _needs_auto_analysis(self, moves: Sequence[MoveRecord]) -> bool:
        return (
            bool(moves)
            and self.app_state.suggestions_enabled
            and any(m.classification is None for m in moves)
        )

    def on_summary(self) -> str:
        """Tổng kết ván cờ và hiển thị vào khung chatbot (chạy nền khi GUI đang hoạt động)."""
        state = self.app_state.snapshot()
        if not self._auto_poll:
            self._sync_coach(state.moves)
            summary = format_game_summary(state.moves, coach=self.coach)
            self.append_chat("Tổng kết ván", summary)
            return summary

        if not state.moves:
            msg = "Chưa có nước đi nào để tổng kết."
            self.append_chat("Tổng kết ván", msg)
            return msg

        need_sf = self._needs_auto_analysis(state.moves)
        fut = self.app_state.request_analysis() if need_sf else self._pending_analysis_future
        self._pending_analysis_future = None
        self.status_var.set("Đang chạy Stockfish & Chatbot tổng kết ván cờ...")

        def _worker() -> None:
            if fut is not None:
                try:
                    fut.result(timeout=120.0)
                except Exception:
                    pass
            fresh = self.app_state.snapshot()
            start_fen = getattr(self.app_state.pipeline, "start_fen", None)
            coach = build_coach(moves_to_report_rows(fresh.moves, start_fen=start_fen), env=self._env)
            summary_text = format_game_summary(fresh.moves, coach=coach)

            def _apply() -> None:
                self.coach = coach
                self.refresh_display(fresh)
                self.append_chat("Tổng kết ván", summary_text)
                self.status_var.set("Đã hoàn thành tổng kết ván cờ.")

            self._ui_queue.put(_apply)

        self._chat_executor.submit(_worker)
        return "Đang tổng kết..."

    def on_send_chat(self) -> str:
        """Gửi câu hỏi tới ChessCoach, hoặc đi nước cờ nếu đầu vào là nước UCI/SAN hợp lệ."""
        question = self.chat_input_var.get().strip()
        if not question:
            return ""
        self.chat_input_var.set("")
        state = self.app_state.snapshot()
        alt_boards = getattr(self.app_state.pipeline, "_alt_boards", ())
        move = _parse_legal_move(chess.Board(state.fen), question, alt_boards=alt_boards)
        if move is not None:
            self.selected_ply = None
            record = self.app_state.push_uci(move.uci())
            self.refresh_display(self.app_state.snapshot())
            reply = f"Đã đi nước {record.san} ({record.uci})."
            self.append_chat("Bạn", question)
            self.append_chat("Hệ thống", reply)
            return reply

        if not self._auto_poll:
            self._sync_coach(state.moves)
            self.append_chat("Bạn", question)
            answer = self.coach.ask(question)
            self.append_chat("Coach", answer)
            return answer

        self.append_chat("Bạn", question)
        need_sf = self._needs_auto_analysis(state.moves)
        fut = self.app_state.request_analysis() if need_sf else self._pending_analysis_future
        self._pending_analysis_future = None
        self.status_var.set("Coach đang phân tích câu trả lời...")

        def _worker() -> None:
            if fut is not None:
                try:
                    fut.result(timeout=120.0)
                except Exception:
                    pass
            fresh = self.app_state.snapshot()
            start_fen = getattr(self.app_state.pipeline, "start_fen", None)
            coach = build_coach(moves_to_report_rows(fresh.moves, start_fen=start_fen), env=self._env)
            ans = coach.ask(question)

            def _apply() -> None:
                self.coach = coach
                self.refresh_display(fresh)
                self.append_chat("Coach", ans)
                self.status_var.set("Coach đã trả lời.")

            self._ui_queue.put(_apply)

        self._chat_executor.submit(_worker)
        return "Đang phân tích..."

    def close(self) -> None:
        """Dừng vòng lặp poll, đóng camera và AppState."""
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        self._chat_executor.shutdown(wait=False, cancel_futures=True)
        self._camera_scan_executor.shutdown(wait=False, cancel_futures=True)
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        self.app_state.close()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Đọc tham số dòng lệnh; chỉ yêu cầu --checkpoint theo quy ước checkpoint."""
    parser = argparse.ArgumentParser(description="ChessVision Tkinter desktop app")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Đường dẫn file model.pt (mặc định tự chọn models/custom_board.pt -> models/model.pt -> runs/*)",
    )
    parser.add_argument("--camera", default=None, help="Chỉ số camera thật (0, 1, ...) hoặc URL/đường dẫn video")
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="Liệt kê các camera khả dụng rồi thoát",
    )
    parser.add_argument("--calibration", type=Path, default=default_calibration_path())
    parser.add_argument("--stockfish", type=Path, default=None)
    parser.add_argument("--games-dir", type=Path, default=default_games_dir())
    parser.add_argument("--pieces-dir", type=Path, default=assets_pieces_dir(), help="Thư mục chứa 12 ảnh PNG quân cờ")
    parser.add_argument("--fen", type=str, default=None, help="FEN thế cờ bắt đầu (mặc định thế xuất phát)")
    parser.add_argument("--margin-threshold", type=float, default=1.2, help="Ngưỡng biên độ log-prob cho MoveDecoder")
    return parser.parse_args(argv)


def resolve_default_checkpoint(explicit: Path | None) -> Path:
    """Tự động chọn checkpoint tốt nhất hiện có nếu người dùng mở thẳng ứng dụng."""
    if explicit is not None:
        return explicit
    found = find_checkpoint()
    if found is not None:
        return found
    return finetune_model_dir() / "model.pt"


def main(argv: Sequence[str] | None = None) -> None:
    """Điểm vào CLI cho ứng dụng Tkinter ChessVision."""
    args = parse_args(argv)
    if args.list_cameras:
        cameras = list_cameras()
        if not cameras:
            print("Không tìm thấy camera khả dụng nào.")
        else:
            for info in cameras:
                print(camera_label(info))
        return

    ckpt_path = resolve_default_checkpoint(args.checkpoint)
    infer_device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model_checkpoint(ckpt_path)
    if infer_device != "cpu":
        model = model.to(infer_device)
    calibration = load_calibration(args.calibration) if args.calibration.is_file() else None
    decoder = MoveDecoder(margin_threshold=args.margin_threshold)
    pipeline = LivePipeline(
        model=model,
        calibration=calibration,
        decoder=decoder,
        device=infer_device,
        start_fen=args.fen,
    )
    pipeline.tracker.full_scan_on_activity = True
    pipeline.tracker.settle_frames = 10

    resolved_stockfish: Path | None = args.stockfish if args.stockfish is not None else find_stockfish()

    app_env = dict(os.environ)

    has_sf = resolved_stockfish is not None
    sf_cfg = optimal_analysis_config()
    app_state = AppState(
        pipeline=pipeline,
        games_dir=args.games_dir,
        stockfish_path=resolved_stockfish,
        analysis_config=sf_cfg,
        suggestion_depth=24,
        enable_suggestions=has_sf,
    )
    raw_source: int | str | None = args.camera
    if raw_source is None:
        raw_source = load_camera_preference()
    if raw_source is None:
        raw_source = 0
    try:
        cam_source: int | str = normalize_source(raw_source)
    except ValueError:
        cam_source = 0

    cap: Any | None = None
    camera_warning: str | None = None
    try:
        cap, _ = open_camera(cam_source)
    except CameraError as exc:
        cap = None
        camera_warning = f"Không mở được camera {cam_source}: {exc}. Hãy chọn camera khác."

    root = tk.Tk()
    app = ChessVisionApp(
        root,
        app_state,
        cap=cap,
        calibration_path=args.calibration,
        pieces_dir=args.pieces_dir,
        env=app_env,
        camera_source=cam_source,
        camera_warning=camera_warning,
    )
    sf_label = str(resolved_stockfish or os.environ.get("STOCKFISH_PATH") or "chưa cài")
    eng_info = f"{sf_cfg.engine.threads} luồng, {sf_cfg.engine.hash_mb}MB Hash, depth 24"
    app.append_chat(
        "Hệ thống",
        f"Sẵn sàng! Vision: {infer_device.upper()} | Stockfish: {sf_label} ({eng_info}).\n"
        "Gợi ý tối đa sức mạnh đang bật. Khi chơi xong (hoặc giữa ván), bấm 'Tổng kết ván' "
        "hoặc gõ câu hỏi phân tích.",
    )
    if has_sf and cap is not None:
        app_state.request_suggestion()
    root.protocol("WM_DELETE_WINDOW", lambda: (app.close(), root.destroy()))
    try:
        root.mainloop()
    finally:
        app.close()


if __name__ == "__main__":
    main()
