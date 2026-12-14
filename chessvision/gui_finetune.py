"""Hộp thoại và pipeline Fine-tune bộ cờ mới hoàn toàn trên giao diện Tkinter."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import copy
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

import chess
import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .board_view import render_board_image
from .decoder import board_to_states
from .model import SquareNet
from .paths import finetune_model_dir
from .squares import slice_squares_rgb
from .train import _augment_batch

PREVIEW_WARP_SIZE = 256
VIRTUAL_BOARD_SIZE = 256


def _extract_model_checkpoint_meta(model: SquareNet) -> tuple[dict[str, Any], dict[str, Any]]:
    """Trích xuất model_config và data_config chính xác từ đối tượng SquareNet đang chạy."""
    raw_mc = getattr(model, "model_config", None)
    if isinstance(raw_mc, dict):
        model_cfg: dict[str, Any] = {
            **raw_mc,
            "pretrained": False,
            "init_from": None,
        }
        if getattr(model, "imagenet_norm", False):
            model_cfg["imagenet_norm"] = True
    else:
        model_cfg = {
            "backbone": getattr(model, "backbone_name", "small_cnn"),
            "activation": getattr(model, "activation_name", "relu"),
            "freeze": getattr(model, "freeze_policy", "none"),
            "freeze_n": int(getattr(model, "freeze_n", 0)),
            "num_classes": int(getattr(model, "num_classes", 3)),
            "pretrained": False,
            "init_from": None,
        }
        if getattr(model, "imagenet_norm", False):
            model_cfg["imagenet_norm"] = True

    loaded_data = getattr(model, "_loaded_data_config", None) or {}
    data_cfg = {
        "margin": float(loaded_data.get("margin", 0.2)),
        "extra_top": float(loaded_data.get("extra_top", 0.0)),
        "tile_size": int(loaded_data.get("tile_size", 64)),
    }
    return model_cfg, data_cfg


def board_states_from_fen(fen: str | None) -> np.ndarray:
    """Chuyển FEN (hoặc 'empty' cho bàn trống không quân) thành mảng nhãn 64 ô (0/1/2)."""
    if fen is None or fen.strip().lower() == "empty":
        return np.zeros(64, dtype=np.int64)
    return np.asarray(board_to_states(chess.Board(fen)), dtype=np.int64)


def finetune_from_captured_boards(
    base_model: SquareNet,
    samples: Sequence[tuple[np.ndarray, str]],
    out_checkpoint: str | Path | None = None,
    epochs: int = 10,
    lr: float = 3e-4,
    batch_size: int = 64,
    device: str | None = None,
    progress_cb: Callable[[int, int, float, float], None] | None = None,
) -> dict[str, Any]:
    """Tinh chỉnh nhanh bản sao của base_model từ danh sách (warped_bgr_512, fen_or_empty)."""
    if len(samples) < 2:
        raise ValueError("Cần chụp ít nhất 2 mẫu bàn cờ để bắt đầu học.")

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg, data_cfg = _extract_model_checkpoint_meta(base_model)
    margin = float(data_cfg["margin"])
    extra_top = float(data_cfg["extra_top"])
    tile_size = int(data_cfg["tile_size"])

    xs_list: list[np.ndarray] = []
    ys_list: list[np.ndarray] = []
    for warped_bgr, fen_str in samples:
        tiles_rgb = slice_squares_rgb(
            warped_bgr,
            white_side="bottom",
            tile_size=tile_size,
            margin=margin,
            extra_top=extra_top,
        )
        # Chuyển (64, H, W, 3) uint8 -> (64, 3, H, W) float32 trong [0, 1]
        tiles_nchw = np.transpose(tiles_rgb, (0, 3, 1, 2)).astype(np.float32) / 255.0
        labels = board_states_from_fen(fen_str)
        xs_list.append(tiles_nchw)
        ys_list.append(labels)

    n_boards = len(xs_list)
    # Tách ~20% số mẫu cuối (tối thiểu 1 mẫu khi >= 4 mẫu) làm tập kiểm tra
    if n_boards >= 4:
        n_val = max(1, n_boards // 5)
        train_x = np.concatenate(xs_list[:-n_val], axis=0)
        train_y = np.concatenate(ys_list[:-n_val], axis=0)
        val_x = np.concatenate(xs_list[-n_val:], axis=0)
        val_y = np.concatenate(ys_list[-n_val:], axis=0)
    else:
        train_x = np.concatenate(xs_list, axis=0)
        train_y = np.concatenate(ys_list, axis=0)
        val_x = train_x
        val_y = train_y

    # Nhân bản nhẹ tập train nếu ít mẫu để mỗi epoch có đủ bước cập nhật gradient ổn định
    repeat_factor = max(1, min(6, 1024 // max(1, len(train_y))))
    if repeat_factor > 1:
        train_x = np.tile(train_x, (repeat_factor, 1, 1, 1))
        train_y = np.tile(train_y, (repeat_factor,))

    train_ds = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y))
    val_ds = TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_y))
    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=min(128, len(val_ds)), shuffle=False)

    tuned_model = copy.deepcopy(base_model).to(resolved_device)
    # Mở khóa các tham số phần phân loại và tầng đặc trưng cuối để thích nghi màu quân & góc camera mới
    for param in tuned_model.parameters():
        param.requires_grad = True
    if getattr(tuned_model, "backbone_name", "") in {"mobilenet_v3_small", "resnet18"}:
        tuned_model.apply_freeze("first_n_blocks", 2)

    trainable = [p for p in tuned_model.parameters() if p.requires_grad]
    anchor_params = [p.detach().clone() for p in trainable]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    # Trọng số lớp cân bằng nhẹ giữa ô trống, quân trắng, quân đen
    counts = np.bincount(train_y, minlength=3).astype(np.float32)
    inv = np.where(counts > 0, counts.sum() / (3.0 * np.maximum(counts, 1.0)), 1.0)
    inv = np.clip(inv, 0.5, 3.0)
    class_weights = torch.tensor(inv, dtype=torch.float32, device=resolved_device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_state = copy.deepcopy(tuned_model.state_dict())

    for epoch in range(1, epochs + 1):
        tuned_model.train()
        correct = 0
        total = 0
        for xb, yb in train_loader:
            xb = xb.to(resolved_device)
            yb = yb.to(resolved_device)
            xb = _augment_batch(xb, color_jitter=True)
            # Biến thiên gamma/độ tối ngẫu nhiên để quân Đen ở góc tối vẫn được nhận diện chắc chắn
            gamma = torch.empty((xb.size(0), 1, 1, 1), device=resolved_device).uniform_(0.72, 1.38)
            xb = torch.clamp(xb, 1e-4, 1.0).pow(gamma)
            optimizer.zero_grad(set_to_none=True)
            logits = tuned_model(xb)
            ce_loss = criterion(logits, yb)
            # L2-SP regularization giữ trí nhớ 100k ô gốc không bị quên khi học thêm ít mẫu mới
            l2_sp = sum((p - p0).pow(2).sum() for p, p0 in zip(trainable, anchor_params))
            loss = ce_loss + 1e-3 * l2_sp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += int(yb.size(0))
        scheduler.step()
        train_acc = correct / max(1, total)

        tuned_model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(resolved_device)
                yb = yb.to(resolved_device)
                logits = tuned_model(xb)
                vloss = criterion(logits, yb)
                bs = int(yb.size(0))
                val_loss_sum += float(vloss.item()) * bs
                val_correct += int((logits.argmax(dim=1) == yb).sum().item())
                val_total += bs

        val_loss = val_loss_sum / max(1, val_total)
        val_acc = val_correct / max(1, val_total)
        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in tuned_model.state_dict().items()}

        if progress_cb is not None:
            progress_cb(epoch, epochs, train_acc, val_acc)

    out_path = Path(out_checkpoint) if out_checkpoint is not None else finetune_model_dir() / "custom_board.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "model_config": model_cfg,
            "config": {"model": model_cfg, "data": data_cfg},
        },
        out_path,
    )
    return {
        "checkpoint": out_path,
        "num_boards": n_boards,
        "num_squares": n_boards * 64,
        "val_accuracy": best_val_acc,
        "device": resolved_device,
    }


def _draw_grid_overlay(warped_bgr: np.ndarray, size: int = PREVIEW_WARP_SIZE) -> np.ndarray:
    """Thu nhỏ bàn đã nắn thẳng và vẽ lưới 8x8 màu xanh lá để kiểm tra khớp ô."""
    vis = cv2.resize(warped_bgr, (size, size), interpolation=cv2.INTER_AREA)
    step = size // 8
    for k in range(1, 8):
        pos = k * step
        cv2.line(vis, (pos, 0), (pos, size), (0, 220, 0), 1)
        cv2.line(vis, (0, pos), (size, pos), (0, 220, 0), 1)
    return vis


class FineTuneDialog:
    """Cửa sổ hướng dẫn chụp mẫu & học bộ cờ mới hoàn toàn bằng chuột."""

    def __init__(
        self,
        parent: tk.Tk,
        get_warped_frame: Callable[[], tuple[np.ndarray | None, bool]],
        get_base_model: Callable[[], SquareNet],
        on_model_updated: Callable[[Path], None],
        on_auto_calibrate: Callable[[], bool],
        piece_images: dict[str, np.ndarray] | None = None,
        bgr_to_ppm: Callable[[np.ndarray], bytes] | None = None,
        out_checkpoint: Path | None = None,
    ) -> None:
        self.parent = parent
        self._get_warped_frame = get_warped_frame
        self._get_base_model = get_base_model
        self._on_model_updated = on_model_updated
        self._on_auto_calibrate = on_auto_calibrate
        self._piece_images = piece_images
        self._bgr_to_ppm = bgr_to_ppm
        self._out_checkpoint = out_checkpoint if out_checkpoint is not None else finetune_model_dir() / "custom_board.pt"

        self.board = chess.Board()
        self.empty_board_mode: bool = False
        self.selected_square: int | None = None
        self.samples: list[tuple[np.ndarray, str]] = []
        self._training = False
        self._ui_queue: queue.Queue[Callable[[], None]] = queue.Queue()

        self.win = tk.Toplevel(parent)
        self.win.title("Học bộ cờ mới (Fine-tune trực tiếp)")
        self.win.transient(parent)

        self._warp_photo: Any | None = None
        self._virt_photo: Any | None = None
        self._after_id: str | None = None

        self.info_var = tk.StringVar(
            master=self.win,
            value="Đã chụp: 0 mẫu (Khuyến nghị: chụp 8–20 thế cờ khác nhau rồi bấm Bắt đầu Học)",
        )
        self.status_var = tk.StringVar(
            master=self.win,
            value="Bước 1: Xếp bàn cờ thật khớp với Bàn cờ mẫu bên phải -> bấm 'Chụp mẫu này'.",
        )
        self.progress_var = tk.DoubleVar(master=self.win, value=0.0)

        self._build_ui()
        self._refresh_virtual_board()
        self._schedule_tick()
        self.win.protocol("WM_DELETE_WINDOW", self.close)

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.win, padding=10)
        outer.pack(fill=tk.BOTH, expand=True)

        guide = ttk.Label(
            outer,
            text=(
                "Hướng dẫn nhanh (100% dùng chuột, không cần gõ lệnh):\n"
                "1. Đảm bảo khung 'Camera đã nắn phẳng' bên trái khớp lưới 8x8 (quân Trắng ở dưới, Đen ở trên).\n"
                "2. Để đi quân trên 'Bàn cờ mẫu' bên phải: click chuột vào ô quân cần đi -> click ô đích (hoặc chọn Thế xuất phát / Bàn trống).\n"
                "3. Rút tay khỏi bàn cờ thật rồi bấm 'Chụp mẫu này'. Lặp lại ~10–20 thế cờ khác nhau -> bấm 'Bắt đầu Học bộ cờ'."
            ),
            justify=tk.LEFT,
        )
        guide.pack(side=tk.TOP, fill=tk.X, pady=(0, 8))

        mid = ttk.Frame(outer)
        mid.pack(side=tk.TOP, fill=tk.X)

        left_box = ttk.LabelFrame(mid, text="Camera đã nắn phẳng (Lưới 8x8)")
        left_box.pack(side=tk.LEFT, padx=(0, 8))
        self.warp_label = tk.Label(left_box, bg="#1e1e1e")
        self.warp_label.pack(padx=6, pady=6)
        ttk.Button(
            left_box,
            text="Tự tìm 4 góc (OpenCV)",
            command=self._handle_auto_calibrate,
        ).pack(fill=tk.X, padx=6, pady=(0, 6))

        right_box = ttk.LabelFrame(mid, text="Bàn cờ mẫu (Click 2 ô để đi quân)")
        right_box.pack(side=tk.LEFT)
        self.virt_label = tk.Label(right_box, bg="#222222")
        self.virt_label.pack(padx=6, pady=6)
        self.virt_label.bind("<Button-1>", self._on_click_virtual_board)

        board_btns = ttk.Frame(right_box)
        board_btns.pack(fill=tk.X, padx=6, pady=(0, 6))
        ttk.Button(board_btns, text="Thế xuất phát", command=self._set_start_pos).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 2)
        )
        ttk.Button(board_btns, text="Lùi 1 nước", command=self._undo_virtual_move).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=2
        )
        ttk.Button(board_btns, text="Bàn trống", command=self._set_empty_board).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(2, 0)
        )

        action_row = ttk.Frame(outer)
        action_row.pack(side=tk.TOP, fill=tk.X, pady=(10, 4))
        self.capture_btn = ttk.Button(
            action_row,
            text="Chụp mẫu này",
            command=self._capture_sample,
        )
        self.capture_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))

        self.remove_btn = ttk.Button(
            action_row,
            text="Xóa mẫu cuối",
            command=self._pop_sample,
        )
        self.remove_btn.pack(side=tk.LEFT, padx=4)

        self.train_btn = ttk.Button(
            action_row,
            text="Bắt đầu Học bộ cờ (Fine-tune)",
            command=self._start_training,
        )
        self.train_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))

        ttk.Label(outer, textvariable=self.info_var).pack(side=tk.TOP, anchor="w", pady=(4, 2))
        self.pbar = ttk.Progressbar(outer, variable=self.progress_var, maximum=100.0)
        self.pbar.pack(side=tk.TOP, fill=tk.X, pady=(0, 4))
        ttk.Label(outer, textvariable=self.status_var, relief=tk.SUNKEN, padding=4).pack(
            side=tk.TOP, fill=tk.X
        )

    def _handle_auto_calibrate(self) -> None:
        if self._on_auto_calibrate():
            self.status_var.set("OpenCV đã tự động căn chỉnh 4 góc bàn cờ thành công!")
        else:
            self.status_var.set("Chưa tự nhận ra 4 góc. Hãy để bàn cờ rõ dưới ánh sáng hoặc dùng 'Chọn 4 góc'.")

    def _set_start_pos(self) -> None:
        self.empty_board_mode = False
        self.selected_square = None
        self.board = chess.Board()
        self._refresh_virtual_board()
        self.status_var.set("Đã đặt bàn cờ mẫu về Thế xuất phát (32 quân).")

    def _set_empty_board(self) -> None:
        self.empty_board_mode = True
        self.selected_square = None
        self._refresh_virtual_board()
        self.status_var.set("Chế độ Bàn trống: hãy nhấc hết quân khỏi bàn thật rồi bấm 'Chụp mẫu này'.")

    def _undo_virtual_move(self) -> None:
        if self.empty_board_mode:
            self.empty_board_mode = False
            self._refresh_virtual_board()
            return
        self.selected_square = None
        if self.board.move_stack:
            mv = self.board.pop()
            self._refresh_virtual_board()
            self.status_var.set(f"Đã lùi lại nước {mv.uci()}.")
        else:
            self.status_var.set("Đang ở đầu ván, không còn nước để lùi.")

    def _on_click_virtual_board(self, event: Any) -> None:
        if self._training:
            return
        if self.empty_board_mode:
            self.empty_board_mode = False
        cell = VIRTUAL_BOARD_SIZE // 8
        col = max(0, min(7, int(event.x) // cell))
        row = max(0, min(7, int(event.y) // cell))
        sq = chess.square(col, 7 - row)

        if self.selected_square is None:
            piece = self.board.piece_at(sq)
            if piece is not None and piece.color == self.board.turn:
                self.selected_square = sq
                self.status_var.set(f"Đã chọn ô {chess.square_name(sq)} — hãy click ô đích.")
                self._refresh_virtual_board()
            return

        if sq == self.selected_square:
            self.selected_square = None
            self._refresh_virtual_board()
            return

        move = chess.Move(self.selected_square, sq)
        promo_move = chess.Move(self.selected_square, sq, promotion=chess.QUEEN)
        chosen: chess.Move | None = None
        if promo_move in self.board.legal_moves:
            chosen = promo_move
        elif move in self.board.legal_moves:
            chosen = move

        self.selected_square = None
        if chosen is not None:
            san = self.board.san(chosen)
            self.board.push(chosen)
            self.status_var.set(f"Đã đi {san} trên bàn mẫu. Hãy đi tương tự trên bàn thật rồi bấm 'Chụp mẫu này'.")
        else:
            # Nếu bấm sang quân khác cùng màu thì chuyển ô đang chọn
            piece = self.board.piece_at(sq)
            if piece is not None and piece.color == self.board.turn:
                self.selected_square = sq
                self.status_var.set(f"Đổi sang chọn ô {chess.square_name(sq)} — hãy click ô đích.")
            else:
                self.status_var.set("Nước đi không hợp lệ theo luật cờ vua.")
        self._refresh_virtual_board()

    def _refresh_virtual_board(self) -> None:
        if self._bgr_to_ppm is None:
            return
        display_board = chess.Board.empty() if self.empty_board_mode else self.board
        last_mv = None if self.empty_board_mode or not self.board.move_stack else self.board.peek()
        img = render_board_image(
            display_board,
            last_move=last_mv,
            flipped=False,
            size=VIRTUAL_BOARD_SIZE,
            piece_images=None,
        )
        if self.selected_square is not None and not self.empty_board_mode:
            cell = VIRTUAL_BOARD_SIZE // 8
            col = chess.square_file(self.selected_square)
            row = 7 - chess.square_rank(self.selected_square)
            cv2.rectangle(
                img,
                (col * cell + 2, row * cell + 2),
                ((col + 1) * cell - 2, (row + 1) * cell - 2),
                (0, 220, 255),
                3,
            )
        self._virt_photo = tk.PhotoImage(master=self.win, data=self._bgr_to_ppm(img))
        self.virt_label.configure(image=self._virt_photo)

    def _update_sample_counter(self) -> None:
        n = len(self.samples)
        self.info_var.set(f"Đã chụp: {n} mẫu ({n * 64} ô cờ) — Khuyến nghị: 8–20 mẫu đa dạng")

    def _capture_sample(self) -> None:
        if self._training:
            return
        warped, hand_detected = self._get_warped_frame()
        if warped is None:
            messagebox.showwarning(
                "Chưa có hình bàn cờ",
                "Chưa có khung hình đã hiệu chuẩn 4 góc. Hãy bấm 'Tự tìm 4 góc' trước.",
                parent=self.win,
            )
            return
        if hand_detected:
            self.status_var.set("Phát hiện tay đang che bàn cờ! Hãy rút tay ra rồi bấm chụp lại.")
            return
        fen_label = "empty" if self.empty_board_mode else self.board.fen()
        self.samples.append((warped.copy(), fen_label))
        self._update_sample_counter()
        self.status_var.set(f"Đã lưu mẫu #{len(self.samples)} thành công!")

    def _pop_sample(self) -> None:
        if self._training or not self.samples:
            return
        self.samples.pop()
        self._update_sample_counter()
        self.status_var.set(f"Đã xóa mẫu vừa chụp (còn {len(self.samples)} mẫu).")

    def _start_training(self) -> None:
        if self._training:
            return
        if len(self.samples) < 2:
            messagebox.showwarning(
                "Chưa đủ mẫu",
                "Hãy chụp ít nhất 2 mẫu thế cờ (khuyến nghị 8–20 mẫu) trước khi bấm Học.",
                parent=self.win,
            )
            return

        self._training = True
        self.progress_var.set(0.0)
        self.status_var.set("Đang huấn luyện tinh chỉnh bộ cờ mới ở luồng nền...")
        base_model = self._get_base_model()
        captured_copy = list(self.samples)

        def _on_progress(ep: int, total_ep: int, tr_acc: float, va_acc: float) -> None:
            pct = (ep / max(1, total_ep)) * 100.0
            self._ui_queue.put(
                lambda: (
                    self.progress_var.set(pct),
                    self.status_var.set(
                        f"Đang học Epoch {ep}/{total_ep} | train_acc={tr_acc * 100:.1f}% | val_acc={va_acc * 100:.1f}%"
                    ),
                )
            )

        def _worker() -> None:
            try:
                report = finetune_from_captured_boards(
                    base_model=base_model,
                    samples=captured_copy,
                    out_checkpoint=self._out_checkpoint,
                    epochs=10,
                    progress_cb=_on_progress,
                )
            except Exception as exc:
                err_msg = str(exc)
                self._ui_queue.put(lambda: self._on_train_failed(err_msg))
                return
            self._ui_queue.put(lambda: self._on_train_done(report))

        threading.Thread(target=_worker, daemon=True, name="cv-gui-finetune").start()

    def _on_train_failed(self, err_msg: str) -> None:
        self._training = False
        self.status_var.set(f"Lỗi khi học: {err_msg}")
        messagebox.showerror("Lỗi Fine-tune", err_msg, parent=self.win)

    def _on_train_done(self, report: dict[str, Any]) -> None:
        self._training = False
        self.progress_var.set(100.0)
        ckpt = Path(report["checkpoint"])
        acc_pct = float(report["val_accuracy"]) * 100.0
        try:
            self._on_model_updated(ckpt)
        except Exception as exc:
            self.status_var.set(f"Đã lưu {ckpt} nhưng lỗi nạp nóng: {exc}")
            messagebox.showerror("Lỗi nạp mô hình mới", str(exc), parent=self.win)
            return
        msg = (
            f"Hoàn tất học bộ cờ mới ({report['num_boards']} mẫu = {report['num_squares']} ô)!\n"
            f"Độ chính xác kiểm tra: {acc_pct:.1f}%\n"
            f"Đã lưu & tự động nạp ngay: {ckpt}"
        )
        self.status_var.set(f"Hoàn tất! Độ chính xác {acc_pct:.1f}% — đã áp dụng ngay vào ứng dụng.")
        messagebox.showinfo("Học bộ cờ thành công", msg, parent=self.win)

    def _schedule_tick(self) -> None:
        self._after_id = self.win.after(80, self._tick)

    def _tick(self) -> None:
        while True:
            try:
                cb = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            try:
                cb()
            except Exception:
                pass

        if self._bgr_to_ppm is not None:
            warped, _ = self._get_warped_frame()
            if warped is not None:
                vis = _draw_grid_overlay(warped, size=PREVIEW_WARP_SIZE)
            else:
                vis = np.full((PREVIEW_WARP_SIZE, PREVIEW_WARP_SIZE, 3), 35, dtype=np.uint8)
                cv2.putText(
                    vis,
                    "Chua co 4 goc",
                    (48, PREVIEW_WARP_SIZE // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (180, 180, 180),
                    1,
                    cv2.LINE_AA,
                )
            self._warp_photo = tk.PhotoImage(master=self.win, data=self._bgr_to_ppm(vis))
            self.warp_label.configure(image=self._warp_photo)

        self._schedule_tick()

    def close(self) -> None:
        if self._after_id is not None:
            try:
                self.win.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        self.win.destroy()
