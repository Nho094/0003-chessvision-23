from __future__ import annotations

import chess
import cv2
import numpy as np
import torch

from chessvision.decoder import MoveDecoder
from chessvision.tracker import FrameTracker


def _render_board(board: chess.Board, size: int = 256, brightness_delta: int = 0) -> np.ndarray:
    """Vẽ ảnh bàn cờ tổng hợp RGB bằng cv2 (trắng ở dưới)."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    cell = size // 8
    for sq in chess.SQUARES:
        file_idx = chess.square_file(sq)
        rank_idx = chess.square_rank(sq)
        x0 = file_idx * cell
        y0 = (7 - rank_idx) * cell
        base_bg = 150 if (file_idx + rank_idx) % 2 == 0 else 175
        bg = int(np.clip(base_bg + brightness_delta, 0, 255))
        cv2.rectangle(img, (x0, y0), (x0 + cell - 1, y0 + cell - 1), (bg, bg, bg), thickness=-1)

        piece = board.piece_at(sq)
        if piece is not None:
            center = (x0 + cell // 2, y0 + cell // 2)
            radius = int(cell * 0.36)
            base_c = 250 if piece.color == chess.WHITE else 15
            c = int(np.clip(base_c + brightness_delta, 0, 255))
            cv2.circle(img, center, radius, (c, c, c), thickness=-1)
    return img


def _synthetic_classifier(batch: torch.Tensor) -> np.ndarray:
    """Bộ phân loại giả dựa trên độ sáng tâm ô của ảnh tổng hợp."""
    arr = batch.detach().cpu().numpy()
    h, w = arr.shape[2], arr.shape[3]
    patch = arr[:, :, h // 2 - 4 : h // 2 + 4, w // 2 - 4 : w // 2 + 4]
    means = patch.mean(axis=(1, 2, 3))
    out = np.full((len(means), 3), 0.02, dtype=np.float32)
    for i, val in enumerate(means):
        if val > 0.80:
            out[i] = (0.02, 0.96, 0.02)
        elif val < 0.25:
            out[i] = (0.02, 0.02, 0.96)
        else:
            out[i] = (0.96, 0.02, 0.02)
    return out


def test_tracker_recovers_two_moves_after_hand_occlusion() -> None:
    board = chess.Board()
    decoder = MoveDecoder(margin_threshold=1.0)
    tracker = FrameTracker(
        stable_frames=1,
        settle_frames=3,
        hand_square_count=4,
        change_threshold=12.0,
        motion_threshold=4.0,
    )

    base = _render_board(board)
    init = tracker.update(base, board=board, classify_fn=_synthetic_classifier, decoder=decoder)
    assert init.status == "no_change"

    # Tay che bàn cờ
    occluded = base.copy()
    cv2.rectangle(occluded, (32, 32), (224, 224), (30, 30, 30), thickness=-1)
    hand = tracker.update(occluded, board=board, classify_fn=_synthetic_classifier, decoder=decoder)
    assert hand.status == "hand"
    assert hand.hand_detected is True

    # Sau khi tay rút ra, bàn cờ đã đi liền 2 nước: e2e4 và e7e5 (4 ô đổi)
    after_two = board.copy()
    after_two.push(chess.Move.from_uci("e2e4"))
    after_two.push(chess.Move.from_uci("e7e5"))
    frame_after = _render_board(after_two)

    # Khung đầu có chuyển động lớn (từ tay che sang bàn mới)
    r_motion = tracker.update(frame_after, board=board, classify_fn=_synthetic_classifier, decoder=decoder)
    assert r_motion.status in ("unstable", "hand")

    # 2 khung ổn định đầu vẫn bị coi là hand vì 4 ô đổi >= hand_square_count
    r1 = tracker.update(frame_after, board=board, classify_fn=_synthetic_classifier, decoder=decoder)
    r2 = tracker.update(frame_after, board=board, classify_fn=_synthetic_classifier, decoder=decoder)
    assert r1.status == "hand"
    assert r2.status == "hand"

    # Khung ổn định thứ settle_frames=3 kích hoạt phục hồi 64 ô + decode_sequence(max_plies=2)
    r3 = tracker.update(frame_after, board=board, classify_fn=_synthetic_classifier, decoder=decoder)
    assert r3.status == "ok"
    assert r3.hand_detected is False
    assert r3.changed_squares == tuple(range(64))
    assert r3.decode is not None
    assert r3.decode.moves == (chess.Move.from_uci("e2e4"), chess.Move.from_uci("e7e5"))


def test_tracker_global_lighting_change_recovers_as_no_change() -> None:
    board = chess.Board()
    decoder = MoveDecoder(margin_threshold=1.0)
    tracker = FrameTracker(stable_frames=1, settle_frames=3, change_threshold=12.0, motion_threshold=4.0)

    base = _render_board(board, brightness_delta=0)
    assert tracker.update(base, board=board, classify_fn=_synthetic_classifier, decoder=decoder).status == "no_change"

    # Thay đổi ánh sáng toàn cục (+25) làm cả 64 ô lệch >= change_threshold -> ban đầu bị coi là hand
    brighter = _render_board(board, brightness_delta=25)
    r_motion = tracker.update(brighter, board=board, classify_fn=_synthetic_classifier, decoder=decoder)
    assert r_motion.status == "hand"

    r1 = tracker.update(brighter, board=board, classify_fn=_synthetic_classifier, decoder=decoder)
    r2 = tracker.update(brighter, board=board, classify_fn=_synthetic_classifier, decoder=decoder)
    assert r1.status == "hand"
    assert r2.status == "hand"

    # Đủ settle_frames=3: phân loại lại 64 ô, nhận ra bàn cờ không đổi và cập nhật tham chiếu
    r3 = tracker.update(brighter, board=board, classify_fn=_synthetic_classifier, decoder=decoder)
    assert r3.status == "no_change"
    assert r3.hand_detected is False

    # Khung kế tiếp không còn bị kẹt ở hand
    r4 = tracker.update(brighter, board=board, classify_fn=_synthetic_classifier, decoder=decoder)
    assert r4.status == "no_change"
    assert r4.changed_squares == ()


def test_tracker_nonsense_image_recovers_as_lost_and_unsticks() -> None:
    board = chess.Board()
    decoder = MoveDecoder(margin_threshold=1.0)
    tracker = FrameTracker(stable_frames=1, settle_frames=3, change_threshold=12.0, motion_threshold=4.0)

    base = _render_board(board)
    assert tracker.update(base, board=board, classify_fn=_synthetic_classifier, decoder=decoder).status == "no_change"

    # Ảnh vô nghĩa (toàn màu tối đồng nhất -> mọi ô bị phân loại thành quân đen)
    nonsense = np.full_like(base, 20)
    r_motion = tracker.update(nonsense, board=board, classify_fn=_synthetic_classifier, decoder=decoder)
    assert r_motion.status == "hand"

    r1 = tracker.update(nonsense, board=board, classify_fn=_synthetic_classifier, decoder=decoder)
    r2 = tracker.update(nonsense, board=board, classify_fn=_synthetic_classifier, decoder=decoder)
    assert r1.status == "hand"
    assert r2.status == "hand"

    # Đủ settle_frames=3: decode_sequence trả uncertain -> tracker trả lost với hand_detected=False
    r3 = tracker.update(nonsense, board=board, classify_fn=_synthetic_classifier, decoder=decoder)
    assert r3.status == "lost"
    assert r3.hand_detected is False
    assert r3.decode is not None
    assert r3.decode.status == "uncertain"

    # Khung tiếp theo không còn trả hand nữa
    r4 = tracker.update(nonsense, board=board, classify_fn=_synthetic_classifier, decoder=decoder)
    assert r4.status != "hand"
    assert r4.hand_detected is False


def test_full_scan_on_activity_catches_low_contrast_black_move() -> None:
    """Chế độ full_scan_on_activity bắt dính nước đi quân Đen trên ô tối (sq_diff < change_threshold)."""
    board = chess.Board()
    board.push_uci("e2e4")  # Tới lượt Đen đi
    decoder = MoveDecoder(margin_threshold=1.0)
    tracker = FrameTracker(
        stable_frames=2,
        change_threshold=12.0,
        motion_threshold=4.0,
        full_scan_on_activity=True,
        activity_threshold=3.0,
    )

    def _low_light_dark_board(b: chess.Board) -> np.ndarray:
        """Bàn cờ ánh sáng yếu: ô tối có mức xám 32, quân Đen có mức xám 14 -> lệch trung bình ô chỉ ~6 (< 12)."""
        img = np.zeros((256, 256, 3), dtype=np.uint8)
        cell = 32
        for sq in chess.SQUARES:
            f_idx = chess.square_file(sq)
            r_idx = chess.square_rank(sq)
            x0, y0 = f_idx * cell, (7 - r_idx) * cell
            bg = 32 if (f_idx + r_idx) % 2 == 0 else 40
            cv2.rectangle(img, (x0, y0), (x0 + cell - 1, y0 + cell - 1), (bg, bg, bg), thickness=-1)
            piece = b.piece_at(sq)
            if piece is not None:
                c = 240 if piece.color == chess.WHITE else 14
                cv2.circle(img, (x0 + 16, y0 + 16), 11, (c, c, c), thickness=-1)
        return img

    def _dark_aware_classifier(batch: torch.Tensor) -> np.ndarray:
        arr = batch.detach().cpu().numpy()
        h, w = arr.shape[2], arr.shape[3]
        means = arr[:, :, h // 2 - 3 : h // 2 + 3, w // 2 - 3 : w // 2 + 3].mean(axis=(1, 2, 3))
        out = np.full((len(means), 3), 0.02, dtype=np.float32)
        for i, val in enumerate(means):
            if val > 0.70:
                out[i] = (0.02, 0.96, 0.02)
            elif val < 0.08:
                out[i] = (0.02, 0.02, 0.96)
            else:
                out[i] = (0.96, 0.02, 0.02)
        return out

    f0 = _low_light_dark_board(board)
    tracker.update(f0, board=board, classify_fn=_dark_aware_classifier, decoder=decoder)
    init = tracker.update(f0, board=board, classify_fn=_dark_aware_classifier, decoder=decoder)
    assert init.status == "no_change"

    # Tay đưa vào đi quân Đen g8f6 rồi rút ra ngay; trên ảnh tối độ lệch mức xám mỗi ô chỉ ~6 (< 12.0)
    hand_frame = f0.copy()
    cv2.rectangle(hand_frame, (40, 40), (200, 200), (140, 140, 140), thickness=-1)
    assert tracker.update(hand_frame, board=board, classify_fn=_dark_aware_classifier, decoder=decoder).status == "hand"

    after_black = board.copy()
    after_black.push_uci("g8f6")
    f1 = _low_light_dark_board(after_black)

    # Khung chuyển động khi tay vừa rút khỏi bàn -> khung ổn định thứ 1 -> khung ổn định thứ 2 chốt nước ngay!
    r_leave = tracker.update(f1, board=board, classify_fn=_dark_aware_classifier, decoder=decoder)
    assert r_leave.status in ("unstable", "hand")
    r_settle1 = tracker.update(f1, board=board, classify_fn=_dark_aware_classifier, decoder=decoder)
    assert r_settle1.status == "unstable"
    res = tracker.update(f1, board=board, classify_fn=_dark_aware_classifier, decoder=decoder)
    assert res.status == "ok"
    assert res.decode is not None
    assert res.decode.move == chess.Move.from_uci("g8f6")
