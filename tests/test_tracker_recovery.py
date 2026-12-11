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
