from __future__ import annotations

import chess
import cv2
import numpy as np
import pytest
import torch

from chessvision.decoder import MoveDecoder, board_to_states
from chessvision.tracker import FrameTracker, estimate_noise, square_diffs


def _probs_from_board(board: chess.Board, conf: float = 0.96) -> np.ndarray:
    """Tạo ma trận xác suất (64, 3) sạch tương ứng với trạng thái bàn cờ."""
    states = board_to_states(board)
    other = (1.0 - conf) / 2.0
    probs = np.full((64, 3), other, dtype=np.float64)
    probs[np.arange(64), states] = conf
    return probs


def _probs_after_move(board: chess.Board, uci: str, conf: float = 0.96) -> np.ndarray:
    """Tạo xác suất cho thế cờ sau khi đi một nước UCI hợp lệ."""
    nxt = board.copy()
    nxt.push(chess.Move.from_uci(uci))
    return _probs_from_board(nxt, conf=conf)


def _render_board(board: chess.Board, size: int = 512) -> np.ndarray:
    """Vẽ ảnh bàn cờ tổng hợp 512x512 RGB bằng cv2 (trắng ở dưới)."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    cell = size // 8
    for sq in chess.SQUARES:
        file_idx = chess.square_file(sq)
        rank_idx = chess.square_rank(sq)
        x0 = file_idx * cell
        y0 = (7 - rank_idx) * cell
        bg = (150, 150, 150) if (file_idx + rank_idx) % 2 == 0 else (175, 175, 175)
        cv2.rectangle(img, (x0, y0), (x0 + cell - 1, y0 + cell - 1), bg, thickness=-1)

        piece = board.piece_at(sq)
        if piece is not None:
            center = (x0 + cell // 2, y0 + cell // 2)
            radius = int(cell * 0.36)
            color = (250, 250, 250) if piece.color == chess.WHITE else (15, 15, 15)
            cv2.circle(img, center, radius, color, thickness=-1)
    return img


def _synthetic_classifier(batch: torch.Tensor) -> np.ndarray:
    """Bộ phân loại giả dựa trên độ sáng tâm ô của ảnh tổng hợp."""
    arr = batch.detach().cpu().numpy()
    h, w = arr.shape[2], arr.shape[3]
    patch = arr[:, :, h // 2 - 4 : h // 2 + 4, w // 2 - 4 : w // 2 + 4]
    means = patch.mean(axis=(1, 2, 3))
    out = np.full((len(means), 3), 0.02, dtype=np.float32)
    for i, val in enumerate(means):
        if val > 0.85:
            out[i] = (0.02, 0.96, 0.02)
        elif val < 0.20:
            out[i] = (0.02, 0.02, 0.96)
        else:
            out[i] = (0.96, 0.02, 0.02)
    return out


# --- MoveDecoder tests ---


def test_decoder_normal_move() -> None:
    board = chess.Board()
    decoder = MoveDecoder(margin_threshold=1.0)
    res = decoder.decode(board, _probs_after_move(board, "e2e4"))
    assert res.status == "ok"
    assert res.move == chess.Move.from_uci("e2e4")
    assert res.margin >= 1.0


def test_decoder_capture() -> None:
    board = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    decoder = MoveDecoder(margin_threshold=1.0)
    res = decoder.decode(board, _probs_after_move(board, "e4d5"))
    assert res.status == "ok"
    assert res.move == chess.Move.from_uci("e4d5")


@pytest.mark.parametrize("uci", ["e1g1", "e1c1"])
def test_decoder_castling_both_sides(uci: str) -> None:
    board = chess.Board("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1")
    decoder = MoveDecoder(margin_threshold=1.0)
    res = decoder.decode(board, _probs_after_move(board, uci))
    assert res.status == "ok"
    assert res.move == chess.Move.from_uci(uci)


def test_decoder_en_passant() -> None:
    board = chess.Board("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3")
    decoder = MoveDecoder(margin_threshold=1.0)
    res = decoder.decode(board, _probs_after_move(board, "e5f6"))
    assert res.status == "ok"
    assert res.move == chess.Move.from_uci("e5f6")


def test_decoder_pawn_promotion_defaults_to_queen_and_allows_override() -> None:
    board = chess.Board("7k/P7/8/8/8/8/8/4K3 w - - 0 1")
    decoder = MoveDecoder(margin_threshold=1.0)
    probs = _probs_after_move(board, "a7a8q")

    res_default = decoder.decode(board, probs)
    assert res_default.status == "ok"
    assert res_default.move == chess.Move.from_uci("a7a8q")

    res_knight = decoder.decode(board, probs, promotion=chess.KNIGHT)
    assert res_knight.status == "ok"
    assert res_knight.move == chess.Move.from_uci("a7a8n")


def test_decoder_no_change() -> None:
    board = chess.Board()
    decoder = MoveDecoder(margin_threshold=1.0)
    res = decoder.decode(board, _probs_from_board(board))
    assert res.status == "no_change"
    assert res.move is None


def test_decoder_moderate_noise_still_decodes_move() -> None:
    rng = np.random.default_rng(42)
    board = chess.Board()
    probs = _probs_after_move(board, "g1f3", conf=0.80)
    noise = rng.uniform(0.0, 0.12, size=probs.shape)
    noisy = probs + noise
    noisy /= noisy.sum(axis=1, keepdims=True)

    decoder = MoveDecoder(margin_threshold=1.0)
    res = decoder.decode(board, noisy)
    assert res.status == "ok"
    assert res.move == chess.Move.from_uci("g1f3")


def test_decoder_heavy_noise_returns_uncertain() -> None:
    rng = np.random.default_rng(7)
    board = chess.Board()
    # Xác suất gần đều trên cả 3 lớp -> không phân biệt được nước đi
    noisy = np.full((64, 3), 1.0 / 3.0) + rng.uniform(-0.02, 0.02, size=(64, 3))
    noisy /= noisy.sum(axis=1, keepdims=True)

    decoder = MoveDecoder(margin_threshold=1.0)
    res = decoder.decode(board, noisy)
    assert res.status == "uncertain"
    assert res.move is None
    assert res.margin < decoder.margin_threshold


# --- FrameTracker tests ---


def test_tracker_unchanged_and_partial_reclassification() -> None:
    board = chess.Board()
    decoder = MoveDecoder(margin_threshold=1.0)
    tracker = FrameTracker(stable_frames=2, change_threshold=12.0, motion_threshold=4.0)

    call_sizes: list[int] = []

    def counting_classifier(batch: torch.Tensor) -> np.ndarray:
        call_sizes.append(int(batch.shape[0]))
        return _synthetic_classifier(batch)

    frame0 = _render_board(board)
    r1 = tracker.update(frame0, board=board, classify_fn=counting_classifier, decoder=decoder)
    assert r1.status == "unstable"
    assert call_sizes == []

    # Khung ổn định đầu tiên phân loại cả 64 ô
    r2 = tracker.update(frame0, board=board, classify_fn=counting_classifier, decoder=decoder)
    assert r2.stable is True
    assert r2.status == "no_change"
    assert call_sizes == [64]

    # Khung không đổi: bỏ qua phân loại
    r3 = tracker.update(frame0, board=board, classify_fn=counting_classifier, decoder=decoder)
    assert r3.status == "no_change"
    assert r3.changed_squares == ()
    assert call_sizes == [64]

    # Đi nước e2e4: chỉ 2 ô e2 và e4 thay đổi đáng kể và được phân loại lại
    board_after = board.copy()
    board_after.push(chess.Move.from_uci("e2e4"))
    frame1 = _render_board(board_after)

    res = tracker.update(frame1, board=board, classify_fn=counting_classifier, decoder=decoder)
    if res.status == "unstable":
        res = tracker.update(frame1, board=board, classify_fn=counting_classifier, decoder=decoder)
    if res.status == "unstable":
        res = tracker.update(frame1, board=board, classify_fn=counting_classifier, decoder=decoder)

    assert res.status == "ok"
    assert res.decode is not None
    assert res.decode.move == chess.Move.from_uci("e2e4")
    assert set(res.changed_squares) == {chess.E2, chess.E4}
    assert call_sizes == [64, 2]


def test_tracker_hand_occlusion_blocks_classification() -> None:
    board = chess.Board()
    decoder = MoveDecoder(margin_threshold=1.0)
    tracker = FrameTracker(stable_frames=1, hand_square_count=10, change_threshold=12.0)

    calls = 0

    def counting_classifier(batch: torch.Tensor) -> np.ndarray:
        nonlocal calls
        calls += 1
        return _synthetic_classifier(batch)

    base = _render_board(board)
    init_res = tracker.update(base, board=board, classify_fn=counting_classifier, decoder=decoder)
    assert init_res.stable is True
    assert calls == 1

    # Vẽ vùng tay che lớn (~20 ô) lên bàn cờ
    occluded = base.copy()
    cv2.rectangle(occluded, (64, 64), (448, 384), (30, 30, 30), thickness=-1)

    hand_res = tracker.update(occluded, board=board, classify_fn=counting_classifier, decoder=decoder)
    assert hand_res.status == "hand"
    assert hand_res.hand_detected is True
    assert calls == 1


def test_tracker_heavy_noise_rejected_as_noisy() -> None:
    rng = np.random.default_rng(123)
    board = chess.Board()
    tracker = FrameTracker(stable_frames=1, noise_threshold=15.0)

    clean = _render_board(board)
    assert estimate_noise(cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY).astype(np.float32)) < 5.0

    # Nhiễu muối tiêu / nhiễu mạnh trên toàn khung
    noisy = rng.integers(0, 256, size=clean.shape, dtype=np.uint8)
    res = tracker.update(noisy, board=board)
    assert res.status == "noisy"
    assert res.stable is False


def test_square_diffs_matches_chess_square_order() -> None:
    gray_a = np.zeros((512, 512), dtype=np.float32)
    gray_b = gray_a.copy()
    # Ô a1 nằm ở góc dưới-trái (hàng 7, cột 0); ô h8 ở góc trên-phải (hàng 0, cột 7)
    gray_b[448:512, 0:64] = 100.0
    gray_b[0:64, 448:512] = 50.0

    diffs = square_diffs(gray_a, gray_b)
    assert diffs[chess.A1] == pytest.approx(100.0)
    assert diffs[chess.H8] == pytest.approx(50.0)
    assert float(diffs.sum()) == pytest.approx(150.0)


def test_tracker_uses_public_orient_board() -> None:
    import chessvision.squares as squares_mod
    import chessvision.tracker as tracker_mod

    assert tracker_mod.orient_board is squares_mod.orient_board
    assert not hasattr(tracker_mod, "_orient_board")

    board = chess.Board()
    frame_top = cv2.rotate(_render_board(board), cv2.ROTATE_180)
    tracker = FrameTracker(stable_frames=1, white_side="top")
    res = tracker.update(frame_top, board=board, classify_fn=_synthetic_classifier, decoder=MoveDecoder())
    assert res.status == "no_change"
    assert res.stable is True


def test_tracker_float_normalization_matches_squares() -> None:
    from chessvision.squares import slice_squares
    from chessvision.tracker import _slice_selected_squares

    board = chess.Board()
    img_u8 = _render_board(board)
    img_f01 = img_u8.astype(np.float32) / 255.0
    img_f255 = img_u8.astype(np.float32)
    img_oob = np.full((64, 64, 3), -0.5, dtype=np.float32)
    img_oob[:32, :32] = 300.0

    selected = (chess.A1, chess.E2, chess.H8)
    expected_f01 = slice_squares(img_f01)[list(selected)]
    expected_f255 = slice_squares(img_f255)[list(selected)]
    actual_f01 = _slice_selected_squares(img_f01, selected)
    actual_f255 = _slice_selected_squares(img_f255, selected)

    assert torch.allclose(actual_f01, expected_f01, atol=1e-6)
    assert torch.allclose(actual_f255, expected_f255, atol=1e-6)
    assert torch.allclose(actual_f01, actual_f255, atol=1e-6)

    actual_oob = _slice_selected_squares(img_oob, (chess.A8, chess.H1))
    assert float(actual_oob.min()) >= 0.0
    assert float(actual_oob.max()) <= 1.0

    # FrameTracker xử lý nhất quán cả ảnh float [0, 1] và [0, 255]
    decoder = MoveDecoder(margin_threshold=1.0)
    for frame in (img_f01, img_f255):
        tracker = FrameTracker(stable_frames=1)
        res = tracker.update(frame, board=board, classify_fn=_synthetic_classifier, decoder=decoder)
        assert res.status == "no_change"
        assert res.stable is True
