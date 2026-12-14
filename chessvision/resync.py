from __future__ import annotations

from dataclasses import dataclass
import time

import chess
import numpy as np

_SQUARES = np.arange(64)
_STEP_PENALTY = 0.15
_EPS = 1e-9


@dataclass(frozen=True)
class ResyncResult:
    """Kết quả tìm kiếm đồng bộ lại thế cờ khi nhận diện bị lệch nhiều nước."""

    back_steps: int
    moves: tuple[chess.Move, ...]
    score: float
    margin: float


def _bitboards_to_states(white_bb: int, black_bb: int) -> np.ndarray:
    """Chuyển bitboard trắng/đen sang mảng 64 ô (0=trống, 1=trắng, 2=đen)."""
    w_bits = np.unpackbits(
        np.frombuffer(white_bb.to_bytes(8, "little"), dtype=np.uint8),
        bitorder="little",
    )
    b_bits = np.unpackbits(
        np.frombuffer(black_bb.to_bytes(8, "little"), dtype=np.uint8),
        bitorder="little",
    )
    return w_bits + (b_bits << 1)


def _board_bitboards(board: chess.Board) -> tuple[int, int]:
    """Trả về cặp bitboard (occupied_white, occupied_black)."""
    return int(board.occupied_co[chess.WHITE]), int(board.occupied_co[chess.BLACK])


def _full_position_key(
    board: chess.Board,
) -> tuple[int, int, int, int, int, int, int, int, bool, int, int | None]:
    """Khóa thế cờ đầy đủ: từng loại quân, màu, lượt đi, quyền nhập thành, ô en passant."""
    return (
        int(board.pawns),
        int(board.knights),
        int(board.bishops),
        int(board.rooks),
        int(board.queens),
        int(board.kings),
        int(board.occupied_co[chess.WHITE]),
        int(board.occupied_co[chess.BLACK]),
        board.turn,
        int(board.castling_rights),
        board.ep_square,
    )


def _states_to_bitboards(states: np.ndarray) -> tuple[int, int]:
    """Chuyển mảng 64 ô (0/1/2) sang cặp bitboard (white_bb, black_bb)."""
    w_bytes = np.packbits((states == 1).astype(np.uint8), bitorder="little").tobytes()
    b_bytes = np.packbits((states == 2).astype(np.uint8), bitorder="little").tobytes()
    return int.from_bytes(w_bytes, "little"), int.from_bytes(b_bytes, "little")


def _prepare_log_probs(probs: np.ndarray) -> np.ndarray:
    """Kiểm tra ma trận xác suất (64, 3) và chuyển sang log-xác suất."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.shape != (64, 3):
        raise ValueError(f"probs must have shape (64, 3), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("probs must contain only finite values")
    return np.log(np.clip(arr, _EPS, 1.0))


def resync_search(
    board: chess.Board,
    probs: np.ndarray,
    *,
    max_back: int = 2,
    max_forward: int = 2,
    beam_width: int = 24,
    margin_threshold: float = 2.0,
    min_gain: float = 6.0,
    time_budget_s: float = 0.15,
) -> ResyncResult | None:
    """Tìm phương án lùi tối đa max_back ply và tiến 0..max_forward ply khớp nhất với probs."""
    if max_back < 0:
        raise ValueError(f"max_back must be >= 0, got {max_back}")
    if max_forward < 0:
        raise ValueError(f"max_forward must be >= 0, got {max_forward}")
    if beam_width < 1:
        raise ValueError(f"beam_width must be >= 1, got {beam_width}")
    if margin_threshold < 0.0:
        raise ValueError(f"margin_threshold must be >= 0, got {margin_threshold}")
    if min_gain < 0.0:
        raise ValueError(f"min_gain must be >= 0, got {min_gain}")
    if time_budget_s <= 0.0:
        raise ValueError(f"time_budget_s must be > 0, got {time_budget_s}")

    log_p = _prepare_log_probs(probs)
    obs_states = np.asarray(probs, dtype=np.float64).argmax(axis=1)
    obs_w_bb, obs_b_bb = _states_to_bitboards(obs_states)

    score_cache: dict[tuple[int, int], float] = {}

    def _score_state(state_key: tuple[int, int]) -> float:
        cached = score_cache.get(state_key)
        if cached is not None:
            return cached
        st = _bitboards_to_states(state_key[0], state_key[1])
        sc = float(log_p[_SQUARES, st].sum())
        score_cache[state_key] = sc
        return sc

    cur_pos_key = _full_position_key(board)
    cur_score = _score_state(_board_bitboards(board))

    # Gộp ứng viên theo thế cờ đầy đủ: (raw_score, rank_score, back_steps, moves)
    by_pos: dict[
        tuple[int, int, int, int, int, int, int, int, bool, int, int | None],
        tuple[float, float, int, tuple[chess.Move, ...]],
    ] = {cur_pos_key: (cur_score, cur_score, 0, ())}

    def _record(
        pos_key: tuple[int, int, int, int, int, int, int, int, bool, int, int | None],
        raw_score: float,
        back_steps: int,
        moves: tuple[chess.Move, ...],
    ) -> None:
        rank_score = raw_score - _STEP_PENALTY * float(back_steps + len(moves))
        prev = by_pos.get(pos_key)
        if prev is None or rank_score > prev[1] + 1e-12 or (
            abs(rank_score - prev[1]) <= 1e-12 and back_steps < prev[2]
        ):
            by_pos[pos_key] = (raw_score, rank_score, back_steps, moves)

    effective_max_back = min(max_back, len(board.move_stack))
    deadline = time.perf_counter() + time_budget_s
    base_board = board.copy()

    for back_steps in range(effective_max_back + 1):
        if back_steps > 0:
            base_board.pop()
        if time.perf_counter() >= deadline:
            break

        base_bb = _board_bitboards(base_board)
        base_score = _score_state(base_bb)
        _record(_full_position_key(base_board), base_score, back_steps, ())

        if max_forward == 0:
            continue

        base_mismatch = ((base_bb[0] ^ obs_w_bb) | (base_bb[1] ^ obs_b_bb)).bit_count()
        if base_mismatch > 4 * max_forward:
            continue

        beam: list[tuple[float, chess.Board, tuple[chess.Move, ...]]] = [
            (base_score, base_board.copy(stack=False), ())
        ]

        for depth in range(1, max_forward + 1):
            if time.perf_counter() >= deadline:
                break
            remaining = max_forward - depth
            max_allowed_mismatch = 4 * remaining
            next_by_pos: dict[
                tuple[int, int, int, int, int, int, int, int, bool, int, int | None],
                tuple[float, chess.Board, tuple[chess.Move, ...]],
            ] = {}

            for _, b, prefix in beam:
                if time.perf_counter() >= deadline:
                    break
                for mv in b.legal_moves:
                    if mv.promotion is not None and mv.promotion != chess.QUEEN:
                        continue
                    b.push(mv)
                    try:
                        st_key = _board_bitboards(b)
                        mismatch = ((st_key[0] ^ obs_w_bb) | (st_key[1] ^ obs_b_bb)).bit_count()
                        sc = _score_state(st_key)
                        pos_key = _full_position_key(b)
                        seq = (*prefix, mv)
                        _record(pos_key, sc, back_steps, seq)
                        if remaining > 0 and mismatch <= max_allowed_mismatch:
                            prev_next = next_by_pos.get(pos_key)
                            if prev_next is None or sc > prev_next[0]:
                                next_by_pos[pos_key] = (sc, b.copy(stack=False), seq)
                    finally:
                        b.pop()

            if not next_by_pos:
                break
            next_beam = sorted(next_by_pos.values(), key=lambda item: item[0], reverse=True)
            beam = next_beam[:beam_width]

    # Xếp hạng theo điểm có phạt bước để phá hòa; margin tính bằng điểm thô
    ranked = sorted(by_pos.items(), key=lambda item: item[1][1], reverse=True)
    best_pos_key, (best_score, _, best_back, best_moves) = ranked[0]

    if best_pos_key == cur_pos_key:
        return None
    if best_back == 0 and not best_moves:
        return None

    second_score = (
        max(val[0] for key, val in by_pos.items() if key != best_pos_key)
        if len(by_pos) > 1
        else float("-inf")
    )
    margin = best_score - second_score
    if (best_score - cur_score) < min_gain or margin < margin_threshold:
        return None

    return ResyncResult(
        back_steps=best_back,
        moves=best_moves,
        score=best_score,
        margin=margin,
    )
