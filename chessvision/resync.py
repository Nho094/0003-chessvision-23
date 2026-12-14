from __future__ import annotations

from dataclasses import dataclass

import chess
import numpy as np

from .decoder import board_to_states

_VALID_PROMOTIONS = (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
_SQUARES = np.arange(64)


@dataclass(frozen=True)
class ResyncResult:
    """Kết quả tìm kiếm đồng bộ lại thế cờ khi nhận diện bị lệch nhiều nước."""

    back_steps: int
    moves: tuple[chess.Move, ...]
    score: float
    margin: float
    gain: float
    final_fen: str


def _prepare_log_probs(probs: np.ndarray, eps: float) -> np.ndarray:
    """Kiểm tra ma trận xác suất (64, 3) và chuyển sang log-xác suất."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.shape != (64, 3):
        raise ValueError(f"probs must have shape (64, 3), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("probs must contain only finite values")
    return np.log(np.clip(arr, eps, 1.0))


def _beam_search(
    start_board: chess.Board,
    log_p: np.ndarray,
    max_plies: int,
    beam_width: int,
    default_promotion: int,
) -> tuple[float, float, tuple[chess.Move, ...], str]:
    """Tìm chuỗi 0..max_plies nước hợp lệ khớp nhất với log_p bằng Beam Search."""
    init_st = board_to_states(start_board)
    stay_sc = float(log_p[_SQUARES, init_st].sum())
    promo_rank = {
        default_promotion: 0,
        chess.QUEEN: 1,
        chess.KNIGHT: 2,
        chess.ROOK: 3,
        chess.BISHOP: 4,
    }

    # Gộp các chuỗi cho cùng trạng thái 3 lớp cuối để không triệt tiêu margin
    by_state: dict[bytes, tuple[float, tuple[int, ...], tuple[chess.Move, ...], str]] = {
        init_st.tobytes(): (stay_sc, (), (), start_board.fen())
    }
    beam: list[tuple[float, chess.Board, tuple[chess.Move, ...]]] = [
        (stay_sc, start_board.copy(stack=False), ())
    ]

    for depth in range(1, max_plies + 1):
        next_by_state: dict[str, tuple[float, chess.Board, tuple[chess.Move, ...]]] = {}
        for _, b, prefix in beam:
            for mv in b.legal_moves:
                if (
                    depth == max_plies
                    and mv.promotion is not None
                    and mv.promotion != default_promotion
                ):
                    continue
                b.push(mv)
                try:
                    st = board_to_states(b)
                    sc = float(log_p[_SQUARES, st].sum())
                    seq = (*prefix, mv)
                    prio = tuple(
                        promo_rank.get(m.promotion, 0) if m.promotion is not None else 0
                        for m in seq
                    )
                    key = st.tobytes()
                    prev = by_state.get(key)
                    if (
                        prev is None
                        or sc > prev[0] + 1e-9
                        or (abs(sc - prev[0]) <= 1e-9 and (len(seq), prio) < (len(prev[2]), prev[1]))
                    ):
                        by_state[key] = (sc, prio, seq, b.fen())
                    if depth < max_plies:
                        tie_bias = -1e-4 * sum(prio)
                        rank_sc = sc + tie_bias
                        next_key = b.board_fen()
                        prev_next = next_by_state.get(next_key)
                        if prev_next is None or rank_sc > prev_next[0]:
                            next_by_state[next_key] = (rank_sc, b.copy(stack=False), seq)
                finally:
                    b.pop()
        if not next_by_state:
            break
        next_beam = sorted(next_by_state.values(), key=lambda item: item[0], reverse=True)
        beam = next_beam[:beam_width]

    all_cands = [(sc, seq, fen) for sc, _, seq, fen in by_state.values()]
    all_cands.sort(key=lambda item: item[0], reverse=True)
    best_sc, best_seq, best_fen = all_cands[0]
    second_sc = all_cands[1][0] if len(all_cands) > 1 else float("-inf")
    return best_sc, best_sc - second_sc, best_seq, best_fen


def resync_search(
    board: chess.Board,
    probs: np.ndarray,
    *,
    max_back: int = 3,
    max_plies: int = 3,
    beam_width: int = 16,
    margin_threshold: float = 1.0,
    min_gain: float = 2.0,
    step_penalty: float = 0.15,
    default_promotion: int = chess.QUEEN,
    eps: float = 1e-9,
) -> ResyncResult | None:
    """Tìm phương án lùi tối đa max_back ply và tiến 0..max_plies ply khớp nhất với probs."""
    if max_back < 0:
        raise ValueError(f"max_back must be >= 0, got {max_back}")
    if max_plies < 0:
        raise ValueError(f"max_plies must be >= 0, got {max_plies}")
    if beam_width < 1:
        raise ValueError(f"beam_width must be >= 1, got {beam_width}")
    if margin_threshold < 0.0:
        raise ValueError(f"margin_threshold must be >= 0, got {margin_threshold}")
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps}")
    if default_promotion not in _VALID_PROMOTIONS:
        raise ValueError(f"invalid default_promotion: {default_promotion}")

    log_p = _prepare_log_probs(probs, eps=eps)
    cur_states = board_to_states(board)
    cur_score = float(log_p[_SQUARES, cur_states].sum())
    cur_stack = tuple(board.move_stack)
    effective_max_back = min(max_back, len(cur_stack))

    best_rank: float | None = None
    best_result: ResyncResult | None = None

    for back_steps in range(effective_max_back + 1):
        cand_base = board.copy()
        for _ in range(back_steps):
            cand_base.pop()

        score, margin, seq, final_fen = _beam_search(
            cand_base,
            log_p,
            max_plies=max_plies,
            beam_width=beam_width,
            default_promotion=default_promotion,
        )
        if back_steps == 0 and not seq:
            continue

        new_stack = (*cand_base.move_stack, *seq)
        if new_stack == cur_stack:
            continue

        gain = score - cur_score
        if margin < margin_threshold or gain < min_gain:
            continue

        rank = score - step_penalty * float(back_steps + len(seq))
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_result = ResyncResult(
                back_steps=back_steps,
                moves=seq,
                score=score,
                margin=margin,
                gain=gain,
                final_fen=final_fen,
            )

    return best_result
