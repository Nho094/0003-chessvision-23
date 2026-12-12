"""Chatbot huấn luyện viên cờ vua chỉ trả lời dựa trên số liệu engine và move_facts."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import json
import math
import re
from typing import Any
import unicodedata

import chess

from chessvision.analysis import MoveAnalysis, summarize_weak_moves, win_percent
from chessvision.move_facts import move_facts

PIECE_VI: dict[str, str] = {
    "pawn": "tốt",
    "knight": "mã",
    "bishop": "tượng",
    "rook": "xe",
    "queen": "hậu",
    "king": "vua",
}

CLASS_VI: dict[str, str] = {
    "good": "tốt",
    "inaccuracy": "không chính xác",
    "mistake": "sai lầm",
    "blunder": "sai lầm nặng",
}

TURN_VI: dict[str, str] = {
    "white": "Trắng",
    "black": "Đen",
}

SAMPLE_QUESTIONS: tuple[str, ...] = (
    "Nước tệ nhất là nước nào?",
    "Tại sao nước 5 sai?",
    "Nước 5 nên đi gì tốt hơn?",
    "Tóm tắt ván cờ này",
    "Độ chính xác của hai bên là bao nhiêu?",
    "Liệt kê các nước sai lầm nặng (blunder)",
    "Những nước yếu nào cần xem lại?",
)

# Nhận diện ký hiệu SAN (nhập thành, đi quân, ăn tốt, đi tốt, phong cấp, chiếu/chiếu hết).
_SAN_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?:O-O-O|O-O|0-0-0|0-0|"
    r"[KQRBN][a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|"
    r"[a-h]x[a-h][1-8](?:=[QRBN])?[+#]?|"
    r"[a-h][1-8](?:=[QRBN])?[+#]?)"
    r"(?![A-Za-z0-9_])"
)

_NUMBER_PATTERN = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_])")


def _normalize_vi(text: str) -> str:
    """Bỏ dấu tiếng Việt, chuyển chữ thường và gọn khoảng trắng để so khớp từ khóa."""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", replaced)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return " ".join(stripped.lower().split())


def _extract_san_moves(text: str) -> list[str]:
    """Trích xuất mọi ký hiệu nước đi SAN xuất hiện trong câu trả lời."""
    return _SAN_PATTERN.findall(text)


def _extract_numbers(text: str) -> list[str]:
    """Trích xuất mọi con số trong văn bản sau khi đã loại bỏ ký hiệu SAN."""
    masked = _SAN_PATTERN.sub(" ", text)
    return _NUMBER_PATTERN.findall(masked)


def validate_llm_answer(
    answer: str,
    allowed_moves: Iterable[str],
    allowed_numbers: Iterable[int | float | str],
) -> bool:
    """Kiểm tra câu trả lời LLM: mọi nước SAN và con số đều phải nằm trong dữ liệu cho phép."""
    if not isinstance(answer, str) or not answer.strip():
        return False

    allowed_exact: set[str] = set()
    allowed_base: set[str] = set()
    for mv in allowed_moves:
        if not mv:
            continue
        clean = str(mv).strip()
        allowed_exact.add(clean)
        allowed_base.add(clean.rstrip("+#"))

    for mv in _extract_san_moves(answer):
        if mv not in allowed_exact and mv.rstrip("+#") not in allowed_base:
            return False

    allowed_num_values: set[float] = set()
    for num in allowed_numbers:
        if num is None or isinstance(num, bool):
            continue
        try:
            allowed_num_values.add(round(float(num), 4))
        except (TypeError, ValueError):
            continue

    for raw_num in _extract_numbers(answer):
        try:
            val = round(float(raw_num), 4)
        except ValueError:
            return False
        if val not in allowed_num_values:
            return False

    return True


def _move_accuracy(cp_before: int, cp_after: int) -> float:
    """Tính độ chính xác 0-100 của một nước đi từ thay đổi xác suất thắng."""
    win_before = win_percent(cp_before)
    win_after = win_percent(cp_after)
    delta = max(0.0, win_before - win_after)
    acc = 103.1668 * math.exp(-0.04354 * delta) - 3.1669
    return max(0.0, min(100.0, acc))


def _normalize_row(entry: dict[str, Any] | MoveAnalysis) -> dict[str, Any]:
    """Chuẩn hóa một dòng báo cáo phân tích về cùng tập khóa."""
    row = entry.to_dict() if isinstance(entry, MoveAnalysis) else dict(entry)
    cp_loss = int(row["centipawn_loss"] if "centipawn_loss" in row else row.get("cp_loss", 0))
    score_before = int(row["score_before"] if "score_before" in row else row.get("cp_before", 0))
    score_after = int(row["score_after"] if "score_after" in row else row.get("cp_after", 0))
    move_san = row.get("move_san") if "move_san" in row else row.get("san")
    fen_before = row.get("fen_before")

    best_move_san = row.get("best_move_san")
    if best_move_san is None and row.get("best_move") and fen_before:
        try:
            tmp_board = chess.Board(fen_before)
            best_mv = chess.Move.from_uci(str(row["best_move"]))
            if best_mv in tmp_board.legal_moves:
                best_move_san = tmp_board.san(best_mv)
        except ValueError:
            best_move_san = None

    raw_pv = row.get("pv_san")
    if raw_pv is not None:
        pv_san = [str(m) for m in raw_pv if m]
    elif best_move_san:
        pv_san = [str(best_move_san)]
    else:
        pv_san = []

    return {
        "ply": row.get("ply"),
        "move_number": row.get("move_number"),
        "turn": row.get("turn"),
        "fen_before": fen_before,
        "move_uci": row.get("move_uci"),
        "move_san": move_san,
        "best_move": row.get("best_move"),
        "best_move_san": best_move_san,
        "pv_san": pv_san,
        "score_before": score_before,
        "score_after": score_after,
        "centipawn_loss": cp_loss,
        "classification": row.get("classification", "good"),
    }


def _compute_facts(row: dict[str, Any]) -> dict[str, Any] | None:
    """Tính move_facts từ fen_before và nước đi nếu có đủ dữ liệu hợp lệ."""
    fen = row.get("fen_before")
    played = row.get("move_uci") or row.get("move_san")
    if not fen or not played:
        return None
    try:
        board = chess.Board(fen)
        best = row.get("best_move") or row.get("best_move_san")
        pv = row.get("pv_san") or None
        return move_facts(board, played, best=best, pv=pv)
    except ValueError:
        return None


def _describe_facts_vi(facts: dict[str, Any] | None) -> tuple[list[str], set[str], set[float]]:
    """Chuyển move_facts thành các câu mô tả tiếng Việt ngắn gọn, kiểm chứng được."""
    if not facts:
        return [], set(), set()

    notes: list[str] = []
    moves: set[str] = set()
    numbers: set[float] = set()

    if facts.get("played_san"):
        moves.add(str(facts["played_san"]))
    if facts.get("best_san"):
        moves.add(str(facts["best_san"]))

    hanging = facts.get("hanging_pieces") or []
    if hanging:
        parts = []
        for item in hanging:
            piece_vi = PIECE_VI.get(item["piece"], item["piece"])
            sq = item["square"]
            moves.add(sq)
            parts.append(f"{piece_vi} ở {sq}")
        notes.append("Sau nước này, quân bị treo không có bảo vệ: " + ", ".join(parts) + ".")

    if facts.get("best_gives_checkmate") and not facts.get("played_gives_checkmate"):
        notes.append("Nước tốt nhất dẫn tới chiếu hết.")

    mat_diff = facts.get("material_diff_vs_best")
    if isinstance(mat_diff, int) and mat_diff < 0:
        loss_pts = abs(mat_diff)
        numbers.add(float(loss_pts))
        notes.append(f"Chênh lệch chất kém hơn {loss_pts} điểm so với nhánh tốt nhất.")

    return notes, moves, numbers


class ChessCoach:
    """Trợ lý phân tích ván cờ bằng tiếng Việt dựa trên báo cáo Stockfish."""

    def __init__(
        self,
        report: list[dict[str, Any]] | list[MoveAnalysis],
        llm_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.rows: list[dict[str, Any]] = [_normalize_row(item) for item in report]
        self.llm_fn = llm_fn

    def ask(self, text: str) -> str:
        """Trả lời câu hỏi tiếng Việt về ván cờ, ưu tiên template hoặc LLM có kiểm định."""
        if not self.rows:
            return "Chưa có dữ liệu phân tích ván cờ để trả lời."

        norm = _normalize_vi(text)
        template, allowed_moves, allowed_numbers, payload = self._dispatch(norm)

        if self.llm_fn is None:
            return template

        prompt = (
            "Bạn là trợ lý phân tích cờ vua. Chỉ diễn đạt lại câu trả lời sau bằng tiếng Việt "
            "tự nhiên, ngắn gọn, CHỈ dùng đúng các nước đi và con số có trong dữ liệu engine. "
            "Không thêm nước đi hay con số mới.\n"
            f"Dữ liệu: {json.dumps(payload, ensure_ascii=False)}\n"
            f"Bản nháp: {template}"
        )
        try:
            llm_answer = self.llm_fn(prompt)
        except Exception:
            return template

        if isinstance(llm_answer, str):
            llm_answer = re.sub(r"<think>.*?</think>", "", llm_answer, flags=re.DOTALL).strip()

        if validate_llm_answer(llm_answer, allowed_moves, allowed_numbers):
            return llm_answer.strip()
        return template

    def _dispatch(self, norm: str) -> tuple[str, set[str], set[float], dict[str, Any]]:
        """Phân loại ý định từ câu hỏi đã chuẩn hóa và tạo câu trả lời mẫu."""
        move_num = self._extract_requested_move_number(norm)

        if any(k in norm for k in ("te nhat", "sai nhat", "loi nhat", "xau nhat")):
            return self._answer_worst_move()

        if any(k in norm for k in ("tot hon", "nen di gi", "nen di", "nuoc tot", "thay the")):
            return self._answer_better_move(norm, move_num)

        if any(k in norm for k in ("tai sao", "vi sao", "ly do", "phan tich", "giai thich")) and (
            move_num is not None or "nuoc" in norm
        ):
            return self._answer_why_wrong(norm, move_num)

        if any(k in norm for k in ("do chinh xac", "chinh xac", "accuracy")):
            return self._answer_accuracy()

        if any(k in norm for k in ("sai lam nang", "blunder", "loi nang")):
            return self._answer_blunders()

        if any(k in norm for k in ("nuoc yeu", "xem lai", "on lai", "can sua")):
            return self._answer_weak_moves()

        if any(k in norm for k in ("tom tat", "tong quan", "nhan xet", "ket qua", "bao cao", "phan tich", "danh gia")):
            return self._answer_summary()

        return self._answer_fallback()

    def _extract_requested_move_number(self, norm: str) -> int | None:
        match = re.search(r"\b(?:nuoc|ply)\s*(\d+)\b", norm)
        if match:
            return int(match.group(1))
        match_any = re.search(r"\b(\d+)\b", norm)
        return int(match_any.group(1)) if match_any else None

    def _find_move_row(self, norm: str, move_num: int | None) -> dict[str, Any] | None:
        if move_num is None:
            return max(self.rows, key=lambda r: r["centipawn_loss"])

        if "ply" in norm:
            for row in self.rows:
                if row.get("ply") == move_num:
                    return row

        candidates = [r for r in self.rows if r.get("move_number") == move_num]
        if not candidates:
            return None

        if "trang" in norm:
            white_cands = [r for r in candidates if r.get("turn") == "white"]
            if white_cands:
                return white_cands[0]
        if "den" in norm:
            black_cands = [r for r in candidates if r.get("turn") == "black"]
            if black_cands:
                return black_cands[0]

        return max(candidates, key=lambda r: r["centipawn_loss"])

    def _answer_worst_move(self) -> tuple[str, set[str], set[float], dict[str, Any]]:
        row = max(self.rows, key=lambda r: r["centipawn_loss"])
        return self._format_move_explanation(row, prefix="Nước tệ nhất là")

    def _answer_why_wrong(
        self, norm: str, move_num: int | None
    ) -> tuple[str, set[str], set[float], dict[str, Any]]:
        row = self._find_move_row(norm, move_num)
        if row is None:
            nums = {float(move_num)} if move_num is not None else set()
            msg = f"Không tìm thấy nước {move_num} trong báo cáo ván cờ."
            return msg, set(), nums, {"error": msg}
        return self._format_move_explanation(row, prefix="Phân tích")

    def _answer_better_move(
        self, norm: str, move_num: int | None
    ) -> tuple[str, set[str], set[float], dict[str, Any]]:
        row = self._find_move_row(norm, move_num)
        if row is None:
            nums = {float(move_num)} if move_num is not None else set()
            msg = f"Không tìm thấy nước {move_num} trong báo cáo ván cờ."
            return msg, set(), nums, {"error": msg}

        turn_vi = TURN_VI.get(str(row.get("turn")), "")
        move_no = row.get("move_number")
        played = row.get("move_san") or ""
        best = row.get("best_move_san")
        cp_loss = row["centipawn_loss"]
        pv = row.get("pv_san") or []

        moves: set[str] = {m for m in [played, best, *pv] if m}
        numbers: set[float] = {float(cp_loss)}
        if move_no is not None:
            numbers.add(float(move_no))

        if not best or best == played:
            msg = f"Ở nước {move_no} ({turn_vi}), {played} đã là nước tốt nhất (mất {cp_loss} cp)."
        else:
            pv_text = f" Biến gợi ý: {' '.join(pv)}." if pv else ""
            msg = (
                f"Ở nước {move_no} ({turn_vi}), thay vì {played} (mất {cp_loss} cp), "
                f"nước tốt hơn là {best}.{pv_text}"
            )

        payload = {
            "move_number": move_no,
            "turn": row.get("turn"),
            "played": played,
            "best": best,
            "cp_loss": cp_loss,
            "pv_san": pv,
        }
        return msg, moves, numbers, payload

    def _format_move_explanation(
        self, row: dict[str, Any], prefix: str
    ) -> tuple[str, set[str], set[float], dict[str, Any]]:
        turn_vi = TURN_VI.get(str(row.get("turn")), "")
        move_no = row.get("move_number")
        played = row.get("move_san") or ""
        best = row.get("best_move_san")
        cp_loss = row["centipawn_loss"]
        score_before = row["score_before"]
        score_after = row["score_after"]
        cls_vi = CLASS_VI.get(str(row.get("classification")), str(row.get("classification")))

        facts = _compute_facts(row)
        fact_notes, fact_moves, fact_nums = _describe_facts_vi(facts)

        moves: set[str] = set(fact_moves)
        if played:
            moves.add(str(played))
        if best:
            moves.add(str(best))
        for m in row.get("pv_san") or []:
            moves.add(str(m))

        numbers: set[float] = set(fact_nums) | {
            float(cp_loss),
            float(score_before),
            float(score_after),
        }
        if move_no is not None:
            numbers.add(float(move_no))

        parts = [
            f"{prefix} nước {move_no} ({turn_vi}): {played} ({cls_vi}), "
            f"mất {cp_loss} cp (điểm từ {score_before} xuống {score_after})."
        ]
        if best and best != played:
            parts.append(f"Nước tốt hơn là {best}.")
        parts.extend(fact_notes)

        payload = {
            "move_number": move_no,
            "turn": row.get("turn"),
            "played": played,
            "best": best,
            "cp_loss": cp_loss,
            "score_before": score_before,
            "score_after": score_after,
            "classification": row.get("classification"),
            "facts": facts,
        }
        return " ".join(parts), moves, numbers, payload

    def _answer_summary(self) -> tuple[str, set[str], set[float], dict[str, Any]]:
        total = len(self.rows)
        counts = {"good": 0, "inaccuracy": 0, "mistake": 0, "blunder": 0}
        for row in self.rows:
            label = str(row.get("classification", "good"))
            if label in counts:
                counts[label] += 1

        worst = max(self.rows, key=lambda r: r["centipawn_loss"])
        worst_san = worst.get("move_san") or ""
        worst_no = worst.get("move_number")
        worst_cpl = worst["centipawn_loss"]

        moves: set[str] = {str(worst_san)} if worst_san else set()
        numbers: set[float] = {
            float(total),
            float(counts["good"]),
            float(counts["inaccuracy"]),
            float(counts["mistake"]),
            float(counts["blunder"]),
            float(worst_cpl),
        }
        if worst_no is not None:
            numbers.add(float(worst_no))

        msg = (
            f"Tóm tắt ván cờ ({total} nước): {counts['good']} nước tốt, "
            f"{counts['inaccuracy']} không chính xác, {counts['mistake']} sai lầm, "
            f"{counts['blunder']} sai lầm nặng. "
            f"Nước mất điểm nhiều nhất là nước {worst_no} ({worst_san}, mất {worst_cpl} cp)."
        )
        payload = {
            "total_moves": total,
            "counts": counts,
            "worst_move": {
                "move_number": worst_no,
                "san": worst_san,
                "cp_loss": worst_cpl,
            },
        }
        return msg, moves, numbers, payload

    def _answer_accuracy(self) -> tuple[str, set[str], set[float], dict[str, Any]]:
        sides: dict[str, list[dict[str, Any]]] = {"white": [], "black": []}
        for row in self.rows:
            turn = row.get("turn")
            if turn in sides:
                sides[turn].append(row)

        parts: list[str] = ["Độ chính xác theo từng bên:"]
        numbers: set[float] = set()
        payload: dict[str, Any] = {}

        for side in ("white", "black"):
            side_rows = sides[side]
            if not side_rows:
                continue
            avg_acc = round(
                sum(_move_accuracy(r["score_before"], r["score_after"]) for r in side_rows)
                / len(side_rows),
                1,
            )
            avg_cpl = round(
                sum(r["centipawn_loss"] for r in side_rows) / len(side_rows),
                1,
            )
            numbers.add(avg_acc)
            numbers.add(avg_cpl)
            numbers.add(float(len(side_rows)))
            parts.append(
                f"{TURN_VI[side]}: {avg_acc}% (trung bình mất {avg_cpl} cp trên {len(side_rows)} nước)."
            )
            payload[side] = {
                "accuracy": avg_acc,
                "avg_cp_loss": avg_cpl,
                "moves": len(side_rows),
            }

        return " ".join(parts), set(), numbers, payload

    def _answer_blunders(self) -> tuple[str, set[str], set[float], dict[str, Any]]:
        blunders = [r for r in self.rows if r.get("classification") == "blunder"]
        if not blunders:
            return "Không có nước sai lầm nặng (blunder) nào trong ván cờ.", set(), {0.0}, {"blunders": []}

        moves: set[str] = set()
        numbers: set[float] = {float(len(blunders))}
        lines: list[str] = [f"Có {len(blunders)} nước sai lầm nặng:"]
        payload_items: list[dict[str, Any]] = []

        for row in blunders:
            move_no = row.get("move_number")
            turn_vi = TURN_VI.get(str(row.get("turn")), "")
            played = row.get("move_san") or ""
            best = row.get("best_move_san")
            cp_loss = row["centipawn_loss"]
            if played:
                moves.add(str(played))
            if best:
                moves.add(str(best))
            if move_no is not None:
                numbers.add(float(move_no))
            numbers.add(float(cp_loss))

            best_part = f", nên đi {best}" if best else ""
            lines.append(f"- Nước {move_no} ({turn_vi}): {played} (mất {cp_loss} cp{best_part}).")
            payload_items.append(
                {
                    "move_number": move_no,
                    "turn": row.get("turn"),
                    "played": played,
                    "best": best,
                    "cp_loss": cp_loss,
                }
            )

        return "\n".join(lines), moves, numbers, {"blunders": payload_items}

    def _answer_weak_moves(self) -> tuple[str, set[str], set[float], dict[str, Any]]:
        weak = summarize_weak_moves(self.rows, top_n=5)
        if not weak:
            return "Không có nước yếu nào cần xem lại trong ván cờ.", set(), {0.0}, {"weak_moves": []}

        moves: set[str] = set()
        numbers: set[float] = {float(len(weak))}
        lines: list[str] = [f"Các nước yếu cần xem lại ({len(weak)} nước):"]

        for item in weak:
            move_no = item.get("move_number")
            turn_vi = TURN_VI.get(str(item.get("turn")), "")
            played = item.get("san") or ""
            cp_loss = item["cp_loss"]
            best = item.get("best_move_san")
            pv = item.get("pv_san") or []

            if played:
                moves.add(str(played))
            if best:
                moves.add(str(best))
            for m in pv:
                moves.add(str(m))
            if move_no is not None:
                numbers.add(float(move_no))
            numbers.add(float(cp_loss))

            best_part = f", thay bằng {best}" if best else ""
            pv_part = f", biến gợi ý: {' '.join(pv)}" if pv else ""
            lines.append(
                f"- Nước {move_no} ({turn_vi}): {played} (mất {cp_loss} cp{best_part}{pv_part})."
            )

        return "\n".join(lines), moves, numbers, {"weak_moves": weak}

    def _answer_fallback(self) -> tuple[str, set[str], set[float], dict[str, Any]]:
        suggestions = "\n".join(f"- {q}" for q in SAMPLE_QUESTIONS)
        msg = (
            "Tôi chưa rõ câu hỏi. Bạn có thể hỏi một số câu mẫu sau:\n"
            f"{suggestions}"
        )
        numbers = {5.0}
        return msg, set(), numbers, {"suggestions": list(SAMPLE_QUESTIONS)}
