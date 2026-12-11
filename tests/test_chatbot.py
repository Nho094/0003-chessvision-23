"""Unit tests cho chessvision.chatbot (CPU-only, không gọi mạng hay dữ liệu ngoài)."""

from __future__ import annotations

import chess

from chessvision.chatbot import ChessCoach, validate_llm_answer


def _sample_report() -> list[dict]:
    """Tạo báo cáo phân tích mẫu với thế cờ thật để kiểm tra move_facts và các ý định."""
    board = chess.Board()
    fen1 = board.fen()
    board.push_san("e4")

    fen2 = board.fen()
    board.push_san("e5")

    fen3 = board.fen()
    board.push_san("Qh5")

    # Nước 2 Đen: g6 không ăn được gì, nhưng thử cho Đen đi Ke7 (blunder) hoặc Nf6 -> ví dụ g6
    # Dùng thế cờ có quân treo: sau 1.e4 e5 2.Nf3 Nc6 3.Bc4 Nd4 4.Nxe5 -> đơn giản hơn:
    # Sau 1.e4 e5 2.Qh5, nếu Đen đi g6? Trắng ăn Qxe5+. Thử đi Ke7 (blunder, mất 350 cp, nên đi Nc6).
    fen4 = board.fen()
    board.push_san("Ke7")

    return [
        {
            "ply": 1,
            "move_number": 1,
            "turn": "white",
            "fen_before": fen1,
            "move_uci": "e2e4",
            "move_san": "e4",
            "best_move": "e2e4",
            "best_move_san": "e4",
            "pv_san": ["e4", "e5"],
            "score_before": 20,
            "score_after": 20,
            "centipawn_loss": 0,
            "classification": "good",
        },
        {
            "ply": 2,
            "move_number": 1,
            "turn": "black",
            "fen_before": fen2,
            "move_uci": "e7e5",
            "move_san": "e5",
            "best_move": "e7e5",
            "best_move_san": "e5",
            "pv_san": ["e5", "Nf3"],
            "score_before": -20,
            "score_after": -20,
            "centipawn_loss": 0,
            "classification": "good",
        },
        {
            "ply": 3,
            "move_number": 2,
            "turn": "white",
            "fen_before": fen3,
            "move_uci": "d1h5",
            "move_san": "Qh5",
            "best_move": "g1f3",
            "best_move_san": "Nf3",
            "pv_san": ["Nf3", "Nc6", "Bb5"],
            "score_before": 25,
            "score_after": -45,
            "centipawn_loss": 70,
            "classification": "inaccuracy",
        },
        {
            "ply": 4,
            "move_number": 2,
            "turn": "black",
            "fen_before": fen4,
            "move_uci": "e8e7",
            "move_san": "Ke7",
            "best_move": "b8c6",
            "best_move_san": "Nc6",
            "pv_san": ["Nc6", "Bc4", "g6"],
            "score_before": 45,
            "score_after": -305,
            "centipawn_loss": 350,
            "classification": "blunder",
        },
    ]


def test_worst_move_accented_and_unaccented() -> None:
    coach = ChessCoach(_sample_report())
    ans1 = coach.ask("Nước tệ nhất là nước nào?")
    ans2 = coach.ask("nuoc te nhat la nuoc nao?")

    assert ans1 == ans2
    assert "Ke7" in ans1
    assert "350" in ans1
    assert "Nc6" in ans1


def test_why_move_wrong_includes_move_facts() -> None:
    coach = ChessCoach(_sample_report())
    ans = coach.ask("tai sao nuoc 2 den sai?")
    assert "Ke7" in ans
    assert "350" in ans
    assert "Nc6" in ans
    # Sau 1.e4 e5 2.Qh5 Ke7, tốt e5 bị hậu h5 tấn công và không có quân bảo vệ.
    assert "e5" in ans


def test_better_move_intent() -> None:
    coach = ChessCoach(_sample_report())
    ans = coach.ask("Nước 2 trắng nên đi gì tốt hơn?")
    assert "Qh5" in ans
    assert "Nf3" in ans
    assert "70" in ans
    assert "Nf3 Nc6 Bb5" in ans


def test_summary_and_accuracy_intents() -> None:
    coach = ChessCoach(_sample_report())
    summary = coach.ask("tom tat van co")
    assert "4 nước" in summary
    assert "2 nước tốt" in summary
    assert "1 không chính xác" in summary
    assert "1 sai lầm nặng" in summary
    assert "Ke7" in summary

    acc = coach.ask("Độ chính xác của hai bên")
    assert "Trắng" in acc
    assert "Đen" in acc
    assert "%" in acc


def test_blunders_and_weak_moves_intents() -> None:
    coach = ChessCoach(_sample_report())

    blunders = coach.ask("liệt kê các nước sai lầm nặng")
    assert "1 nước sai lầm nặng" in blunders
    assert "Ke7" in blunders
    assert "350" in blunders

    weak = coach.ask("nhung nuoc yeu can xem lai")
    assert "Ke7" in weak
    assert "350" in weak
    assert "Nc6" in weak
    assert "Nc6 Bc4 g6" in weak
    assert "Qh5" in weak
    assert "70" in weak
    assert "Nf3" in weak


def test_unrecognized_query_returns_sample_questions() -> None:
    coach = ChessCoach(_sample_report())
    ans = coach.ask("Hôm nay trời đẹp quá")
    assert "câu mẫu" in ans.lower()
    assert "Nước tệ nhất" in ans


def test_empty_report_handled_gracefully() -> None:
    coach = ChessCoach([])
    ans = coach.ask("Tóm tắt ván cờ")
    assert "Chưa có dữ liệu" in ans


def test_validate_llm_answer_rules() -> None:
    assert validate_llm_answer(
        "Nước Ke7 mất 350 cp, nên đi Nc6.",
        allowed_moves=["Ke7", "Nc6"],
        allowed_numbers=[350],
    )
    # Nước SAN bịa (Nf6 không nằm trong allowed_moves)
    assert not validate_llm_answer(
        "Nước Ke7 mất 350 cp, nên đi Nf6.",
        allowed_moves=["Ke7", "Nc6"],
        allowed_numbers=[350],
    )
    # Con số bịa (500 không nằm trong allowed_numbers)
    assert not validate_llm_answer(
        "Nước Ke7 mất 500 cp, nên đi Nc6.",
        allowed_moves=["Ke7", "Nc6"],
        allowed_numbers=[350],
    )
    # Chuỗi rỗng
    assert not validate_llm_answer("   ", allowed_moves=["Ke7"], allowed_numbers=[350])


def test_llm_fn_valid_and_fallbacks() -> None:
    report = _sample_report()
    template = ChessCoach(report).ask("Nước tệ nhất là gì?")

    captured_prompts: list[str] = []

    def good_llm(prompt: str) -> str:
        captured_prompts.append(prompt)
        return "Nước yếu nhất là Ke7 (mất 350 cp), bạn nên chọn Nc6."

    coach_ok = ChessCoach(report, llm_fn=good_llm)
    ans_ok = coach_ok.ask("Nước tệ nhất là gì?")
    assert ans_ok == "Nước yếu nhất là Ke7 (mất 350 cp), bạn nên chọn Nc6."
    assert len(captured_prompts) == 1
    assert "350" in captured_prompts[0] and "Ke7" in captured_prompts[0]

    # LLM bịa nước đi -> fallback về template
    coach_bad_move = ChessCoach(report, llm_fn=lambda _p: "Nên đi Bb5 thay vì Ke7 (mất 350 cp).")
    assert coach_bad_move.ask("Nước tệ nhất là gì?") == template

    # LLM bịa con số -> fallback về template
    coach_bad_num = ChessCoach(report, llm_fn=lambda _p: "Nước Ke7 mất 999 cp.")
    assert coach_bad_num.ask("Nước tệ nhất là gì?") == template

    # LLM trả về rỗng -> fallback về template
    coach_empty = ChessCoach(report, llm_fn=lambda _p: "   ")
    assert coach_empty.ask("Nước tệ nhất là gì?") == template

    # LLM ném ngoại lệ -> fallback về template
    def failing_llm(_p: str) -> str:
        raise RuntimeError("LLM offline")

    coach_err = ChessCoach(report, llm_fn=failing_llm)
    assert coach_err.ask("Nước tệ nhất là gì?") == template
