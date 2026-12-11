"""Kiểm thử win_percent, analyze_position (MultiPV) và summarize_weak_moves bằng mock engine."""

from __future__ import annotations

import math
from typing import Any

import chess
import chess.engine
import pytest

from chessvision.analysis import (
    MoveAnalysis,
    analyze_position,
    summarize_weak_moves,
    win_percent,
)


class FakeMultiPVEngine:
    """Engine giả lập hỗ trợ tham số multipv cho unit test."""

    def __init__(self, infos: list[dict[str, Any]]) -> None:
        self._infos = list(infos)
        self.calls: list[dict[str, Any]] = []

    def analyse(
        self,
        board: chess.Board,
        limit: chess.engine.Limit,
        *,
        multipv: int = 1,
    ) -> list[dict[str, Any]]:
        self.calls.append({"fen": board.fen(), "depth": limit.depth, "multipv": multipv})
        return self._infos[:multipv]


def _pv(ucis: list[str]) -> list[chess.Move]:
    return [chess.Move.from_uci(u) for u in ucis]


def test_win_percent_formula_and_clamping() -> None:
    """Kiểm tra công thức win_percent và kẹp biên [-1000, 1000]."""
    assert win_percent(0) == pytest.approx(50.0)
    expected_200 = 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * 200)) - 1.0)
    assert win_percent(200) == pytest.approx(expected_200)
    assert win_percent(-200) == pytest.approx(100.0 - expected_200)

    # Kẹp chặt ở [-1000, 1000]
    assert win_percent(1000) == pytest.approx(win_percent(5000))
    assert win_percent(-1000) == pytest.approx(win_percent(-9999))


def test_analyze_position_multipv_lines_and_pv_cap() -> None:
    """Kiểm tra MultiPV nhiều nhánh, góc nhìn Trắng, giới hạn 5 nước PV và điểm mate."""
    board = chess.Board()
    fen_before = board.fen()
    engine = FakeMultiPVEngine(
        [
            {
                "score": chess.engine.PovScore(chess.engine.Cp(35), chess.WHITE),
                "pv": _pv(["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]),
            },
            {
                "score": chess.engine.PovScore(chess.engine.Cp(25), chess.WHITE),
                "pv": _pv(["d2d4", "d7d5", "c2c4"]),
            },
            {
                "score": chess.engine.PovScore(chess.engine.Mate(3), chess.WHITE),
                "pv": _pv(["g1f3", "d7d5"]),
            },
        ]
    )

    res = analyze_position(engine, board, depth=12, multipv=3)
    assert board.fen() == fen_before
    assert engine.calls == [{"fen": fen_before, "depth": 12, "multipv": 3}]

    assert res["cp"] == 35
    assert res["mate"] is None
    assert res["win_pct"] == pytest.approx(win_percent(35))
    assert len(res["candidates"]) == 3

    c0, c1, c2 = res["candidates"]
    assert c0 == {
        "move_uci": "e2e4",
        "san": "e4",
        "cp": 35,
        "win_pct": pytest.approx(win_percent(35)),
        "pv_san": ["e4", "e5", "Nf3", "Nc6", "Bb5"],
    }
    assert c1["move_uci"] == "d2d4"
    assert c1["san"] == "d4"
    assert c1["cp"] == 25
    assert c1["pv_san"] == ["d4", "d5", "c4"]
    # Mate(3) theo góc nhìn Trắng với mate_score=1000 -> 997
    assert c2["move_uci"] == "g1f3"
    assert c2["cp"] == 997
    assert c2["win_pct"] == pytest.approx(win_percent(997))


def test_analyze_position_single_legal_move() -> None:
    """Thế cờ chỉ có 1 nước hợp lệ phải kẹp multipv=1 và trả đúng 1 ứng viên."""
    # Kh8 bị hậu g7 chiếu, chỉ có duy nhất nước hợp lệ Kxg7
    board = chess.Board("7k/6Q1/8/8/8/8/8/6K1 b - - 0 1")
    legal = list(board.legal_moves)
    assert len(legal) == 1
    only_move = legal[0]

    engine = FakeMultiPVEngine(
        [
            {
                "score": chess.engine.PovScore(chess.engine.Cp(450), chess.WHITE),
                "pv": [only_move],
            }
        ]
    )
    res = analyze_position(engine, board, depth=10, multipv=3)
    assert engine.calls == [{"fen": board.fen(), "depth": 10, "multipv": 1}]
    assert res["cp"] == 450
    assert res["mate"] is None
    assert len(res["candidates"]) == 1
    assert res["candidates"][0]["move_uci"] == only_move.uci()
    assert res["candidates"][0]["san"] == board.san(only_move)
    assert res["candidates"][0]["pv_san"] == [board.san(only_move)]


def test_analyze_position_checkmate() -> None:
    """Thế cờ chiếu hết không gọi engine, trả cp=±1000 theo góc nhìn Trắng, mate=0, candidates=[]."""
    # Fool's mate: Trắng bị chiếu hết
    white_mated = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert white_mated.is_checkmate()
    engine = FakeMultiPVEngine([])

    res_w = analyze_position(engine, white_mated, depth=10, multipv=3)
    assert engine.calls == []
    assert res_w == {
        "cp": -1000,
        "mate": 0,
        "win_pct": pytest.approx(win_percent(-1000)),
        "candidates": [],
    }

    # Đen bị chiếu hết
    black_mated = chess.Board("rnbqkbnr/ppppp2p/5p2/6pQ/4P3/8/PPPP1PPP/RNB1KBNR b KQkq - 1 3")
    assert black_mated.is_checkmate()
    res_b = analyze_position(engine, black_mated, depth=10, multipv=3)
    assert engine.calls == []
    assert res_b == {
        "cp": 1000,
        "mate": 0,
        "win_pct": pytest.approx(win_percent(1000)),
        "candidates": [],
    }


def test_summarize_weak_moves_filters_sorts_and_formats() -> None:
    """Lọc đúng inaccuracy/mistake/blunder, sắp giảm dần theo cp_loss, cắt top_n và tính win_pct."""
    report: list[dict[str, Any]] = [
        MoveAnalysis(
            ply=1,
            move_number=1,
            turn="white",
            fen_before=chess.STARTING_FEN,
            move_uci="e2e4",
            move_san="e4",
            best_move="e2e4",
            score_before=20,
            score_after=25,
            centipawn_loss=0,
            classification="good",
        ).to_dict(),
        MoveAnalysis(
            ply=2,
            move_number=1,
            turn="black",
            fen_before="rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            move_uci="a7a6",
            move_san="a6",
            best_move="e7e5",
            score_before=-25,
            score_after=-90,
            centipawn_loss=65,
            classification="inaccuracy",
        ).to_dict(),
        {
            "move_number": 2,
            "turn": "white",
            "san": "f3",
            "cp_loss": 240,
            "cp_before": 90,
            "cp_after": -150,
            "best_move_san": "d4",
            "pv_san": ["d4", "d5", "Nc3"],
            "classification": "blunder",
        },
        {
            "move_number": 2,
            "turn": "black",
            "move_san": "h6",
            "centipawn_loss": 130,
            "score_before": 150,
            "score_after": 20,
            "best_move_san": "Qh4+",
            "pv_san": ["Qh4+", "g3", "Qxe4+"],
            "classification": "mistake",
        },
    ]

    top2 = summarize_weak_moves(report, top_n=2)
    assert len(top2) == 2
    assert [m["cp_loss"] for m in top2] == [240, 130]

    assert top2[0] == {
        "move_number": 2,
        "turn": "white",
        "san": "f3",
        "cp_loss": 240,
        "classification": "blunder",
        "win_pct_before": pytest.approx(win_percent(90)),
        "win_pct_after": pytest.approx(win_percent(-150)),
        "best_move_san": "d4",
        "pv_san": ["d4", "d5", "Nc3"],
    }
    assert top2[1]["move_number"] == 2
    assert top2[1]["turn"] == "black"
    assert top2[1]["san"] == "h6"
    assert top2[1]["best_move_san"] == "Qh4+"
    assert top2[1]["pv_san"] == ["Qh4+", "g3", "Qxe4+"]

    # Kiểm tra quy đổi best_move UCI -> SAN từ fen_before khi lấy đủ 3 nước yếu
    all_weak = summarize_weak_moves(report, top_n=5)
    assert len(all_weak) == 3
    assert all_weak[2]["best_move_san"] == "e5"
    assert all_weak[2]["pv_san"] == ["e5"]
    assert summarize_weak_moves(report, top_n=0) == []
