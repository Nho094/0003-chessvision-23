"""Kiểm thử phân tích ván cờ PGN bằng mock Stockfish."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import chess
import chess.engine
import chess.pgn
import pytest

from chessvision.analysis import (
    AnalysisConfig,
    AnalysisThresholds,
    EngineConfig,
    EngineNotFoundError,
    analyze_game,
    analyze_move,
    analyze_pgn,
    classify_cpl,
    load_analysis_config,
    load_pgn_game,
    main,
    open_engine,
    resolve_stockfish_path,
    score_to_cp,
)


class FakeEngine:
    """Engine giả lập thay thế chess.engine.SimpleEngine cho unit test."""

    def __init__(
        self,
        infos: list[dict[str, Any]],
        fail_on_call: int | None = None,
    ) -> None:
        self._infos = list(infos)
        self._fail_on_call = fail_on_call
        self.calls = 0
        self.options: dict[str, Any] = {"Threads": 1, "Hash": 16}
        self.configured: dict[str, Any] = {}
        self.quit_called = False

    def configure(self, options: dict[str, Any]) -> None:
        self.configured.update(options)

    def analyse(
        self,
        board: chess.Board,
        limit: chess.engine.Limit,
    ) -> dict[str, Any]:
        self.calls += 1
        if self._fail_on_call is not None and self.calls == self._fail_on_call:
            raise chess.engine.EngineError("engine crashed")
        if not self._infos:
            raise AssertionError("FakeEngine không đủ dữ liệu trả về")
        return self._infos.pop(0)

    def quit(self) -> None:
        self.quit_called = True


def _cp_info(cp_white: int, best_uci: str | None = None) -> dict[str, Any]:
    """Tạo InfoDict với điểm centipawn theo góc nhìn Trắng."""
    info: dict[str, Any] = {
        "score": chess.engine.PovScore(chess.engine.Cp(cp_white), chess.WHITE),
    }
    if best_uci is not None:
        info["pv"] = [chess.Move.from_uci(best_uci)]
    return info


def _mate_info(mate_white: int, best_uci: str | None = None) -> dict[str, Any]:
    """Tạo InfoDict với điểm chiếu hết theo góc nhìn Trắng."""
    info: dict[str, Any] = {
        "score": chess.engine.PovScore(chess.engine.Mate(mate_white), chess.WHITE),
    }
    if best_uci is not None:
        info["pv"] = [chess.Move.from_uci(best_uci)]
    return info


def _parse_pgn(pgn_text: str) -> chess.pgn.Game:
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    assert game is not None
    return game


def test_load_yaml_thresholds_and_classification_boundaries(tmp_path: Path) -> None:
    """Đọc ngưỡng từ YAML và kiểm tra đúng các mốc biên phân loại."""
    cfg_file = tmp_path / "analysis.yaml"
    cfg_file.write_text(
        "engine:\n"
        "  depth: 10\n"
        "  threads: 2\n"
        "  hash_mb: 32\n"
        "  mate_score: 9000\n"
        "thresholds:\n"
        "  inaccuracy: 40\n"
        "  mistake: 90\n"
        "  blunder: 180\n",
        encoding="utf-8",
    )

    cfg = load_analysis_config(cfg_file)
    assert cfg.engine == EngineConfig(depth=10, time_limit=None, threads=2, hash_mb=32, mate_score=9000)
    assert cfg.thresholds == AnalysisThresholds(inaccuracy=40, mistake=90, blunder=180)

    assert classify_cpl(0, cfg.thresholds) == "good"
    assert classify_cpl(39, cfg.thresholds) == "good"
    assert classify_cpl(40, cfg.thresholds) == "inaccuracy"
    assert classify_cpl(89, cfg.thresholds) == "inaccuracy"
    assert classify_cpl(90, cfg.thresholds) == "mistake"
    assert classify_cpl(179, cfg.thresholds) == "mistake"
    assert classify_cpl(180, cfg.thresholds) == "blunder"
    assert classify_cpl(500, cfg.thresholds) == "blunder"


def test_load_default_config_and_invalid_thresholds(tmp_path: Path) -> None:
    """Kiểm tra đọc cấu hình mặc định và lỗi khi ngưỡng/YAML không hợp lệ."""
    default_cfg = load_analysis_config()
    assert default_cfg.thresholds == AnalysisThresholds(inaccuracy=50, mistake=100, blunder=200)

    with pytest.raises(ValueError):
        AnalysisThresholds(inaccuracy=120, mistake=100, blunder=200)

    with pytest.raises(FileNotFoundError):
        load_analysis_config(tmp_path / "missing.yaml")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_analysis_config(bad_yaml)


def test_analyze_game_cpl_and_classifications() -> None:
    """Tính CPL từng nước cho cả Trắng và Đen, gồm kẹp âm về 0 và đủ 4 nhãn."""
    game = _parse_pgn("1. e4 e5 2. Nf3 Nc6 3. Bb5 *")
    # Điểm theo góc nhìn Trắng sau mỗi trạng thái:
    # start: +20 -> 1.e4: +30 (Trắng lời 10 -> CPL=0, good)
    # -> 1...e5: +80 (Đen từ -30 xuống -80 -> CPL=50, inaccuracy)
    # -> 2.Nf3: -20 (Trắng từ +80 xuống -20 -> CPL=100, mistake)
    # -> 2...Nc6: +180 (Đen từ +20 xuống -180 -> CPL=200, blunder)
    # -> 3.Bb5: +175 (Trắng từ +180 xuống +175 -> CPL=5, good)
    engine = FakeEngine(
        [
            _cp_info(20, "e2e4"),
            _cp_info(30, "e7e5"),
            _cp_info(80, "g1f3"),
            _cp_info(-20, "b8c6"),
            _cp_info(180, "f1b5"),
            _cp_info(175, "a7a6"),
        ]
    )

    results = analyze_game(game, engine, AnalysisConfig())
    assert len(results) == 5

    expected = [
        (1, 1, "white", "e2e4", "e4", "e2e4", 20, 30, 0, "good"),
        (2, 1, "black", "e7e5", "e5", "e7e5", -30, -80, 50, "inaccuracy"),
        (3, 2, "white", "g1f3", "Nf3", "g1f3", 80, -20, 100, "mistake"),
        (4, 2, "black", "b8c6", "Nc6", "b8c6", 20, -180, 200, "blunder"),
        (5, 3, "white", "f1b5", "Bb5", "f1b5", 180, 175, 5, "good"),
    ]
    for item, exp in zip(results, expected):
        assert (
            item.ply,
            item.move_number,
            item.turn,
            item.move_uci,
            item.move_san,
            item.best_move,
            item.score_before,
            item.score_after,
            item.centipawn_loss,
            item.classification,
        ) == exp

    assert results[0].fen_before == chess.STARTING_FEN


def test_mate_score_handling_and_checkmate_terminal_position() -> None:
    """Xử lý điểm chiếu hết (Mate) và thế cờ chiếu hết ở nước cuối không gọi lại engine."""
    assert score_to_cp(chess.engine.PovScore(chess.engine.Mate(2), chess.WHITE), chess.WHITE, 10000) == 9998
    assert score_to_cp(chess.engine.PovScore(chess.engine.Mate(2), chess.WHITE), chess.BLACK, 10000) == -9998
    assert score_to_cp(chess.engine.PovScore(chess.engine.Mate(-1), chess.WHITE), chess.BLACK, 10000) == 9999

    # Fool's mate: 1. f3 e5 2. g4 Qh4#
    game = _parse_pgn("1. f3 e5 2. g4 Qh4# 0-1")
    engine = FakeEngine(
        [
            _cp_info(20, "e2e4"),
            _cp_info(-60, "e7e5"),
            _cp_info(-50, "d2d4"),
            _mate_info(-1, "d8h4"),
        ]
    )
    cfg = AnalysisConfig(engine=EngineConfig(mate_score=10000))
    results = analyze_game(game, engine, cfg)

    assert len(results) == 4
    # Nước cuối là chiếu hết nên không gọi analyse thêm lần thứ 5
    assert engine.calls == 4
    # 2. g4 tự đưa vào chiếu hết trong 1 nước -> blunder
    assert results[2].score_before == -50
    assert results[2].score_after == -9999
    assert results[2].classification == "blunder"
    # 2... Qh4# chiếu hết -> score_after = mate_score, CPL = 0
    assert results[3].score_before == 9999
    assert results[3].score_after == 10000
    assert results[3].centipawn_loss == 0
    assert results[3].classification == "good"


def test_analyze_pgn_json_schema_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Xuất JSON đúng schema khi chạy analyze_pgn và CLI với engine mock."""
    pgn_file = tmp_path / "sample.pgn"
    pgn_file.write_text('[Event "Test"]\n\n1. e4 e5 *\n', encoding="utf-8")

    fake_sf = tmp_path / "stockfish"
    fake_sf.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("STOCKFISH_PATH", str(fake_sf))

    fake_engine = FakeEngine(
        [
            _cp_info(15, "e2e4"),
            _cp_info(15, "e7e5"),
            _cp_info(135, "g1f3"),
        ]
    )
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda path: fake_engine)

    out_json = tmp_path / "out" / "analysis.json"
    exit_code = main(["--pgn", str(pgn_file), "--out", str(out_json)])
    assert exit_code == 0
    assert fake_engine.quit_called is True
    assert fake_engine.configured == {"Threads": 1, "Hash": 64}

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    assert len(data) == 2

    required_keys = {
        "ply",
        "move_number",
        "turn",
        "fen_before",
        "move_uci",
        "move_san",
        "best_move",
        "score_before",
        "score_after",
        "centipawn_loss",
        "classification",
    }
    for row in data:
        assert set(row.keys()) == required_keys
        assert isinstance(row["fen_before"], str)
        assert isinstance(row["move_uci"], str)
        assert isinstance(row["score_before"], int)
        assert isinstance(row["score_after"], int)
        assert isinstance(row["centipawn_loss"], int)
        assert row["classification"] in {"good", "inaccuracy", "mistake", "blunder"}

    assert data[1]["best_move"] == "e7e5"
    assert data[1]["centipawn_loss"] == 120
    assert data[1]["classification"] == "mistake"


def test_invalid_pgn_errors(tmp_path: Path) -> None:
    """Báo lỗi rõ ràng với PGN thiếu file, rỗng, không có nước đi hoặc nước sai luật."""
    with pytest.raises(FileNotFoundError):
        load_pgn_game(tmp_path / "missing.pgn")

    empty_pgn = tmp_path / "empty.pgn"
    empty_pgn.write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_pgn_game(empty_pgn)

    no_moves_pgn = tmp_path / "no_moves.pgn"
    no_moves_pgn.write_text('[Event "Empty"]\n\n*\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_pgn_game(no_moves_pgn)

    illegal_pgn = tmp_path / "illegal.pgn"
    illegal_pgn.write_text("1. e4 e5 2. Kxe8 *\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_pgn_game(illegal_pgn)


def test_stockfish_startup_and_runtime_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bắt lỗi khi thiếu STOCKFISH_PATH, không khởi chạy được hoặc lỗi lúc phân tích."""
    monkeypatch.delenv("STOCKFISH_PATH", raising=False)
    monkeypatch.setattr("chessvision.paths.get_app_root", lambda: tmp_path)
    monkeypatch.setattr("chessvision.paths.shutil.which", lambda _name: None)
    with pytest.raises(FileNotFoundError):
        resolve_stockfish_path()

    with pytest.raises(FileNotFoundError):
        resolve_stockfish_path(tmp_path / "nonexistent_stockfish")

    fake_sf = tmp_path / "stockfish"
    fake_sf.write_text("#!/bin/sh\n", encoding="utf-8")

    def _fail_popen(path: str) -> Any:
        raise OSError("permission denied")

    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", _fail_popen)
    with pytest.raises(RuntimeError, match="Không thể khởi chạy Stockfish"):
        with open_engine(stockfish_path=fake_sf):
            pass

    pgn_file = tmp_path / "game.pgn"
    pgn_file.write_text("1. e4 e5 *\n", encoding="utf-8")
    failing_engine = FakeEngine([_cp_info(10, "e2e4")], fail_on_call=2)
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda path: failing_engine)

    with pytest.raises(RuntimeError, match="Stockfish lỗi khi phân tích"):
        analyze_pgn(pgn_file, stockfish_path=fake_sf)
    assert failing_engine.quit_called is True


def test_engine_not_found_error_and_open_engine_always_closes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EngineNotFoundError khi thiếu/sai STOCKFISH_PATH và luôn đóng engine khi lỗi."""
    monkeypatch.delenv("STOCKFISH_PATH", raising=False)
    monkeypatch.setattr("chessvision.paths.get_app_root", lambda: tmp_path)
    monkeypatch.setattr("chessvision.paths.shutil.which", lambda _name: None)
    with pytest.raises(EngineNotFoundError, match="STOCKFISH_PATH"):
        resolve_stockfish_path()

    with pytest.raises(EngineNotFoundError, match="Không tìm thấy binary Stockfish"):
        with open_engine(stockfish_path=tmp_path / "missing_sf"):
            pass

    fake_sf = tmp_path / "stockfish"
    fake_sf.write_text("#!/bin/sh\n", encoding="utf-8")
    failing_engine = FakeEngine([_cp_info(10, "e2e4")], fail_on_call=2)
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda path: failing_engine)

    board = chess.Board()
    with pytest.raises(RuntimeError, match="Stockfish lỗi khi phân tích"):
        with open_engine(stockfish_path=fake_sf) as engine:
            analyze_move(engine, board, chess.Move.from_uci("e2e4"), depth=8)
    assert failing_engine.quit_called is True


def test_analyze_move_fields_pv_limit_and_mate_1000() -> None:
    """Kiểm tra analyze_move: đủ khóa, cắt pv_san tối đa 4 nước, không đổi board, mate=1000."""
    board = chess.Board()
    fen_orig = board.fen()
    pv_moves = [chess.Move.from_uci(u) for u in ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"]]
    engine = FakeEngine(
        [
            {"score": chess.engine.PovScore(chess.engine.Cp(25), chess.WHITE), "pv": pv_moves},
            {"score": chess.engine.PovScore(chess.engine.Cp(-195), chess.WHITE)},
        ]
    )

    res = analyze_move(engine, board, chess.Move.from_uci("f2f3"), depth=10)
    assert board.fen() == fen_orig
    assert res == {
        "san": "f3",
        "cp_before": 25,
        "cp_after": -195,
        "cp_loss": 220,
        "best_move_san": "e4",
        "pv_san": ["e4", "e5", "Nf3", "Nc6"],
        "classification": "blunder",
    }

    # Mate score quy đổi theo 1000 cp và nước chiếu hết không gọi lại engine
    mate_board = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2")
    mate_engine = FakeEngine([_mate_info(-1, "d8h4")])
    mate_res = analyze_move(mate_engine, mate_board, chess.Move.from_uci("d8h4"), depth=8)
    assert mate_engine.calls == 1
    assert mate_res["san"] == "Qh4#"
    assert mate_res["cp_before"] == 999
    assert mate_res["cp_after"] == 1000
    assert mate_res["cp_loss"] == 0
    assert mate_res["best_move_san"] == "Qh4#"
    assert mate_res["pv_san"] == ["Qh4#"]
    assert mate_res["classification"] == "good"
