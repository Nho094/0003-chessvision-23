"""Phân tích ván cờ PGN bằng Stockfish và xuất kết quả JSON theo từng nước."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import io
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any, Iterator

import chess
import chess.engine
import chess.pgn
import yaml

from .paths import analysis_config_path, find_stockfish

DEFAULT_CONFIG_PATH = analysis_config_path()


class EngineNotFoundError(FileNotFoundError):
    """Lỗi khi biến STOCKFISH_PATH bị thiếu hoặc trỏ tới đường dẫn không hợp lệ."""


@dataclass(frozen=True)
class AnalysisThresholds:
    """Ngưỡng centipawn loss để phân loại chất lượng nước đi."""

    inaccuracy: int = 50
    mistake: int = 100
    blunder: int = 200

    def __post_init__(self) -> None:
        if not (0 <= self.inaccuracy <= self.mistake <= self.blunder):
            raise ValueError(
                "Ngưỡng phải thỏa 0 <= inaccuracy <= mistake <= blunder, "
                f"nhận được: {self}"
            )


@dataclass(frozen=True)
class EngineConfig:
    """Tham số chạy Stockfish."""

    depth: int | None = 14
    time_limit: float | None = None
    threads: int | None = 1
    hash_mb: int | None = 64
    mate_score: int = 10000

    def to_limit(self) -> chess.engine.Limit:
        """Tạo giới hạn tìm kiếm cho python-chess."""
        if self.depth is None and self.time_limit is None:
            return chess.engine.Limit(depth=14)
        return chess.engine.Limit(depth=self.depth, time=self.time_limit)


@dataclass(frozen=True)
class AnalysisConfig:
    """Cấu hình tổng hợp cho bộ phân tích."""

    engine: EngineConfig = field(default_factory=EngineConfig)
    thresholds: AnalysisThresholds = field(default_factory=AnalysisThresholds)


@dataclass(frozen=True)
class MoveAnalysis:
    """Kết quả phân tích cho một nước đi (1 ply)."""

    ply: int
    move_number: int
    turn: str
    fen_before: str
    move_uci: str
    move_san: str
    best_move: str | None
    score_before: int
    score_after: int
    centipawn_loss: int
    classification: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_analysis_config(config_path: str | Path | None = None) -> AnalysisConfig:
    """Đọc cấu hình YAML; dùng mặc định có sẵn nếu không truyền file."""
    path: Path | None
    if config_path is not None:
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file cấu hình: {path}")
    elif DEFAULT_CONFIG_PATH.is_file():
        path = DEFAULT_CONFIG_PATH
    else:
        return AnalysisConfig()

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"File cấu hình YAML không hợp lệ: {path}")

    eng_raw = raw.get("engine") or {}
    thr_raw = raw.get("thresholds") or {}
    if not isinstance(eng_raw, dict) or not isinstance(thr_raw, dict):
        raise ValueError(f"Mục engine/thresholds trong {path} phải là mapping")

    engine_cfg = EngineConfig(
        depth=eng_raw.get("depth", EngineConfig.depth),
        time_limit=eng_raw.get("time_limit", EngineConfig.time_limit),
        threads=eng_raw.get("threads", EngineConfig.threads),
        hash_mb=eng_raw.get("hash_mb", EngineConfig.hash_mb),
        mate_score=int(eng_raw.get("mate_score", EngineConfig.mate_score)),
    )
    thresholds = AnalysisThresholds(
        inaccuracy=int(thr_raw.get("inaccuracy", AnalysisThresholds.inaccuracy)),
        mistake=int(thr_raw.get("mistake", AnalysisThresholds.mistake)),
        blunder=int(thr_raw.get("blunder", AnalysisThresholds.blunder)),
    )
    return AnalysisConfig(engine=engine_cfg, thresholds=thresholds)


def win_percent(cp: float | int) -> float:
    """Quy đổi centipawn (kẹp trong [-1000, 1000]) sang xác suất thắng theo thang 0-100."""
    clamped = max(-1000.0, min(1000.0, float(cp)))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * clamped)) - 1.0)


def score_to_cp(
    score: chess.engine.PovScore,
    color: chess.Color,
    mate_score: int = 10000,
) -> int:
    """Quy đổi PovScore sang centipawn theo góc nhìn của bên `color`."""
    cp = score.pov(color).score(mate_score=mate_score)
    if cp is None:
        raise RuntimeError("Engine không trả về điểm đánh giá hợp lệ")
    return int(cp)


def classify_cpl(cpl: int, thresholds: AnalysisThresholds) -> str:
    """Phân loại nước đi theo centipawn loss."""
    if cpl >= thresholds.blunder:
        return "blunder"
    if cpl >= thresholds.mistake:
        return "mistake"
    if cpl >= thresholds.inaccuracy:
        return "inaccuracy"
    return "good"


def load_pgn_game(pgn_path: str | Path) -> chess.pgn.Game:
    """Đọc và kiểm tra tính hợp lệ của file PGN."""
    path = Path(pgn_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file PGN: {path}")

    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"File PGN rỗng: {path}")

    game = chess.pgn.read_game(io.StringIO(text))
    if game is None:
        raise ValueError(f"Không đọc được ván cờ từ PGN: {path}")
    if game.errors:
        raise ValueError(f"PGN không hợp lệ ({path}): {game.errors}")
    if not any(game.mainline_moves()):
        raise ValueError(f"PGN không có nước đi nào: {path}")
    return game


def resolve_stockfish_path(stockfish_path: str | Path | None = None) -> str:
    """Xác định đường dẫn binary Stockfish từ tham số, STOCKFISH_PATH, cạnh executable hoặc PATH."""
    if stockfish_path is not None:
        raw = str(stockfish_path).strip()
        if not raw:
            raise EngineNotFoundError(
                "Thiếu đường dẫn Stockfish: đặt biến môi trường STOCKFISH_PATH "
                "hoặc truyền tham số stockfish_path"
            )
        candidate = Path(raw)
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(raw)
        if found:
            return found
        raise EngineNotFoundError(f"Không tìm thấy binary Stockfish: {raw}")

    found_path = find_stockfish()
    if found_path is not None:
        return str(found_path)

    env_raw = os.environ.get("STOCKFISH_PATH", "").strip()
    if env_raw:
        found = shutil.which(env_raw)
        if found:
            return found
        raise EngineNotFoundError(f"Không tìm thấy binary Stockfish: {env_raw}")

    raise EngineNotFoundError(
        "Thiếu đường dẫn Stockfish: đặt biến môi trường STOCKFISH_PATH, "
        "đặt stockfish.exe cạnh ứng dụng hoặc truyền tham số stockfish_path"
    )


def configure_engine_options(
    engine: chess.engine.SimpleEngine,
    engine_cfg: EngineConfig | None,
) -> None:
    """Áp dụng cấu hình Threads, Hash và mở khóa 100% sức mạnh tối đa (Skill Level 20)."""
    if engine_cfg is None:
        return
    options: dict[str, Any] = {}
    if engine_cfg.threads is not None and "Threads" in engine.options:
        cpu_max = max(1, os.cpu_count() or 1)
        options["Threads"] = max(1, min(int(engine_cfg.threads), cpu_max))
    if engine_cfg.hash_mb is not None and "Hash" in engine.options:
        options["Hash"] = max(16, int(engine_cfg.hash_mb))
    if "UCI_LimitStrength" in engine.options:
        options["UCI_LimitStrength"] = False
    if "Skill Level" in engine.options:
        options["Skill Level"] = 20
    if options:
        engine.configure(options)


def optimal_analysis_config() -> AnalysisConfig:
    """Tạo cấu hình Stockfish mạnh tối đa mà vẫn chừa nhân vật lý trống cho Camera & UI phản hồi tức thì."""
    cfg = load_analysis_config()
    cpu_total = max(1, os.cpu_count() or 4)
    # Trên Xeon 36 luồng (18 nhân thực), dùng 12 luồng vật lý cho Stockfish để chừa 6 nhân riêng cho Camera/UI
    recommended_threads = max(1, min(12, max(2, cpu_total // 3)))
    recommended_hash = 2048 if cpu_total >= 16 else (1024 if cpu_total >= 8 else 512)
    tuned_engine = EngineConfig(
        depth=max(20, int(cfg.engine.depth or 20)),
        time_limit=cfg.engine.time_limit,
        threads=recommended_threads,
        hash_mb=recommended_hash,
        mate_score=cfg.engine.mate_score,
    )
    return AnalysisConfig(engine=tuned_engine, thresholds=cfg.thresholds)


@contextmanager
def open_engine(
    stockfish_path: str | Path | None = None,
    engine_cfg: EngineConfig | None = None,
) -> Iterator[chess.engine.SimpleEngine]:
    """Mở và đóng Stockfish an toàn bằng context manager."""
    resolved = resolve_stockfish_path(stockfish_path)
    try:
        engine = chess.engine.SimpleEngine.popen_uci(resolved)
    except (OSError, chess.engine.EngineError) as exc:
        raise RuntimeError(f"Không thể khởi chạy Stockfish tại '{resolved}': {exc}") from exc

    try:
        configure_engine_options(engine, engine_cfg)
        yield engine
    finally:
        try:
            engine.quit()
        except chess.engine.EngineError:
            pass


def _analyse_position(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    limit: chess.engine.Limit,
) -> chess.engine.InfoDict:
    try:
        return engine.analyse(board, limit)
    except chess.engine.EngineError as exc:
        raise RuntimeError(f"Stockfish lỗi khi phân tích thế cờ '{board.fen()}': {exc}") from exc


def analyze_position(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    depth: int = 14,
    multipv: int = 3,
    time_limit: float | None = None,
) -> dict[str, Any]:
    """Phân tích thế cờ ở chế độ MultiPV, trả về điểm góc nhìn Trắng và danh sách nước ứng viên."""
    mate_score = 1000
    if board.is_checkmate():
        cp = -mate_score if board.turn == chess.WHITE else mate_score
        return {
            "cp": cp,
            "mate": 0,
            "win_pct": win_percent(cp),
            "candidates": [],
        }

    legal_count = board.legal_moves.count()
    if legal_count == 0 or (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.is_fivefold_repetition()
        or board.is_seventyfive_moves()
    ):
        return {
            "cp": 0,
            "mate": None,
            "win_pct": win_percent(0),
            "candidates": [],
        }

    effective_multipv = max(1, min(int(multipv), legal_count))
    limit = (
        chess.engine.Limit(depth=depth, time=time_limit)
        if time_limit is not None
        else chess.engine.Limit(depth=depth)
    )
    try:
        raw_infos = engine.analyse(board, limit, multipv=effective_multipv)
    except chess.engine.EngineError as exc:
        raise RuntimeError(f"Stockfish lỗi khi phân tích thế cờ '{board.fen()}': {exc}") from exc

    infos = [raw_infos] if isinstance(raw_infos, dict) else list(raw_infos)
    if not infos:
        raise RuntimeError(f"Stockfish không trả về dòng phân tích nào cho '{board.fen()}'")

    top_score = infos[0]["score"]
    top_cp = score_to_cp(top_score, chess.WHITE, mate_score=mate_score)
    top_mate = top_score.white().mate()
    reached_depth = infos[0].get("depth", depth)

    candidates: list[dict[str, Any]] = []
    for info in infos[:effective_multipv]:
        score = info["score"]
        cand_cp = score_to_cp(score, chess.WHITE, mate_score=mate_score)
        pv = info.get("pv") or []
        pv_san = _pv_to_san(board, pv, max_moves=5)
        if not pv or not pv_san:
            continue
        candidates.append(
            {
                "move_uci": pv[0].uci(),
                "san": pv_san[0],
                "cp": cand_cp,
                "win_pct": win_percent(cand_cp),
                "pv_san": pv_san,
            }
        )

    return {
        "cp": top_cp,
        "mate": top_mate,
        "depth": reached_depth,
        "win_pct": win_percent(top_cp),
        "candidates": candidates,
    }


def summarize_weak_moves(
    report: list[dict[str, Any]] | list[MoveAnalysis],
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Lọc các nước inaccuracy/mistake/blunder, sắp theo cp_loss giảm dần và trả về top_n nước."""
    if top_n <= 0:
        return []

    weak_labels = {"inaccuracy", "mistake", "blunder"}
    items: list[dict[str, Any]] = []

    for entry in report:
        row = entry.to_dict() if isinstance(entry, MoveAnalysis) else entry
        label = row.get("classification")
        if label not in weak_labels:
            continue

        cp_loss = int(row["centipawn_loss"] if "centipawn_loss" in row else row.get("cp_loss", 0))
        cp_before = row["score_before"] if "score_before" in row else row.get("cp_before", 0)
        cp_after = row["score_after"] if "score_after" in row else row.get("cp_after", 0)

        best_move_san = row.get("best_move_san")
        if best_move_san is None and row.get("best_move") and row.get("fen_before"):
            tmp_board = chess.Board(row["fen_before"])
            best_mv = chess.Move.from_uci(row["best_move"])
            if best_mv in tmp_board.legal_moves:
                best_move_san = tmp_board.san(best_mv)

        raw_pv = row.get("pv_san")
        if raw_pv is not None:
            pv_san = list(raw_pv)
        elif best_move_san is not None:
            pv_san = [best_move_san]
        else:
            pv_san = []

        items.append(
            {
                "move_number": row.get("move_number"),
                "turn": row.get("turn"),
                "san": row.get("move_san") if "move_san" in row else row.get("san"),
                "cp_loss": cp_loss,
                "classification": label,
                "win_pct_before": win_percent(cp_before),
                "win_pct_after": win_percent(cp_after),
                "best_move_san": best_move_san,
                "pv_san": pv_san,
            }
        )

    items.sort(key=lambda item: item["cp_loss"], reverse=True)
    return items[:top_n]


def _pv_to_san(
    board: chess.Board,
    pv: list[chess.Move] | None,
    max_moves: int = 4,
) -> list[str]:
    """Đổi tối đa max_moves nước trong PV sang ký hiệu SAN trên bản sao bàn cờ."""
    if not pv:
        return []
    tmp = board.copy()
    sans: list[str] = []
    for mv in pv[:max_moves]:
        if mv not in tmp.legal_moves:
            break
        sans.append(tmp.san(mv))
        tmp.push(mv)
    return sans


def analyze_move(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    move: chess.Move,
    depth: int = 14,
    thresholds: AnalysisThresholds | None = None,
) -> dict[str, Any]:
    """Phân tích một nước đi đơn lẻ và trả về dict kết quả (mate quy đổi 1000 cp)."""
    if move not in board.legal_moves:
        raise ValueError(f"Nước đi không hợp lệ trên thế cờ hiện tại: {move.uci()}")

    thr = thresholds or AnalysisThresholds()
    limit = chess.engine.Limit(depth=depth)
    mate_score = 1000
    mover = board.turn
    move_san = board.san(move)

    info_before = _analyse_position(engine, board, limit)
    cp_before = score_to_cp(info_before["score"], mover, mate_score=mate_score)
    pv_san = _pv_to_san(board, info_before.get("pv"), max_moves=4)
    best_move_san = pv_san[0] if pv_san else None

    board_after = board.copy()
    board_after.push(move)

    if board_after.is_checkmate():
        cp_after = mate_score
    elif (
        board_after.is_stalemate()
        or board_after.is_insufficient_material()
        or board_after.is_fivefold_repetition()
        or board_after.is_seventyfive_moves()
    ):
        cp_after = 0
    else:
        info_after = _analyse_position(engine, board_after, limit)
        cp_after = score_to_cp(info_after["score"], mover, mate_score=mate_score)

    cp_loss = max(0, cp_before - cp_after)
    return {
        "san": move_san,
        "cp_before": cp_before,
        "cp_after": cp_after,
        "cp_loss": cp_loss,
        "best_move_san": best_move_san,
        "pv_san": pv_san,
        "classification": classify_cpl(cp_loss, thr),
    }


def analyze_game(
    game: chess.pgn.Game,
    engine: chess.engine.SimpleEngine,
    config: AnalysisConfig | None = None,
) -> list[MoveAnalysis]:
    """Phân tích toàn bộ nước đi chính của một ván cờ."""
    cfg = config or AnalysisConfig()
    limit = cfg.engine.to_limit()
    mate_score = cfg.engine.mate_score

    board = game.board()
    moves = list(game.mainline_moves())
    if not moves:
        raise ValueError("Ván cờ không có nước đi nào để phân tích")

    curr_info: chess.engine.InfoDict | None = _analyse_position(engine, board, limit)
    results: list[MoveAnalysis] = []

    for ply, move in enumerate(moves, start=1):
        mover = board.turn
        fen_before = board.fen()
        move_number = board.fullmove_number
        move_san = board.san(move)

        if curr_info is None or "score" not in curr_info:
            curr_info = _analyse_position(engine, board, limit)

        score_before = score_to_cp(curr_info["score"], mover, mate_score=mate_score)
        pv = curr_info.get("pv")
        best_move = pv[0].uci() if pv else None

        board.push(move)

        if board.is_checkmate():
            next_info = None
            score_after = mate_score
        elif (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.is_fivefold_repetition()
            or board.is_seventyfive_moves()
        ):
            next_info = None
            score_after = 0
        else:
            next_info = _analyse_position(engine, board, limit)
            score_after = score_to_cp(next_info["score"], mover, mate_score=mate_score)

        cpl = max(0, score_before - score_after)
        results.append(
            MoveAnalysis(
                ply=ply,
                move_number=move_number,
                turn="white" if mover == chess.WHITE else "black",
                fen_before=fen_before,
                move_uci=move.uci(),
                move_san=move_san,
                best_move=best_move,
                score_before=score_before,
                score_after=score_after,
                centipawn_loss=cpl,
                classification=classify_cpl(cpl, cfg.thresholds),
            )
        )
        curr_info = next_info

    return results


def analyze_pgn(
    pgn_path: str | Path,
    output_json: str | Path | None = None,
    config_path: str | Path | None = None,
    stockfish_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Đọc PGN, chạy Stockfish phân tích từng nước và tùy chọn ghi JSON."""
    cfg = load_analysis_config(config_path)
    game = load_pgn_game(pgn_path)

    with open_engine(stockfish_path=stockfish_path, engine_cfg=cfg.engine) as engine:
        records = [item.to_dict() for item in analyze_game(game, engine, cfg)]

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return records


def main(argv: list[str] | None = None) -> int:
    """CLI: python -m chessvision.analysis --pgn game.pgn --out out.json."""
    parser = argparse.ArgumentParser(description="Phân tích ván cờ PGN bằng Stockfish")
    parser.add_argument("--pgn", required=True, help="Đường dẫn file PGN")
    parser.add_argument("--out", required=True, help="Đường dẫn file JSON đầu ra")
    parser.add_argument(
        "--config",
        default=None,
        help="File YAML cấu hình (mặc định configs/analysis.yaml)",
    )
    parser.add_argument(
        "--stockfish",
        default=None,
        help="Đường dẫn binary Stockfish (mặc định lấy từ STOCKFISH_PATH)",
    )
    args = parser.parse_args(argv)

    analyze_pgn(
        pgn_path=args.pgn,
        output_json=args.out,
        config_path=args.config,
        stockfish_path=args.stockfish,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
