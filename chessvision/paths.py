"""Định vị thư mục gốc và các đường dẫn mặc định cho ChessVision (chạy nguồn hoặc đóng gói)."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

# Thứ tự ưu tiên tìm checkpoint: bản đóng gói trước, sau đó các đường dẫn runs cũ.
CHECKPOINT_CANDIDATES: tuple[Path, ...] = (
    Path("models/custom_board.pt"),
    Path("models/model.pt"),
    Path("runs/custom_board/model.pt"),
    Path("runs/finetune_member_a/model.pt"),
    Path("runs/member_a/model.pt"),
    Path("runs/default/model.pt"),
)

# Đường dẫn Stockfish đi kèm cạnh file thực thi / thư mục gốc.
STOCKFISH_LOCAL_CANDIDATES: tuple[Path, ...] = (
    Path("stockfish/stockfish.exe"),
    Path("stockfish.exe"),
)


def get_app_root() -> Path:
    """Trả về thư mục chứa executable khi đóng gói (sys.frozen), ngược lại trả về gốc dự án."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def assets_pieces_dir(root: Path | None = None) -> Path:
    """Thư mục chứa ảnh quân cờ mặc định."""
    return (root if root is not None else get_app_root()) / "assets" / "pieces"


def calibration_path(root: Path | None = None) -> Path:
    """Đường dẫn file calibration.json mặc định."""
    return (root if root is not None else get_app_root()) / "calibration.json"


def games_dir(root: Path | None = None) -> Path:
    """Thư mục lưu ván cờ PGN mặc định."""
    return (root if root is not None else get_app_root()) / "games"


def analysis_config_path(root: Path | None = None) -> Path:
    """Đường dẫn file cấu hình phân tích Stockfish mặc định."""
    return (root if root is not None else get_app_root()) / "configs" / "analysis.yaml"


def finetune_model_dir(root: Path | None = None) -> Path:
    """Thư mục lưu model sau khi tinh chỉnh."""
    return (root if root is not None else get_app_root()) / "models"


def find_checkpoint(root: Path | None = None) -> Path | None:
    """Tìm checkpoint theo thứ tự ưu tiên, trả về None nếu không có file nào tồn tại."""
    base = root if root is not None else get_app_root()
    for rel in CHECKPOINT_CANDIDATES:
        candidate = base / rel
        if candidate.is_file():
            return candidate
    return None


def find_stockfish(root: Path | None = None) -> Path | None:
    """Tìm binary Stockfish theo thứ tự: STOCKFISH_PATH -> cạnh executable -> PATH hệ thống."""
    env_raw = os.environ.get("STOCKFISH_PATH", "").strip()
    if env_raw:
        env_path = Path(env_raw)
        if env_path.is_file():
            return env_path

    base = root if root is not None else get_app_root()
    for rel in STOCKFISH_LOCAL_CANDIDATES:
        candidate = base / rel
        if candidate.is_file():
            return candidate

    which_path = shutil.which("stockfish")
    if which_path:
        return Path(which_path)

    return None
