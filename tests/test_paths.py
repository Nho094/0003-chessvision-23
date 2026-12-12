"""Unit tests cho chessvision.paths."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from chessvision import paths


def test_get_app_root_unfrozen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(sys, "frozen", raising=False)
    expected = Path(paths.__file__).resolve().parents[1]
    assert paths.get_app_root() == expected


def test_get_app_root_frozen(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_exe = tmp_path / "dist" / "ChessVision.exe"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))
    assert paths.get_app_root() == fake_exe.resolve().parent


def test_default_location_helpers(tmp_path: Path) -> None:
    assert paths.assets_pieces_dir(tmp_path) == tmp_path / "assets" / "pieces"
    assert paths.calibration_path(tmp_path) == tmp_path / "calibration.json"
    assert paths.games_dir(tmp_path) == tmp_path / "games"
    assert paths.analysis_config_path(tmp_path) == tmp_path / "configs" / "analysis.yaml"
    assert paths.finetune_model_dir(tmp_path) == tmp_path / "models"


def test_find_checkpoint_priority(tmp_path: Path) -> None:
    assert paths.find_checkpoint(tmp_path) is None

    # Tạo ngược từ ưu tiên thấp lên cao để kiểm tra từng mức ưu tiên.
    ordered = [
        tmp_path / "runs" / "default" / "model.pt",
        tmp_path / "runs" / "member_a" / "model.pt",
        tmp_path / "runs" / "finetune_member_a" / "model.pt",
        tmp_path / "runs" / "custom_board" / "model.pt",
        tmp_path / "models" / "model.pt",
        tmp_path / "models" / "custom_board.pt",
    ]
    for ckpt in ordered:
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_bytes(b"pt")
        assert paths.find_checkpoint(tmp_path) == ckpt


def test_find_stockfish_priority(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("STOCKFISH_PATH", raising=False)
    monkeypatch.setattr(paths.shutil, "which", lambda _name: None)
    assert paths.find_stockfish(tmp_path) is None

    # Mức 4: shutil.which
    which_bin = tmp_path / "usr_bin" / "stockfish"
    which_bin.parent.mkdir(parents=True, exist_ok=True)
    which_bin.write_bytes(b"bin")
    monkeypatch.setattr(paths.shutil, "which", lambda _name: str(which_bin))
    assert paths.find_stockfish(tmp_path) == which_bin

    # Mức 3: stockfish.exe cạnh executable
    root_exe = tmp_path / "stockfish.exe"
    root_exe.write_bytes(b"exe")
    assert paths.find_stockfish(tmp_path) == root_exe

    # Mức 2: stockfish/stockfish.exe cạnh executable
    nested_exe = tmp_path / "stockfish" / "stockfish.exe"
    nested_exe.parent.mkdir(parents=True, exist_ok=True)
    nested_exe.write_bytes(b"exe")
    assert paths.find_stockfish(tmp_path) == nested_exe

    # Mức 1: biến môi trường STOCKFISH_PATH (bỏ qua nếu file không tồn tại)
    monkeypatch.setenv("STOCKFISH_PATH", str(tmp_path / "missing_sf"))
    assert paths.find_stockfish(tmp_path) == nested_exe

    env_sf = tmp_path / "custom_sf"
    env_sf.write_bytes(b"sf")
    monkeypatch.setenv("STOCKFISH_PATH", str(env_sf))
    assert paths.find_stockfish(tmp_path) == env_sf
