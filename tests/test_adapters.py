"""Kiểm thử bộ đọc ChessReD và ánh xạ FEN -> nhãn 64 ô trong tools/adapters.py."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tools.adapters import (
    ChessReDSample,
    DEFAULT_CORNER_ORDER,
    fen_to_labels,
    load_chessred,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = REPO_ROOT / "sample_data"
SAMPLE_ANN_FILE = "annotations_sample.json"


def _load_sample_json() -> dict[str, Any]:
    return json.loads((SAMPLE_DIR / SAMPLE_ANN_FILE).read_text(encoding="utf-8"))


def _write_json(tmp_path: Path, payload: dict[str, Any], name: str = "annotations.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_load_chessred_sample_data() -> None:
    samples = load_chessred(SAMPLE_DIR, annotations_file=SAMPLE_ANN_FILE)
    assert len(samples) == 3
    assert all(isinstance(s, ChessReDSample) for s in samples)

    first = samples[0]
    assert first.image_id == 0
    assert first.image_path == SAMPLE_DIR / "images/0/G000_IMG000.jpg"
    assert first.game_id == 0
    assert first.move_index == 0
    assert first.fen == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
    assert first.split is None
    assert first.corners is not None
    assert first.corners.shape == (4, 2)
    assert first.corners.dtype == np.float32
    np.testing.assert_allclose(
        first.corners,
        np.array(
            [
                [488.7, 1078.7],
                [1772.23, 638.59],
                [2610.3, 1560.9],
                [1063.3, 2304.1],
            ],
            dtype=np.float32,
        ),
    )

    # Ảnh 1 là thế cờ sau nước 1. b4
    assert samples[1].image_id == 1
    assert samples[1].fen == "rnbqkbnr/pppppppp/8/8/1P6/8/P1PPPPPP/RNBQKBNR"


def test_load_chessred_optional_corners_and_filter(tmp_path: Path) -> None:
    data = _load_sample_json()
    # Bỏ góc của image_id=1 để kiểm tra corners=None và only_with_corners=True
    data["annotations"]["corners"] = [
        c for c in data["annotations"]["corners"] if c["image_id"] != 1
    ]
    _write_json(tmp_path, data)

    all_samples = load_chessred(tmp_path)
    assert len(all_samples) == 3
    assert all_samples[0].corners is not None
    assert all_samples[1].corners is None
    assert all_samples[2].corners is not None

    filtered = load_chessred(tmp_path, only_with_corners=True)
    assert [s.image_id for s in filtered] == [0, 2]
    assert all(s.corners is not None for s in filtered)


def test_load_chessred_custom_corner_order_and_env_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _load_sample_json()
    data["splits"] = {
        "train": {"image_ids": [0, 1]},
        "val": {"image_ids": [2]},
        "chessred2k": {
            "train": {"image_ids": [0]},
            "val": {"image_ids": [1]},
            "test": {"image_ids": [2]},
        },
    }
    _write_json(tmp_path, data)
    monkeypatch.setenv("CHESSRED_DIR", str(tmp_path))

    custom_order = ("bottom_left", "bottom_right", "top_right", "top_left")
    samples = load_chessred(corner_order=custom_order, use_chessred2k_splits=True)
    assert [s.split for s in samples] == ["train", "val", "test"]
    assert samples[0].corners is not None
    np.testing.assert_allclose(
        samples[0].corners,
        np.array(
            [
                [1063.3, 2304.1],
                [2610.3, 1560.9],
                [1772.23, 638.59],
                [488.7, 1078.7],
            ],
            dtype=np.float32,
        ),
    )

    # Dùng splits cấp trên khi tắt use_chessred2k_splits
    samples_top = load_chessred(tmp_path, use_chessred2k_splits=False)
    assert [s.split for s in samples_top] == ["train", "train", "val"]


def _sq(name: str) -> int:
    """Chỉ số ô 0..63 theo thứ tự chess.SQUARES (a1=0 .. h8=63)."""
    return (int(name[1]) - 1) * 8 + ("abcdefgh".index(name[0]))


def test_fen_to_labels_starting_position_and_full_fen() -> None:
    board_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
    full_fen = f"{board_fen} w KQkq - 0 1"
    labels_short = fen_to_labels(board_fen)
    labels_full = fen_to_labels(full_fen)

    assert labels_short.shape == (64,)
    assert labels_short.dtype == np.uint8
    np.testing.assert_array_equal(labels_short, labels_full)

    # Kiểm tra đúng thứ tự chess.SQUARES: a1=0..h2=15 là trắng (1), rank 3..6 trống (0), rank 7..8 đen (2)
    assert np.all(labels_short[0:16] == 1)
    assert np.all(labels_short[16:48] == 0)
    assert np.all(labels_short[48:64] == 2)
    assert labels_short[_sq("a1")] == 1
    assert labels_short[_sq("e4")] == 0
    assert labels_short[_sq("h8")] == 2


def test_fen_to_labels_matches_sample_board() -> None:
    samples = load_chessred(SAMPLE_DIR, annotations_file=SAMPLE_ANN_FILE)
    labels = fen_to_labels(samples[1].fen)
    # Sau 1. b4: b2 trống (0), b4 có quân trắng (1)
    assert labels[_sq("b2")] == 0
    assert labels[_sq("b4")] == 1
    assert labels[_sq("a1")] == 1
    assert labels[_sq("e8")] == 2


@pytest.mark.parametrize(
    "bad_fen",
    [
        "",
        "   ",
        "8/8/8/8/8/8/8",  # thiếu hàng
        "8/8/8/8/8/8/8/8/8",  # thừa hàng
        "44/8/8/8/8/8/8/8",  # 2 chữ số liên tiếp
        "9/8/8/8/8/8/8/8",  # ký tự không hợp lệ
        "rnbqkbnr/ppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",  # hàng có 7 ô
        "rnbqkbnrP/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",  # hàng có 9 ô
        "xnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",  # ký tự quân lạ
        "8/8/8/8/8/8/8/8 w",  # số trường không phải 1 hoặc 6
        "8/8/8/8/8/8/8/8 x - - 0 1",  # FEN 6 trường sai lượt đi
    ],
)
def test_fen_to_labels_malformed_raises(bad_fen: str) -> None:
    with pytest.raises(ValueError):
        fen_to_labels(bad_fen)


@pytest.mark.parametrize("missing_key", ["images", "annotations", "categories"])
def test_load_chessred_missing_top_level_key(tmp_path: Path, missing_key: str) -> None:
    data = _load_sample_json()
    del data[missing_key]
    _write_json(tmp_path, data)
    with pytest.raises(ValueError, match=missing_key):
        load_chessred(tmp_path)


@pytest.mark.parametrize("missing_key", ["pieces", "corners"])
def test_load_chessred_missing_annotations_subkey(tmp_path: Path, missing_key: str) -> None:
    data = _load_sample_json()
    del data["annotations"][missing_key]
    _write_json(tmp_path, data)
    with pytest.raises(ValueError, match=missing_key):
        load_chessred(tmp_path)


@pytest.mark.parametrize("missing_key", ["id", "path", "game_id"])
def test_load_chessred_missing_image_key(tmp_path: Path, missing_key: str) -> None:
    data = _load_sample_json()
    del data["images"][0][missing_key]
    _write_json(tmp_path, data)
    with pytest.raises(ValueError, match=missing_key):
        load_chessred(tmp_path)


def test_load_chessred_missing_corner_key(tmp_path: Path) -> None:
    data = _load_sample_json()
    del data["annotations"]["corners"][0]["corners"]["top_left"]
    _write_json(tmp_path, data)
    with pytest.raises(ValueError, match="top_left"):
        load_chessred(tmp_path)


@pytest.mark.parametrize(
    "bad_coord",
    [
        [100.0],
        [100.0, 200.0, 300.0],
        ["100", 200.0],
        [True, 200.0],
        [float("nan"), 200.0],
        [float("inf"), 200.0],
        None,
    ],
)
def test_load_chessred_invalid_corner_coordinates(tmp_path: Path, bad_coord: Any) -> None:
    data = _load_sample_json()
    data["annotations"]["corners"][0]["corners"]["top_right"] = bad_coord
    _write_json(tmp_path, data)
    with pytest.raises(ValueError, match="top_right"):
        load_chessred(tmp_path)


def test_load_chessred_invalid_corner_order_and_missing_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="corner_order"):
        load_chessred(SAMPLE_DIR, annotations_file=SAMPLE_ANN_FILE, corner_order=("top_left",))

    monkeypatch.delenv("CHESSRED_DIR", raising=False)
    with pytest.raises(ValueError, match="CHESSRED_DIR"):
        load_chessred()

    with pytest.raises(FileNotFoundError):
        load_chessred(tmp_path)


def test_load_chessred_invalid_piece_annotations(tmp_path: Path) -> None:
    # Vị trí ô không hợp lệ
    bad_pos = _load_sample_json()
    bad_pos["annotations"]["pieces"][0]["chessboard_position"] = "z9"
    _write_json(tmp_path, bad_pos, "bad_pos.json")
    with pytest.raises(ValueError, match="chessboard_position"):
        load_chessred(tmp_path, annotations_file="bad_pos.json")

    # category_id không tồn tại
    bad_cat = _load_sample_json()
    bad_cat["annotations"]["pieces"][0]["category_id"] = 999
    _write_json(tmp_path, bad_cat, "bad_cat.json")
    with pytest.raises(ValueError, match="category_id"):
        load_chessred(tmp_path, annotations_file="bad_cat.json")

    # Trùng quân trên cùng một ô
    dup_sq = _load_sample_json()
    dup_piece = copy.deepcopy(dup_sq["annotations"]["pieces"][0])
    dup_sq["annotations"]["pieces"].append(dup_piece)
    _write_json(tmp_path, dup_sq, "dup_sq.json")
    with pytest.raises(ValueError, match="Duplicate piece"):
        load_chessred(tmp_path, annotations_file="dup_sq.json")


@pytest.mark.parametrize(
    ("rel_path", "expected"),
    [
        ("images/0/G000_IMG000.jpg", 0),
        ("images/0/G000_IMG012.jpg", 12),
        ("images/1/IMG42.png", 42),
        ("images/0/frame_01.jpg", None),
        ("images/0/G000_IMG.jpg", None),
        ("images/0/G000_IMGabc.jpg", None),
    ],
)
def test_load_chessred_move_index_parsing(
    tmp_path: Path, rel_path: str, expected: int | None
) -> None:
    data = _load_sample_json()
    data["images"][0]["path"] = rel_path
    _write_json(tmp_path, data)

    samples = load_chessred(tmp_path)
    assert samples[0].move_index == expected
