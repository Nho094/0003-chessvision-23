"""Kiểm thử CPU nhanh cho tools/preview_warp.py bằng ảnh và annotation tổng hợp."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tools.adapters import ChessReDSample
from tools.preview_warp import (
    draw_warp_overlay,
    generate_previews,
    main,
    select_evenly_across_games,
)


def _make_sample(image_id: int, game_id: int, move_index: int | None = None) -> ChessReDSample:
    corners = np.array(
        [[10.0, 10.0], [210.0, 10.0], [210.0, 210.0], [10.0, 210.0]],
        dtype=np.float32,
    )
    return ChessReDSample(
        image_id=image_id,
        image_path=Path(f"img_{image_id}.png"),
        fen="8/8/8/8/8/8/8/8",
        game_id=game_id,
        corners=corners,
        move_index=move_index,
    )


def _create_synthetic_dataset(root: Path, games: int = 3, per_game: int = 3) -> Path:
    """Tạo dataset tổng hợp theo định dạng ChessReD trong tmp_path."""
    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    categories = [
        {"id": 0, "name": "white-pawn"},
        {"id": 1, "name": "black-pawn"},
        {"id": 2, "name": "empty"},
    ]
    images = []
    pieces = []
    corners_list = []

    img_id = 1
    for gid in range(1, games + 1):
        for idx in range(per_game):
            rel_path = f"images/g{gid}_IMG{idx:03d}.png"
            canvas = np.full((240, 240, 3), 40, dtype=np.uint8)
            # Vẽ bàn cờ giả bên trong vùng 4 góc (20..220).
            cv2.rectangle(canvas, (20, 20), (220, 220), (180, 180, 180), -1)
            cv2.imwrite(str(root / rel_path), canvas)

            images.append({"id": img_id, "path": rel_path, "game_id": gid})
            pieces.append(
                {"image_id": img_id, "category_id": 0, "chessboard_position": "a1"}
            )
            pieces.append(
                {"image_id": img_id, "category_id": 1, "chessboard_position": "h8"}
            )
            corners_list.append(
                {
                    "image_id": img_id,
                    "corners": {
                        "top_left": [20.0, 20.0],
                        "top_right": [220.0, 20.0],
                        "bottom_right": [220.0, 220.0],
                        "bottom_left": [20.0, 220.0],
                    },
                }
            )
            img_id += 1

    # Thêm một ảnh không có 4 góc để kiểm tra lọc only_with_corners.
    no_corner_rel = "images/no_corners.png"
    cv2.imwrite(str(root / no_corner_rel), np.zeros((240, 240, 3), dtype=np.uint8))
    images.append({"id": img_id, "path": no_corner_rel, "game_id": 99})

    ann = {
        "categories": categories,
        "images": images,
        "annotations": {
            "pieces": pieces,
            "corners": corners_list,
        },
    }
    ann_path = root / "annotations.json"
    ann_path.write_text(json.dumps(ann), encoding="utf-8")
    return ann_path


def test_select_evenly_across_games_more_games_than_count() -> None:
    samples = [_make_sample(image_id=g * 10 + i, game_id=g, move_index=i) for g in range(12) for i in range(2)]
    selected = select_evenly_across_games(samples, count=6)
    assert len(selected) == 6
    game_ids = [s.game_id for s in selected]
    assert len(set(game_ids)) == 6
    assert game_ids[0] == 0
    assert game_ids[-1] == 11


def test_select_evenly_across_games_fewer_games_than_count() -> None:
    samples = [_make_sample(image_id=g * 10 + i, game_id=g, move_index=i) for g in (1, 2) for i in range(5)]
    selected = select_evenly_across_games(samples, count=6)
    assert len(selected) == 6
    assert sum(1 for s in selected if s.game_id == 1) == 3
    assert sum(1 for s in selected if s.game_id == 2) == 3


def test_select_evenly_across_games_invalid_count() -> None:
    with pytest.raises(ValueError, match="positive"):
        select_evenly_across_games([], count=0)


def test_draw_warp_overlay_draws_grid_labels_and_markers() -> None:
    base = np.full((512, 512, 3), 120, dtype=np.uint8)
    # Trắng ở e2 (file=4, rank=1 -> row=6, col=4), đen ở d7 (file=3, rank=6 -> row=1, col=3).
    fen = "8/3p4/8/8/8/8/4P3/8"
    out = draw_warp_overlay(base, fen)

    assert out.shape == (512, 512, 3)
    assert out.dtype == np.uint8
    # Không sửa ảnh gốc tại chỗ.
    assert np.all(base == 120)

    # Kiểm tra đường lưới 8x8 tại ranh giới ô x=64, y=64 (màu xanh lá BGR=(0,255,0)).
    assert tuple(out[32, 64]) == (0, 255, 0)
    assert tuple(out[64, 32]) == (0, 255, 0)

    # Ô có quân (e2: row=6, col=4; d7: row=1, col=3) phải khác màu nền ở tâm ô.
    e2_patch = out[6 * 64 + 10 : 7 * 64 - 10, 4 * 64 + 10 : 5 * 64 - 10]
    d7_patch = out[1 * 64 + 10 : 2 * 64 - 10, 3 * 64 + 10 : 4 * 64 - 10]
    empty_patch = out[3 * 64 + 10 : 4 * 64 - 10, 3 * 64 + 10 : 4 * 64 - 10]

    assert np.any(e2_patch != 120)
    assert np.any(d7_patch != 120)
    assert np.all(empty_patch == 120)

    # Ô a1 (row=7, col=0) và h8 (row=0, col=7) có nhãn nên phải khác màu nền.
    a1_patch = out[7 * 64 + 5 : 8 * 64 - 2, 2 : 60]
    h8_patch = out[0 * 64 + 5 : 1 * 64 - 2, 7 * 64 + 2 : 8 * 64 - 2]
    assert np.any(a1_patch != 120)
    assert np.any(h8_patch != 120)


def test_generate_previews_writes_six_pngs_evenly_across_games(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    _create_synthetic_dataset(dataset_root, games=3, per_game=3)
    out_dir = tmp_path / "previews"

    written = generate_previews(root=dataset_root, output_dir=out_dir)

    assert len(written) == 6
    assert all(p.is_file() and p.suffix == ".png" for p in written)
    # 3 ván, mặc định 6 ảnh -> mỗi ván 2 ảnh.
    prefixes = [p.name.split("_")[0] for p in written]
    assert prefixes.count("game001") == 2
    assert prefixes.count("game002") == 2
    assert prefixes.count("game003") == 2

    img = cv2.imread(str(written[0]), cv2.IMREAD_COLOR)
    assert img is not None
    assert img.shape == (512, 512, 3)


def test_cli_main_generates_previews(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    _create_synthetic_dataset(dataset_root, games=2, per_game=2)
    out_dir = tmp_path / "cli_previews"

    rc = main(
        [
            "--root",
            str(dataset_root),
            "--output-dir",
            str(out_dir),
            "--count",
            "4",
            "--white-side",
            "top",
            "--size",
            "256",
        ]
    )

    assert rc == 0
    pngs = sorted(out_dir.glob("*.png"))
    assert len(pngs) == 4
    img = cv2.imread(str(pngs[0]), cv2.IMREAD_COLOR)
    assert img is not None
    assert img.shape == (256, 256, 3)
