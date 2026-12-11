"""Công cụ chụp khung hình ván cờ thật theo từng nước đi và xuất annotations.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import chess
import cv2
import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from chessvision.board_warp import BoardCalibration, load_calibration
from chessvision.tracker import FrameTracker, TrackResult

VALID_CAPTURE_SPLITS: frozenset[str] = frozenset({"train", "test"})


def parse_move(board: chess.Board, move_text: str) -> chess.Move:
    """Phân tích nước đi dạng UCI hoặc SAN hợp lệ trên bàn cờ hiện tại."""
    text = move_text.strip()
    if not text:
        raise ValueError("Move text must not be empty")

    try:
        move = board.parse_uci(text)
    except ValueError:
        move = None
    if move is not None:
        return move

    try:
        return board.parse_san(text)
    except ValueError as exc:
        raise ValueError(f"Illegal or invalid UCI/SAN move {text!r}: {exc}") from exc


def corners_to_dict(calibration: BoardCalibration) -> dict[str, list[float]]:
    """Chuyển 4 góc hiệu chuẩn sang dict {tên_góc: [x, y]} khớp load_own_samples."""
    return {
        name: [float(pt[0]), float(pt[1])]
        for name, pt in zip(calibration.corner_order, calibration.corners)
    }


class CaptureSession:
    """Quản lý trạng thái ván cờ, kiểm tra khung ổn định và ghi annotations.json."""

    def __init__(
        self,
        output_dir: str | Path,
        calibration: BoardCalibration,
        *,
        game_id: int = 1,
        split: str = "train",
        start_fen: str | None = None,
        tracker: FrameTracker | None = None,
        annotations_file: str = "annotations.json",
    ) -> None:
        if split not in VALID_CAPTURE_SPLITS:
            raise ValueError(
                f"split must be one of {sorted(VALID_CAPTURE_SPLITS)}, got {split!r}"
            )
        if game_id < 0:
            raise ValueError(f"game_id must be non-negative, got {game_id}")

        self.output_dir = Path(output_dir)
        self.calibration = calibration
        self.game_id = int(game_id)
        self.split = split
        self.annotations_file = annotations_file
        self.board = chess.Board(start_fen) if start_fen else chess.Board()
        self.tracker = tracker or FrameTracker(
            white_side=calibration.white_side,
            corner_order=calibration.corner_order,
        )

        self._last_stable_frame: np.ndarray | None = None
        self._is_stable: bool = False
        self._samples: list[dict[str, Any]] = []
        self._next_image_id: int = 1
        self._move_index: int = 0

    @property
    def fen(self) -> str:
        """FEN hiện tại của bàn cờ."""
        return self.board.fen()

    @property
    def is_stable(self) -> bool:
        """Khung gần nhất có ổn định và không bị tay che hay không."""
        return self._is_stable

    @property
    def move_index(self) -> int:
        """Chỉ số nước đi hiện tại trong ván."""
        return self._move_index

    @property
    def samples(self) -> list[dict[str, Any]]:
        """Bản sao danh sách mẫu đã ghi nhận."""
        return list(self._samples)

    def process_frame(self, frame: np.ndarray) -> TrackResult:
        """Đưa khung hình mới qua warp + tracker để cập nhật trạng thái ổn định."""
        warped = self.calibration.warp(frame)
        result = self.tracker.update(warped)
        if result.stable and not result.hand_detected:
            self._last_stable_frame = frame.copy()
            self._is_stable = True
        else:
            self._is_stable = False
        return result

    def capture_stable_frame(self) -> dict[str, Any] | None:
        """Lưu khung ổn định gần nhất vào images/ và thêm bản ghi mẫu."""
        if not self._is_stable or self._last_stable_frame is None:
            return None

        images_dir = self.output_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        image_id = self._next_image_id
        filename = f"game{self.game_id:04d}_move{self._move_index:04d}_img{image_id:06d}.png"
        image_path = images_dir / filename
        if not cv2.imwrite(str(image_path), self._last_stable_frame):
            raise OSError(f"Failed to write captured frame to {image_path}")

        sample: dict[str, Any] = {
            "image_id": image_id,
            "path": f"images/{filename}",
            "fen": self.board.fen(),
            "game_id": self.game_id,
            "corners": corners_to_dict(self.calibration),
            "split": self.split,
            "move_index": self._move_index,
        }
        self._samples.append(sample)
        self._next_image_id += 1
        return sample

    def apply_move(self, move_text: str) -> chess.Move:
        """Áp dụng nước đi UCI hoặc SAN vào bàn cờ để cập nhật FEN."""
        move = parse_move(self.board, move_text)
        self.board.push(move)
        self._move_index += 1
        return move

    def save_annotations(self) -> Path:
        """Ghi danh sách mẫu ra annotations.json theo định dạng load_own_samples."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        ann_path = self.output_dir / self.annotations_file
        ann_path.write_text(json.dumps(self._samples, indent=2), encoding="utf-8")
        return ann_path


def _draw_overlay(frame: np.ndarray, session: CaptureSession, status: str) -> np.ndarray:
    """Vẽ thông tin trạng thái và hướng dẫn phím lên khung hiển thị."""
    vis = frame.copy()
    lines = [
        f"Status: {status} | Stable: {session.is_stable} | Saved: {len(session.samples)}",
        f"Move #{session.move_index} | Split: {session.split}",
        f"FEN: {session.fen}",
        "Keys: [Space] save frame | [n] enter UCI/SAN move | [q] quit & save",
    ]
    for idx, text in enumerate(lines):
        cv2.putText(
            vis,
            text,
            (10, 24 + idx * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0) if session.is_stable else (0, 200, 255),
            1,
            cv2.LINE_AA,
        )
    return vis


def run_capture_loop(
    session: CaptureSession,
    *,
    camera_index: int = 0,
    window_name: str = "ChessVision Capture",
    input_fn: Callable[[str], str] = input,
) -> Path:
    """Mở camera, xử lý phím Space/n/q và ghi annotations.json khi thoát."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            result = session.process_frame(frame)
            vis = _draw_overlay(frame, session, result.status)
            cv2.imshow(window_name, vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                saved = session.capture_stable_frame()
                if saved is None:
                    print("Frame not stable yet; skipped.")
                else:
                    print(f"Saved {saved['path']} (move_index={saved['move_index']})")
            elif key == ord("n"):
                move_text = input_fn("Enter move (UCI or SAN): ")
                try:
                    move = session.apply_move(move_text)
                    print(f"Applied move {move.uci()} -> {session.fen}")
                except ValueError as exc:
                    print(f"Invalid move: {exc}")
            elif key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return session.save_annotations()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho công cụ chụp ván cờ."""
    parser = argparse.ArgumentParser(description="Capture labeled chess game frames from camera.")
    parser.add_argument("--calibration", required=True, help="Path to calibration.json")
    parser.add_argument("--output-dir", required=True, help="Directory for images/ and annotations.json")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    parser.add_argument("--game-id", type=int, default=1, help="Integer game ID (default: 1)")
    parser.add_argument(
        "--split",
        choices=sorted(VALID_CAPTURE_SPLITS),
        default="train",
        help="Dataset split for this game (default: train)",
    )
    parser.add_argument("--start-fen", default=None, help="Optional starting FEN")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Điểm vào CLI cho tools/capture_game.py."""
    args = parse_args(argv)
    calibration = load_calibration(args.calibration)
    session = CaptureSession(
        args.output_dir,
        calibration,
        game_id=args.game_id,
        split=args.split,
        start_fen=args.start_fen,
    )
    ann_path = run_capture_loop(session, camera_index=args.camera)
    print(f"Wrote {len(session.samples)} samples to {ann_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
