"""Tiện ích phát hiện camera và lưu cấu hình nguồn camera cho ChessVision."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import cv2

from chessvision.paths import get_app_root

DEFAULT_SYSFS_DIR = Path("/sys/class/video4linux")


@dataclass(frozen=True)
class CameraInfo:
    """Thông tin một thiết bị camera phát hiện được."""

    index: int
    name: str
    width: int
    height: int
    in_use: bool = False


def normalize_source(value: int | str) -> int | str:
    """Chuẩn hóa nguồn camera: chuỗi toàn chữ số -> int, ngược lại -> str đã strip."""
    if isinstance(value, bool):
        raise ValueError("Nguồn camera không hợp lệ.")
    if isinstance(value, int):
        if value < 0:
            raise ValueError("Chỉ số camera không được âm.")
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("Nguồn camera không được để trống.")
        if text.isascii() and text.isdigit():
            return int(text)
        return text
    raise ValueError(f"Kiểu nguồn camera không được hỗ trợ: {type(value).__name__}")


def _default_backend() -> int | None:
    """Chọn backend OpenCV mặc định theo hệ điều hành."""
    if sys.platform.startswith("linux"):
        return getattr(cv2, "CAP_V4L2", None)
    if sys.platform == "win32":
        return getattr(cv2, "CAP_DSHOW", None)
    return None


def _read_camera_name(index: int, sysfs_dir: Path) -> str:
    """Đọc tên thiết bị từ sysfs; nếu không có thì trả về 'Camera {index}'."""
    name_file = sysfs_dir / f"video{index}" / "name"
    try:
        text = name_file.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            return text
    except OSError:
        pass
    return f"Camera {index}"


def list_cameras(
    max_index: int = 8,
    skip_indices: Iterable[int] = (),
    backend: int | None = None,
    sysfs_dir: Path | str | None = None,
) -> list[CameraInfo]:
    """Quét các chỉ số camera khả dụng (mở được và đọc được ít nhất 1 khung hình)."""
    skip_set = set(skip_indices)
    resolved_backend = _default_backend() if backend is None else backend
    sysfs_path = Path(sysfs_dir) if sysfs_dir is not None else DEFAULT_SYSFS_DIR
    cameras: list[CameraInfo] = []

    for index in range(max_index):
        name = _read_camera_name(index, sysfs_path)
        if index in skip_set:
            cameras.append(CameraInfo(index=index, name=name, width=0, height=0, in_use=True))
            continue

        cap = None
        try:
            cap = (
                cv2.VideoCapture(index)
                if resolved_backend is None
                else cv2.VideoCapture(index, resolved_backend)
            )
            if cap is None or not cap.isOpened():
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if (width <= 0 or height <= 0) and hasattr(frame, "shape") and len(frame.shape) >= 2:
                height, width = int(frame.shape[0]), int(frame.shape[1])
            cameras.append(CameraInfo(index=index, name=name, width=width, height=height, in_use=False))
        except Exception:
            continue
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    return cameras


def camera_label(info: CameraInfo) -> str:
    """Tạo nhãn hiển thị cho camera trong giao diện."""
    label = f"{info.index}: {info.name} ({info.width}x{info.height})"
    if info.in_use:
        label += " — đang dùng"
    return label


def load_camera_preference(path: Path | str | None = None) -> int | str | None:
    """Đọc nguồn camera đã lưu từ camera.json; trả None nếu file thiếu hoặc hỏng."""
    target = Path(path) if path is not None else get_app_root() / "camera.json"
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "source" not in data:
            return None
        return normalize_source(data["source"])
    except Exception:
        return None


def save_camera_preference(source: int | str, path: Path | str | None = None) -> Path:
    """Lưu nguồn camera vào camera.json và trả về đường dẫn file đã ghi."""
    normalized = normalize_source(source)
    target = Path(path) if path is not None else get_app_root() / "camera.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps({"source": normalized}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target
