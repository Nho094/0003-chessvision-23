"""Kiểm thử đơn vị cho chessvision.camera_utils (không dùng camera thật)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from chessvision.camera_utils import (
    CameraInfo,
    camera_label,
    list_cameras,
    load_camera_preference,
    normalize_source,
    save_camera_preference,
)


class _FakeCapture:
    """VideoCapture giả lập theo cấu hình từng chỉ số."""

    def __init__(
        self,
        opened: bool,
        read_ok: bool,
        width: int = 640,
        height: int = 480,
    ) -> None:
        self._opened = opened
        self._read_ok = read_ok
        self._width = width
        self._height = height
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._read_ok:
            return False, None
        return True, np.zeros((self._height, self._width, 3), dtype=np.uint8)

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._width)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._height)
        return 0.0

    def release(self) -> None:
        self.released = True


def test_list_cameras_filters_unreadable_and_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    specs = {
        0: _FakeCapture(opened=True, read_ok=True, width=1280, height=720),
        1: _FakeCapture(opened=True, read_ok=False),
        2: _FakeCapture(opened=False, read_ok=False),
        3: _FakeCapture(opened=True, read_ok=True, width=640, height=480),
    }

    def fake_video_capture(index: int, *_args: object) -> _FakeCapture:
        return specs[index]

    monkeypatch.setattr(cv2, "VideoCapture", fake_video_capture)

    cameras = list_cameras(max_index=4, sysfs_dir=tmp_path)
    assert [cam.index for cam in cameras] == [0, 3]
    assert cameras[0] == CameraInfo(index=0, name="Camera 0", width=1280, height=720, in_use=False)
    assert cameras[1] == CameraInfo(index=3, name="Camera 3", width=640, height=480, in_use=False)
    assert all(cap.released for cap in specs.values())


def test_list_cameras_skip_indices_does_not_open(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    called_indices: list[int] = []

    def fake_video_capture(index: int, *_args: object) -> _FakeCapture:
        called_indices.append(index)
        return _FakeCapture(opened=False, read_ok=False)

    monkeypatch.setattr(cv2, "VideoCapture", fake_video_capture)

    cameras = list_cameras(max_index=3, skip_indices=(1,), sysfs_dir=tmp_path)
    assert 1 not in called_indices
    assert cameras == [CameraInfo(index=1, name="Camera 1", width=0, height=0, in_use=True)]


def test_list_cameras_reads_sysfs_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video0 = tmp_path / "video0"
    video0.mkdir()
    (video0 / "name").write_text("USB HD Webcam\n", encoding="utf-8")

    def fake_video_capture(index: int, *_args: object) -> _FakeCapture:
        return _FakeCapture(opened=True, read_ok=True)

    monkeypatch.setattr(cv2, "VideoCapture", fake_video_capture)

    cameras = list_cameras(max_index=2, sysfs_dir=tmp_path)
    assert [cam.name for cam in cameras] == ["USB HD Webcam", "Camera 1"]


def test_camera_label_formatting() -> None:
    idle = CameraInfo(index=0, name="Webcam", width=1280, height=720, in_use=False)
    busy = CameraInfo(index=2, name="DroidCam", width=640, height=480, in_use=True)
    assert camera_label(idle) == "0: Webcam (1280x720)"
    assert camera_label(busy) == "2: DroidCam (640x480) — đang dùng"


def test_normalize_source() -> None:
    assert normalize_source("0") == 0
    assert normalize_source("  12 ") == 12
    assert normalize_source(3) == 3
    assert normalize_source(" rtsp://192.168.1.5:554/stream ") == "rtsp://192.168.1.5:554/stream"
    assert normalize_source("/tmp/video.mp4") == "/tmp/video.mp4"

    with pytest.raises(ValueError):
        normalize_source("")
    with pytest.raises(ValueError):
        normalize_source("   ")
    with pytest.raises(ValueError):
        normalize_source(-1)
    with pytest.raises(ValueError):
        normalize_source(True)


def test_camera_preference_roundtrip_and_corrupt(tmp_path: Path) -> None:
    pref_path = tmp_path / "camera.json"
    assert load_camera_preference(pref_path) is None

    saved = save_camera_preference("2", pref_path)
    assert saved == pref_path
    assert load_camera_preference(pref_path) == 2

    save_camera_preference("http://192.168.1.2:4747/video", pref_path)
    assert load_camera_preference(pref_path) == "http://192.168.1.2:4747/video"

    pref_path.write_text("{not valid json", encoding="utf-8")
    assert load_camera_preference(pref_path) is None

    pref_path.write_text('{"other": 1}', encoding="utf-8")
    assert load_camera_preference(pref_path) is None
