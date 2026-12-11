"""Kiểm thử API công khai của gói chessvision và đảm bảo các module cũ đã bị xóa."""

from __future__ import annotations

import importlib
import importlib.util

import pytest

import chessvision


def test_all_exported_symbols_are_importable() -> None:
    """Mọi biểu tượng trong chessvision.__all__ đều có thể truy cập từ gói."""
    assert chessvision.__all__
    for symbol in chessvision.__all__:
        assert hasattr(chessvision, symbol), f"Thiếu biểu tượng {symbol} trong chessvision"
        assert getattr(chessvision, symbol) is not None


@pytest.mark.parametrize(
    "module_name",
    [
        "chessvision.game",
        "chessvision.pipeline",
        "chessvision.vision",
    ],
)
def test_legacy_modules_do_not_exist(module_name: str) -> None:
    """Các module cũ đã gỡ bỏ không được tồn tại hoặc import được."""
    assert importlib.util.find_spec(module_name) is None
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module_name)
