import numpy as np
import pytest
import torch

from chessvision.vision import SquareNet, board_warp, squares


def test_board_warp_maps_corners_to_512x512() -> None:
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    # Vẽ vùng bàn cờ hình chữ nhật có 4 góc màu khác nhau
    img[100:300, 150:400] = (200, 10, 10)   # trên-trái
    img[100:300, 400:650] = (10, 200, 10)   # trên-phải
    img[300:500, 400:650] = (10, 10, 200)   # dưới-phải
    img[300:500, 150:400] = (200, 200, 10)  # dưới-trái

    corners = np.array([[150, 100], [649, 100], [649, 499], [150, 499]], dtype=np.float32)
    warped = board_warp(img, corners)

    assert warped.shape == (512, 512, 3)
    assert warped.dtype == np.uint8
    assert tuple(warped[32, 32]) == (200, 10, 10)
    assert tuple(warped[32, 480]) == (10, 200, 10)
    assert tuple(warped[480, 480]) == (10, 10, 200)
    assert tuple(warped[480, 32]) == (200, 200, 10)


def test_board_warp_rejects_bad_corners() -> None:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="corners"):
        board_warp(img, np.zeros((3, 2), dtype=np.float32))


def test_squares_shape_and_chess_order() -> None:
    board = np.zeros((512, 512, 3), dtype=np.uint8)
    # Tô màu riêng cho 4 ô góc: a1 (dưới-trái), h1 (dưới-phải), a8 (trên-trái), h8 (trên-phải)
    board[448:512, 0:64] = (255, 0, 0)      # a1 = index 0
    board[448:512, 448:512] = (0, 255, 0)   # h1 = index 7
    board[0:64, 0:64] = (0, 0, 255)         # a8 = index 56
    board[0:64, 448:512] = (255, 255, 0)    # h8 = index 63

    tiles = squares(board)
    assert tiles.shape == (64, 3, 64, 64)
    assert tiles.dtype == np.float32
    assert np.allclose(tiles[0].mean(axis=(1, 2)), [1.0, 0.0, 0.0])
    assert np.allclose(tiles[7].mean(axis=(1, 2)), [0.0, 1.0, 0.0])
    assert np.allclose(tiles[56].mean(axis=(1, 2)), [0.0, 0.0, 1.0])
    assert np.allclose(tiles[63].mean(axis=(1, 2)), [1.0, 1.0, 0.0])


def test_squares_with_margin_and_extra_top() -> None:
    board = np.full((512, 512, 3), 128, dtype=np.uint8)
    tiles = squares(board, margin=0.2, extra_top=0.1)
    assert tiles.shape == (64, 3, 64, 64)
    assert np.allclose(tiles, 128.0 / 255.0, atol=1e-2)


@pytest.mark.parametrize("activation", ["relu", "gelu", "silu", "leaky_relu", "mish"])
def test_squarenet_cpu_forward(activation: str) -> None:
    torch.manual_seed(0)
    model = SquareNet(activation=activation).eval()
    x = torch.rand(64, 3, 64, 64, dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (64, 3)
    assert torch.isfinite(logits).all()
    probs = torch.softmax(logits, dim=-1)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(64), atol=1e-5)


def test_squarenet_rejects_unknown_activation() -> None:
    with pytest.raises(ValueError, match="Unknown activation"):
        SquareNet(activation="tanh")


def test_cv2_paths_called_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    import chessvision.vision as vision

    calls: list[str] = []

    class FakeCV2:
        INTER_LINEAR = 1

        @staticmethod
        def getPerspectiveTransform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
            calls.append("getPerspectiveTransform")
            assert src.shape == (4, 2) and dst.shape == (4, 2)
            return np.eye(3, dtype=np.float32)

        @staticmethod
        def warpPerspective(image: np.ndarray, matrix: np.ndarray, dsize: tuple[int, int]) -> np.ndarray:
            calls.append("warpPerspective")
            assert matrix.shape == (3, 3)
            return np.zeros((dsize[1], dsize[0], 3), dtype=image.dtype)

        @staticmethod
        def resize(tile: np.ndarray, dsize: tuple[int, int], interpolation: int) -> np.ndarray:
            calls.append("resize")
            assert interpolation == FakeCV2.INTER_LINEAR
            return np.full((dsize[1], dsize[0], 3), 64, dtype=tile.dtype)

    monkeypatch.setattr(vision, "cv2", FakeCV2)

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    corners = np.array([[0, 0], [99, 0], [99, 99], [0, 99]], dtype=np.float32)
    warped = board_warp(img, corners, size=512)
    assert warped.shape == (512, 512, 3)

    tiles = squares(warped, margin=0.2)
    assert tiles.shape == (64, 3, 64, 64)
    assert calls[:2] == ["getPerspectiveTransform", "warpPerspective"]
    assert "resize" in calls
