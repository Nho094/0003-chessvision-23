from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from chessvision.game import BoardTracker, MoveDecoder
from chessvision.pipeline import AnalysisThresholds, LiveSession, analysis, classify_cp_loss, live


# --- Mock chess board / move / game (chạy không cần cài python-chess) ---

@dataclass(frozen=True)
class MockPiece:
    color: bool  # True=trắng, False=đen


@dataclass(frozen=True)
class MockMove:
    from_sq: int
    to_sq: int
    promotion: int | None = None

    def uci(self) -> str:
        f_file = chr(ord("a") + (self.from_sq % 8))
        f_rank = str((self.from_sq // 8) + 1)
        t_file = chr(ord("a") + (self.to_sq % 8))
        t_rank = str((self.to_sq // 8) + 1)
        return f"{f_file}{f_rank}{t_file}{t_rank}"


def _sq(name: str) -> int:
    return (int(name[1]) - 1) * 8 + (ord(name[0]) - ord("a"))


class MockBoard:
    """Bàn cờ tối giản cho unit test pipeline."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._pieces: dict[int, MockPiece] = {}
        for sq in range(16):
            self._pieces[sq] = MockPiece(True)
        for sq in range(48, 64):
            self._pieces[sq] = MockPiece(False)
        self.turn: bool = True
        self.move_stack: list[MockMove] = []
        self._history: list[tuple[MockMove, MockPiece | None]] = []

    def piece_at(self, sq: int) -> MockPiece | None:
        return self._pieces.get(sq)

    @property
    def legal_moves(self) -> list[MockMove]:
        if self.turn:
            return [MockMove(_sq("e2"), _sq("e4")), MockMove(_sq("d2"), _sq("d4"))]
        return [MockMove(_sq("e7"), _sq("e5")), MockMove(_sq("c7"), _sq("c5"))]

    def parse_uci(self, uci: str) -> MockMove:
        if len(uci) != 4:
            raise ValueError(f"Invalid UCI: {uci}")
        return MockMove(_sq(uci[:2]), _sq(uci[2:]))

    def push(self, move: MockMove) -> None:
        captured = self._pieces.get(move.to_sq)
        piece = self._pieces.pop(move.from_sq)
        self._pieces[move.to_sq] = piece
        self.move_stack.append(move)
        self._history.append((move, captured))
        self.turn = not self.turn

    def pop(self) -> MockMove:
        move, captured = self._history.pop()
        self.move_stack.pop()
        piece = self._pieces.pop(move.to_sq)
        self._pieces[move.from_sq] = piece
        if captured is not None:
            self._pieces[move.to_sq] = captured
        self.turn = not self.turn
        return move

    def fen(self) -> str:
        moves = ",".join(m.uci() for m in self.move_stack) or "start"
        side = "w" if self.turn else "b"
        return f"mock:{moves} {side}"


def _render_board(board: MockBoard, size: int = 128) -> np.ndarray:
    """Vẽ ảnh bàn cờ tổng hợp theo màu ô: trống=120, trắng=235, đen=25."""
    img = np.full((size, size, 3), 120, dtype=np.uint8)
    cell = size // 8
    for sq in range(64):
        piece = board.piece_at(sq)
        if piece is None:
            continue
        rank, file_idx = divmod(sq, 8)
        row = 7 - rank
        val = 235 if piece.color else 25
        img[row * cell : (row + 1) * cell, file_idx * cell : (file_idx + 1) * cell] = val
    return img


class ColorSquareNet(torch.nn.Module):
    """Mô hình giả dựa vào độ sáng trung bình của ô để phân loại 3 lớp chắc chắn."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_val = x.mean(dim=(1, 2, 3))
        logits = torch.zeros((x.shape[0], 3), dtype=torch.float32)
        for i, v in enumerate(mean_val):
            if v > 0.7:
                logits[i] = torch.tensor([-5.0, 5.0, -5.0])  # trắng
            elif v < 0.25:
                logits[i] = torch.tensor([-5.0, -5.0, 5.0])  # đen
            else:
                logits[i] = torch.tensor([5.0, -5.0, -5.0])  # trống
        return logits


class MockCapture:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = list(frames)
        self._idx = 0
        self.released = False

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._idx >= len(self._frames):
            return False, None
        frame = self._frames[self._idx]
        self._idx += 1
        return True, frame

    def release(self) -> None:
        self.released = True


def test_live_session_tracks_move_and_reuses_unchanged_squares() -> None:
    board = MockBoard()
    corners = np.array([[0, 0], [127, 0], [127, 127], [0, 127]], dtype=np.float32)
    session = LiveSession(
        model=ColorSquareNet(),
        corners=corners,
        board=board,
        tracker=BoardTracker(stable_frames=2, motion_threshold=2.0, square_diff_threshold=15.0),
        decoder=MoveDecoder(margin_threshold=1.0),
        warp_size=128,
        margin=0.0,
        tile_size=16,
    )

    start_frame = _render_board(board, size=128)
    r1 = session.process_frame(start_frame)
    r2 = session.process_frame(start_frame)
    assert r1.status == "moving"
    assert r2.status == "no_change"
    assert session.inferred_squares == 64

    # Khung có tay che toàn bộ bàn -> status = hand, không chạy model
    hand_frame = np.full_like(start_frame, 180)
    r_hand = session.process_frame(hand_frame)
    assert r_hand.status == "hand"
    assert session.inferred_squares == 64

    # Tạo ảnh sau nước e2e4 (chỉ 2 ô đổi: e2 và e4)
    next_board = MockBoard()
    next_board.push(MockMove(_sq("e2"), _sq("e4")))
    after_e4 = _render_board(next_board, size=128)

    r3 = session.process_frame(after_e4)
    r4 = session.process_frame(after_e4)
    r5 = session.process_frame(after_e4)
    assert r3.status == "moving"
    assert r4.status == "moving"
    assert r5.status == "ok"
    assert r5.move_uci == "e2e4"
    assert len(board.move_stack) == 1
    assert session.inferred_squares == 66  # 64 ban đầu + chỉ 2 ô thay đổi


def test_live_loop_with_mock_capture_and_keys(tmp_path: Path) -> None:
    board = MockBoard()
    corners = np.array([[0, 0], [127, 0], [127, 127], [0, 127]], dtype=np.float32)
    start_frame = _render_board(board, size=128)
    cap = MockCapture([start_frame, start_frame, start_frame, start_frame])
    pgn_file = tmp_path / "out.pgn"

    # Phím: nhập nước tay 'm' -> lưu 's' -> thoát 'q'
    keys = iter([ord("m"), ord("s"), ord("q")])
    results = live(
        cap,
        corners=corners,
        model=ColorSquareNet(),
        board=board,
        tracker=BoardTracker(stable_frames=1),
        display=False,
        pgn_path=pgn_file,
        key_source=lambda: next(keys, -1),
        uci_provider=lambda: "e2e4",
    )

    assert len(results) == 3
    assert cap.released is True
    assert [m.uci() for m in board.move_stack] == ["e2e4"]
    assert pgn_file.is_file()
    assert "e2e4" in pgn_file.read_text(encoding="utf-8")


def test_live_session_undo_flip_reset() -> None:
    board = MockBoard()
    corners = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32)
    session = LiveSession(model=ColorSquareNet(), corners=corners, board=board)

    assert session.push_uci("e2e4") is True
    assert session.undo() is True
    assert len(board.move_stack) == 0

    session.flip_board()
    assert np.array_equal(session.corners, np.array([[10, 10], [0, 10], [0, 0], [10, 0]], dtype=np.float32))

    assert session.push_uci("d2d4") is True
    session.reset_game()
    assert len(board.move_stack) == 0


# --- Mock Stockfish engine & PGN game ---

class MockPovScore:
    def __init__(self, white_cp: int) -> None:
        self._white_cp = white_cp

    def pov(self, color: bool) -> Any:
        val = self._white_cp if color else -self._white_cp

        class _Score:
            def score(self, mate_score: int = 10000) -> int:
                return val

        return _Score()


class MockGame:
    def __init__(self, moves: list[MockMove]) -> None:
        self._moves = moves

    def board(self) -> MockBoard:
        return MockBoard()

    def mainline_moves(self) -> list[MockMove]:
        return list(self._moves)


class MockStockfish:
    """Trả về chuỗi đánh giá định sẵn cho từng lần gọi analyse()."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self._idx = 0

    def analyse(self, board: Any, limit: Any) -> dict[str, Any]:
        resp = self._responses[self._idx]
        self._idx += 1
        return resp


def test_analysis_exports_json_and_classifies_moves(tmp_path: Path) -> None:
    moves = [
        MockMove(_sq("e2"), _sq("e4")),  # Trắng: good (cp_loss = 10)
        MockMove(_sq("e7"), _sq("e5")),  # Đen: inaccuracy (cp_loss = 60)
        MockMove(_sq("d2"), _sq("d4")),  # Trắng: mistake (cp_loss = 120)
        MockMove(_sq("c7"), _sq("c5")),  # Đen: blunder (cp_loss = 250)
    ]
    # Điểm theo góc nhìn Trắng (white_cp):
    # Ply 1 (W): before +20, after +10 -> loss 10 (good)
    # Ply 2 (B): before +10 (B=-10), after +70 (B=-70) -> loss 60 (inaccuracy)
    # Ply 3 (W): before +70, after -50 -> loss 120 (mistake)
    # Ply 4 (B): before -50 (B=+50), after +200 (B=-200) -> loss 250 (blunder)
    engine = MockStockfish(
        [
            {"score": MockPovScore(20), "pv": [MockMove(_sq("e2"), _sq("e4"))]},
            {"score": MockPovScore(10), "pv": []},
            {"score": MockPovScore(10), "pv": [MockMove(_sq("c7"), _sq("c5"))]},
            {"score": MockPovScore(70), "pv": []},
            {"score": MockPovScore(70), "pv": [MockMove(_sq("d2"), _sq("d4"))]},
            {"score": MockPovScore(-50), "pv": []},
            {"score": MockPovScore(-50), "pv": [MockMove(_sq("e7"), _sq("e5"))]},
            {"score": MockPovScore(200), "pv": []},
        ]
    )

    out_json = tmp_path / "report.json"
    records = analysis(MockGame(moves), output_json=out_json, engine=engine)

    assert len(records) == 4
    assert [r["classification"] for r in records] == ["good", "inaccuracy", "mistake", "blunder"]
    assert [r["cp_loss"] for r in records] == [10, 60, 120, 250]
    assert records[0]["move"] == "e2e4"
    assert records[0]["best_move"] == "e2e4"
    assert records[1]["best_move"] == "c7c5"

    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded == records


def test_classify_cp_loss_custom_thresholds() -> None:
    t = AnalysisThresholds(inaccuracy=30, mistake=80, blunder=150)
    assert classify_cp_loss(29, t) == "good"
    assert classify_cp_loss(30, t) == "inaccuracy"
    assert classify_cp_loss(80, t) == "mistake"
    assert classify_cp_loss(150, t) == "blunder"
