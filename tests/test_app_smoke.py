"""Smoke test headless/mocked cho chessvision.app không cần màn hình, camera hay mạng."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chess
import cv2
import numpy as np
import pytest

from chessvision import app as app_mod
from chessvision.app_state import AppState, DisplayState, MoveRecord
from chessvision.board_view import PIECE_KEYS
from chessvision.live import LivePipeline
from chessvision.model import build_model


class _FakeVar:
    def __init__(self, master: Any = None, value: Any = None) -> None:
        self.master = master
        self._value = value

    def get(self) -> Any:
        return self._value

    def set(self, value: Any) -> None:
        self._value = value


class _FakePhotoImage:
    def __init__(self, master: Any = None, data: bytes = b"") -> None:
        self.master = master
        self.data = data


class _FakeWidget:
    def __init__(self, master: Any = None, **kwargs: Any) -> None:
        self.master = master
        self.config: dict[str, Any] = dict(kwargs)
        self.bindings: dict[str, Any] = {}
        self.packed: bool = False
        self.pack_kwargs: dict[str, Any] = {}

    def pack(self, **kwargs: Any) -> None:
        self.packed = True
        self.pack_kwargs = dict(kwargs)

    def pack_forget(self) -> None:
        self.packed = False

    def grid(self, **kwargs: Any) -> None:
        pass

    def configure(self, **kwargs: Any) -> None:
        self.config.update(kwargs)

    def bind(self, event: str, handler: Any) -> None:
        self.bindings[event] = handler


class _FakeListbox(_FakeWidget):
    def __init__(self, master: Any = None, **kwargs: Any) -> None:
        super().__init__(master, **kwargs)
        self.items: list[str] = []
        self.item_styles: dict[int, dict[str, Any]] = {}
        self._selection: tuple[int, ...] = ()

    def delete(self, _start: Any, _end: Any = None) -> None:
        self.items.clear()
        self.item_styles.clear()

    def insert(self, _index: Any, text: str) -> None:
        self.items.append(text)

    def itemconfig(self, index: int, **kwargs: Any) -> None:
        self.item_styles[index] = dict(kwargs)

    def curselection(self) -> tuple[int, ...]:
        return self._selection


class _FakeText(_FakeWidget):
    def __init__(self, master: Any = None, **kwargs: Any) -> None:
        super().__init__(master, **kwargs)
        self.content: str = ""

    def delete(self, _start: Any, _end: Any = None) -> None:
        self.content = ""

    def insert(self, _index: Any, text: str) -> None:
        self.content += text

    def see(self, _index: Any) -> None:
        pass


class _FakeRoot(_FakeWidget):
    def __init__(self) -> None:
        super().__init__(None)
        self.window_title: str = ""

    def title(self, value: str) -> None:
        self.window_title = value

    def after(self, _ms: int, _cb: Any) -> str:
        return "after-1"

    def after_cancel(self, _after_id: str) -> None:
        pass


class _FakeTkModule:
    BOTH = "both"
    LEFT = "left"
    TOP = "top"
    X = "x"
    Y = "y"
    END = "end"
    NORMAL = "normal"
    DISABLED = "disabled"
    SUNKEN = "sunken"
    WORD = "word"

    BooleanVar = _FakeVar
    StringVar = _FakeVar
    PhotoImage = _FakePhotoImage
    Label = _FakeWidget
    Listbox = _FakeListbox
    Text = _FakeText


class _FakeCombobox(_FakeWidget):
    def __init__(self, master: Any = None, **kwargs: Any) -> None:
        super().__init__(master, **kwargs)
        self._value: str = ""
        self._index: int = -1

    def current(self, index: int | None = None) -> int:
        if index is None:
            return self._index
        values = list(self.config.get("values") or ())
        self._index = int(index)
        if 0 <= self._index < len(values):
            self._value = str(values[self._index])
        return self._index

    def get(self) -> str:
        return self._value

    def set(self, value: str) -> None:
        self._value = str(value)
        values = list(self.config.get("values") or ())
        self._index = values.index(self._value) if self._value in values else -1


class _FakeTtkModule:
    Frame = _FakeWidget
    LabelFrame = _FakeWidget
    Label = _FakeWidget
    Button = _FakeWidget
    Checkbutton = _FakeWidget
    Entry = _FakeWidget
    Combobox = _FakeCombobox


def _make_app_state(tmp_path: Path) -> AppState:
    model = build_model({"backbone": "small_cnn", "activation": "relu"})
    pipeline = LivePipeline(model=model, calibration=None)
    return AppState(
        pipeline=pipeline,
        games_dir=tmp_path / "games",
        enable_suggestions=False,
    )


def test_build_coach_returns_chess_coach() -> None:
    """build_coach trả về ChessCoach dùng câu mẫu từ dữ liệu Stockfish."""
    coach = app_mod.build_coach([], env={})
    assert "Chưa có dữ liệu" in coach.ask("Tóm tắt ván cờ")


def test_helpers_board_suggestions_and_preview() -> None:
    moves = [
        MoveRecord(ply=1, move_number=1, turn="white", uci="e2e4", san="e4"),
        MoveRecord(ply=2, move_number=1, turn="black", uci="e7e5", san="e5", cp_loss=180, classification="mistake"),
    ]
    board, last_mv = app_mod.board_at_ply(moves, 1)
    assert last_mv == chess.Move.from_uci("e2e4")
    assert board.piece_at(chess.E4) is not None
    assert board.piece_at(chess.E5) is None

    sugg_lines = app_mod.format_suggestions(
        [
            {"move_uci": "g1f3", "san": "Nf3", "cp": 35, "pv_san": ["Nf3", "Nc6", "Bb5"]},
            {"move_uci": "f1c4", "san": "Bc4", "cp": 20, "pv_san": ["Bc4", "Nf6"]},
            {"move_uci": "d2d4", "san": "d4", "cp": 15, "pv_san": ["d4", "exd4"]},
            {"move_uci": "b1c3", "san": "Nc3", "cp": 10, "pv_san": ["Nc3"]},
        ],
        max_items=3,
    )
    assert len(sugg_lines) == 3
    assert "Nf3 (+0.35)" in sugg_lines[0]
    assert "Bb5" in sugg_lines[0]

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    corners = np.array([[10, 10], [300, 10], [300, 220], [10, 220]], dtype=np.float32)
    preview = app_mod.draw_camera_preview(frame, corners=corners, size=(160, 90))
    assert preview.shape == (90, 160, 3)
    assert app_mod.bgr_to_ppm_bytes(preview).startswith(b"P6 160 90 255\n")


def test_app_headless_smoke_and_callbacks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Khởi tạo ChessVisionApp không cần DISPLAY và kiểm tra các callback UI chính."""
    monkeypatch.setattr(app_mod, "tk", _FakeTkModule)
    monkeypatch.setattr(app_mod, "ttk", _FakeTtkModule)

    state = _make_app_state(tmp_path)
    root = _FakeRoot()
    gui = app_mod.ChessVisionApp(
        root=root,  # type: ignore[arg-type]
        app_state=state,
        cap=None,
        calibration_path=tmp_path / "cal.json",
        env={},
        auto_poll=False,
    )

    try:
        # Đủ 7 nút và checkbox gợi ý mặc định bật
        expected_buttons = {
            "Chọn 4 góc",
            "Hoàn tác",
            "Lật bàn",
            "Ván mới",
            "Lưu PGN",
            "Phân tích",
            "Tổng kết ván",
        }
        assert set(gui.buttons.keys()) == expected_buttons
        assert gui.show_suggestions_var.get() is True

        # Thêm 2 nước đi, đánh dấu nước 2 là blunder để kiểm tra tô đỏ & bấm xem lại
        state.push_uci("e2e4")
        state.push_uci("e7e5")
        snap = state.snapshot()
        snap_with_eval = DisplayState(
            fen=snap.fen,
            last_move=snap.last_move,
            status=snap.status,
            moves=[
                snap.moves[0],
                MoveRecord(
                    ply=2,
                    move_number=1,
                    turn="black",
                    uci="e7e5",
                    san="e5",
                    cp_loss=250,
                    classification="blunder",
                ),
            ],
            warning=snap.warning,
            eval_cp=120,
            win_pct=62.0,
            candidates=[
                {"move_uci": "g1f3", "san": "Nf3", "cp": 120, "pv_san": ["Nf3", "Nc6"]},
            ],
        )
        gui.refresh_display(snap_with_eval)
        assert len(gui.moves_listbox.items) == 2
        assert gui.moves_listbox.item_styles[1].get("fg") == "red"
        assert "Nf3 (+1.20)" in gui.suggestions_text.content

        # Bấm chọn nước 1 trong danh sách
        gui.moves_listbox._selection = (0,)
        gui.on_select_move()
        assert gui.selected_ply == 1

        # Tắt gợi ý
        gui.show_suggestions_var.set(False)
        gui.on_toggle_suggestions()
        assert "đang tắt" in gui.suggestions_text.content

        # Lật bàn
        assert gui.flipped is False
        gui.on_flip()
        assert gui.flipped is True

        # Lưu PGN (mock filedialog)
        pgn_out = tmp_path / "saved.pgn"
        monkeypatch.setattr(app_mod.filedialog, "asksaveasfilename", lambda **_kw: str(pgn_out))
        saved = gui.on_save_pgn()
        assert saved == pgn_out
        assert pgn_out.is_file()

        # Tổng kết ván hiển thị vào khung chatbot
        summary = gui.on_summary()
        assert "Tổng số nước (ply): 2" in summary
        assert "Tổng kết ván:" in gui.chat_log.content

        # Hỏi chatbot
        gui.chat_input_var.set("Tóm tắt ván cờ này")
        answer = gui.on_send_chat()
        assert isinstance(answer, str) and len(answer) > 0
        assert "Coach:" in gui.chat_log.content

        # Chọn 4 góc (mock simpledialog)
        monkeypatch.setattr(
            app_mod.simpledialog,
            "askstring",
            lambda *_a, **_kw: "0,0;100,0;100,100;0,100",
        )
        gui.on_calibrate()
        assert state.pipeline.calibration is not None
        assert (tmp_path / "cal.json").is_file()

        # Hoàn tác và ván mới
        gui.on_undo()
        assert len(state.snapshot().moves) == 1
        gui.on_new_game()
        assert len(state.snapshot().moves) == 0
    finally:
        gui.close()


def _write_dummy_pieces(folder: Path) -> None:
    """Tạo 12 ảnh PNG quân cờ tổng hợp để kiểm thử nạp sprite."""
    folder.mkdir(parents=True, exist_ok=True)
    sprite = np.zeros((32, 32, 4), dtype=np.uint8)
    sprite[4:28, 4:28, :3] = (40, 120, 200)
    sprite[4:28, 4:28, 3] = 255
    for key in PIECE_KEYS:
        assert cv2.imwrite(str(folder / f"{key}.png"), sprite)


def test_parse_args_pieces_dir() -> None:
    """--pieces-dir mặc định trỏ tới assets/pieces qua paths.py và hỗ trợ truyền đường dẫn tùy chỉnh."""
    from chessvision.paths import assets_pieces_dir

    args_default = app_mod.parse_args(["--checkpoint", "model.pt"])
    assert args_default.pieces_dir == assets_pieces_dir()
    assert args_default.fen is None

    custom_fen = "4k3/4P3/8/8/8/8/8/4K3 w - - 0 1"
    args_custom = app_mod.parse_args(
        ["--checkpoint", "model.pt", "--pieces-dir", "custom/sprites", "--fen", custom_fen]
    )
    assert args_custom.pieces_dir == Path("custom/sprites")
    assert args_custom.fen == custom_fen


def test_main_passes_fen_to_live_pipeline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """main() truyền --fen vào LivePipeline(start_fen=...)."""
    custom_fen = "4k3/4P3/8/8/8/8/8/4K3 w - - 0 1"
    captured: dict[str, Any] = {}

    class _FakeMainRoot(_FakeRoot):
        def protocol(self, _name: str, _cb: Any) -> None:
            pass

        def mainloop(self) -> None:
            pass

        def destroy(self) -> None:
            pass

    monkeypatch.setattr(app_mod, "tk", _FakeTkModule)
    monkeypatch.setattr(app_mod, "ttk", _FakeTtkModule)
    monkeypatch.setattr(app_mod.tk, "Tk", _FakeMainRoot, raising=False)
    monkeypatch.setattr(
        app_mod,
        "load_model_checkpoint",
        lambda _p: build_model({"backbone": "small_cnn", "activation": "relu"}),
    )
    monkeypatch.setattr(app_mod, "open_camera", lambda _src: (None, []))

    real_pipeline_cls = app_mod.LivePipeline

    def _spy_pipeline(*args: Any, **kwargs: Any) -> LivePipeline:
        captured["start_fen"] = kwargs.get("start_fen")
        return real_pipeline_cls(*args, **kwargs)

    monkeypatch.setattr(app_mod, "LivePipeline", _spy_pipeline)
    app_mod.main(
        [
            "--checkpoint",
            str(tmp_path / "model.pt"),
            "--games-dir",
            str(tmp_path / "games"),
            "--fen",
            custom_fen,
        ]
    )
    assert captured["start_fen"] == custom_fen


def test_chat_move_input_uci_san_and_promotion(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Nhập nước đi UCI/SAN hợp lệ trong khung chat sẽ đẩy nước qua AppState và cập nhật UI."""
    monkeypatch.setattr(app_mod, "tk", _FakeTkModule)
    monkeypatch.setattr(app_mod, "ttk", _FakeTtkModule)

    # Kiểm tra UCI (e2e4), SAN (Nf3), và nhập thành SAN (O-O)
    state = _make_app_state(tmp_path)
    root = _FakeRoot()
    gui = app_mod.ChessVisionApp(
        root=root,  # type: ignore[arg-type]
        app_state=state,
        cap=None,
        calibration_path=tmp_path / "cal.json",
        env={},
        auto_poll=False,
    )
    try:
        gui.chat_input_var.set("  e2e4  ")
        gui.on_send_chat()
        assert [m.uci for m in state.snapshot().moves] == ["e2e4"]
        assert gui.moves_listbox.items == ["1. e4"]
        assert gui.last_state.last_move == "e4"

        state.push_uci("e7e5")
        gui.chat_input_var.set("Nf3")
        gui.on_send_chat()
        assert state.snapshot().moves[-1].uci == "g1f3"
        assert gui.moves_listbox.items[-1] == "2. Nf3"

        state.push_uci("b8c6")
        state.push_uci("f1c4")
        state.push_uci("g8f6")
        gui.chat_input_var.set("O-O")
        gui.on_send_chat()
        assert state.snapshot().moves[-1].uci == "e1g1"
        assert state.snapshot().moves[-1].san == "O-O"
        assert gui.moves_listbox.items[-1] == "4. O-O"
    finally:
        gui.close()

    # Kiểm tra phong cấp UCI (e7e8q) từ thế cờ --fen tùy chỉnh
    promo_fen = "7k/4P3/8/8/8/8/8/4K3 w - - 0 1"
    model = build_model({"backbone": "small_cnn", "activation": "relu"})
    promo_pipeline = LivePipeline(model=model, calibration=None, start_fen=promo_fen)
    promo_state = AppState(
        pipeline=promo_pipeline,
        games_dir=tmp_path / "games_promo",
        enable_suggestions=False,
    )
    promo_gui = app_mod.ChessVisionApp(
        root=_FakeRoot(),  # type: ignore[arg-type]
        app_state=promo_state,
        cap=None,
        calibration_path=tmp_path / "cal_promo.json",
        env={},
        auto_poll=False,
    )
    try:
        promo_gui.chat_input_var.set("e7e8q")
        promo_gui.on_send_chat()
        assert [m.uci for m in promo_state.snapshot().moves] == ["e7e8q"]
        assert promo_gui.moves_listbox.items == ["1. e8=Q+"]
        assert promo_gui.last_state.fen.startswith("4Q2k/")
    finally:
        promo_gui.close()


def test_app_loads_piece_sprites_once_and_passes_to_renderer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """ChessVisionApp nạp sprite 1 lần lúc khởi động và truyền vào render_board_image."""
    monkeypatch.setattr(app_mod, "tk", _FakeTkModule)
    monkeypatch.setattr(app_mod, "ttk", _FakeTtkModule)

    pieces_dir = tmp_path / "pieces"
    _write_dummy_pieces(pieces_dir)

    load_calls: list[tuple[Path, int]] = []
    real_load = app_mod.load_piece_images

    def _spy_load(folder: str | Path, size: int = 512):
        load_calls.append((Path(folder), size))
        return real_load(folder, size=size)

    rendered_piece_images: list[Any] = []
    real_render = app_mod.render_board_image

    def _spy_render(*args: Any, **kwargs: Any):
        rendered_piece_images.append(kwargs.get("piece_images"))
        return real_render(*args, **kwargs)

    monkeypatch.setattr(app_mod, "load_piece_images", _spy_load)
    monkeypatch.setattr(app_mod, "render_board_image", _spy_render)

    state = _make_app_state(tmp_path)
    root = _FakeRoot()
    gui = app_mod.ChessVisionApp(
        root=root,  # type: ignore[arg-type]
        app_state=state,
        cap=None,
        calibration_path=tmp_path / "cal.json",
        pieces_dir=pieces_dir,
        env={},
        auto_poll=False,
    )
    try:
        assert load_calls == [(pieces_dir, app_mod.BOARD_SIZE)]
        assert gui.piece_images is not None
        assert set(gui.piece_images.keys()) == set(PIECE_KEYS)
        assert len(rendered_piece_images) == 1
        assert rendered_piece_images[0] is gui.piece_images
        assert "Thiếu ảnh quân cờ" not in gui.status_var.get()
    finally:
        gui.close()


def test_app_missing_pieces_status_bar_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Khi thiếu ảnh quân cờ, thanh trạng thái hiện cảnh báo 1 dòng và vẫn vẽ bàn cờ fallback."""
    monkeypatch.setattr(app_mod, "tk", _FakeTkModule)
    monkeypatch.setattr(app_mod, "ttk", _FakeTtkModule)

    missing_dir = tmp_path / "missing_pieces"
    state = _make_app_state(tmp_path)
    root = _FakeRoot()
    gui = app_mod.ChessVisionApp(
        root=root,  # type: ignore[arg-type]
        app_state=state,
        cap=None,
        calibration_path=tmp_path / "cal.json",
        pieces_dir=missing_dir,
        env={},
        auto_poll=False,
    )
    try:
        assert gui.piece_images is None
        status_text = gui.status_var.get()
        assert "\n" not in status_text
        assert "Thiếu ảnh quân cờ" in status_text
        assert gui._board_photo is not None
    finally:
        gui.close()


def test_app_real_tk_instantiation_or_skip(tmp_path: Path) -> None:
    """Khởi tạo ChessVisionApp với tk.Tk thật nếu có màn hình, ngược lại skip."""
    import tkinter as real_tk

    try:
        root = real_tk.Tk()
        root.withdraw()
    except real_tk.TclError:
        pytest.skip("No display available for Tkinter GUI instantiation")

    state = _make_app_state(tmp_path)
    gui = app_mod.ChessVisionApp(
        root=root,
        app_state=state,
        cap=None,
        calibration_path=tmp_path / "cal.json",
        pieces_dir=tmp_path / "missing_pieces",
        env={},
        auto_poll=False,
    )
    try:
        assert "Thiếu ảnh quân cờ" in gui.status_var.get()
    finally:
        gui.close()
        root.destroy()


def test_moves_to_report_rows_preserves_stockfish_fields() -> None:
    """moves_to_report_rows truyền đầy đủ best_move, score_before, score_after sang ChessCoach."""
    moves = [
        MoveRecord(
            ply=1,
            move_number=1,
            turn="white",
            uci="e2e4",
            san="e4",
            cp_loss=0,
            classification="good",
            best_move="e2e4",
            score_before=20,
            score_after=20,
        ),
        MoveRecord(
            ply=2,
            move_number=1,
            turn="black",
            uci="f7f6",
            san="f6",
            cp_loss=160,
            classification="mistake",
            best_move="e7e5",
            score_before=-20,
            score_after=-180,
        ),
    ]
    rows = app_mod.moves_to_report_rows(moves)
    assert rows[1]["best_move"] == "e7e5"
    assert rows[1]["score_before"] == -20
    assert rows[1]["score_after"] == -180

    coach = app_mod.ChessCoach(rows)
    ans = coach.ask("Nước 1 Đen nên đi gì tốt hơn?")
    assert "e5" in ans
    assert "160" in ans


def test_switch_camera_success_and_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """switch_camera đổi cap mới, xóa calibration và ghi camera.json khi thành công; giữ cap cũ khi lỗi."""
    import json
    from chessvision.board_warp import BoardCalibration

    monkeypatch.setattr(app_mod, "tk", _FakeTkModule)
    monkeypatch.setattr(app_mod, "ttk", _FakeTtkModule)
    monkeypatch.setattr("chessvision.camera_utils.get_app_root", lambda: tmp_path)

    class _FakeCap:
        def __init__(self, name: str) -> None:
            self.name = name
            self.released = False

        def release(self) -> None:
            self.released = True

    old_cap = _FakeCap("old")
    new_cap = _FakeCap("new")

    state = _make_app_state(tmp_path)
    state.pipeline.calibration = BoardCalibration(
        corners=np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)
    )
    gui = app_mod.ChessVisionApp(
        root=_FakeRoot(),  # type: ignore[arg-type]
        app_state=state,
        cap=old_cap,
        calibration_path=tmp_path / "cal.json",
        env={},
        auto_poll=False,
        camera_source=0,
    )
    try:
        assert isinstance(gui.camera_combo, _FakeCombobox)

        monkeypatch.setattr(app_mod, "open_camera", lambda src: (new_cap, []))
        assert gui.switch_camera(2) is True
        assert gui.cap is new_cap
        assert gui.camera_source == 2
        assert old_cap.released is True
        assert state.pipeline.calibration is None
        assert state.pipeline.status == "no_calibration"
        pref_file = tmp_path / "camera.json"
        assert pref_file.is_file()
        assert json.loads(pref_file.read_text(encoding="utf-8")) == {"source": 2}

        def _fail_open(_src: Any) -> Any:
            raise app_mod.CameraError("camera busy")

        monkeypatch.setattr(app_mod, "open_camera", _fail_open)
        assert gui.switch_camera(9) is False
        assert gui.cap is new_cap
        assert new_cap.released is False
        assert "Không mở được camera" in gui.status_var.get()
    finally:
        gui.close()


def test_main_does_not_crash_when_open_camera_raises(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """main() không sập khi open_camera ném CameraError; đặt cap=None và hiện cảnh báo."""
    created_apps: list[app_mod.ChessVisionApp] = []

    class _FakeMainRoot(_FakeRoot):
        def protocol(self, _name: str, _cb: Any) -> None:
            pass

        def mainloop(self) -> None:
            pass

        def destroy(self) -> None:
            pass

    monkeypatch.setattr(app_mod, "tk", _FakeTkModule)
    monkeypatch.setattr(app_mod, "ttk", _FakeTtkModule)
    monkeypatch.setattr(app_mod.tk, "Tk", _FakeMainRoot, raising=False)
    monkeypatch.setattr(
        app_mod,
        "load_model_checkpoint",
        lambda _p: build_model({"backbone": "small_cnn", "activation": "relu"}),
    )
    monkeypatch.setattr(app_mod, "load_camera_preference", lambda: None)

    def _raise_camera_error(_src: Any) -> Any:
        raise app_mod.CameraError("no camera device")

    monkeypatch.setattr(app_mod, "open_camera", _raise_camera_error)

    real_app_cls = app_mod.ChessVisionApp

    def _spy_app(*args: Any, **kwargs: Any) -> app_mod.ChessVisionApp:
        kwargs["auto_poll"] = False
        inst = real_app_cls(*args, **kwargs)
        created_apps.append(inst)
        return inst

    monkeypatch.setattr(app_mod, "ChessVisionApp", _spy_app)
    app_mod.main(
        [
            "--checkpoint",
            str(tmp_path / "model.pt"),
            "--games-dir",
            str(tmp_path / "games"),
        ]
    )
    assert len(created_apps) == 1
    assert created_apps[0].cap is None
    assert "Không mở được camera" in created_apps[0].status_var.get()


def test_promo_frame_visibility_and_removed_resync_button(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """promo_frame ẩn mặc định, chỉ hiện sau nước phong cấp, ẩn sau bấm nút/nước kế/Hoàn tác; bỏ nút Đồng bộ lại."""
    monkeypatch.setattr(app_mod, "tk", _FakeTkModule)
    monkeypatch.setattr(app_mod, "ttk", _FakeTtkModule)

    promo_fen = "7k/4P3/8/8/8/8/8/4K3 w - - 0 1"
    model = build_model({"backbone": "small_cnn", "activation": "relu"})
    pipeline = LivePipeline(model=model, calibration=None, start_fen=promo_fen)
    state = AppState(
        pipeline=pipeline,
        games_dir=tmp_path / "games_promo_ui",
        enable_suggestions=False,
    )
    gui = app_mod.ChessVisionApp(
        root=_FakeRoot(),  # type: ignore[arg-type]
        app_state=state,
        cap=None,
        calibration_path=tmp_path / "cal.json",
        env={},
        auto_poll=False,
    )
    try:
        # Không còn nút "Đồng bộ lại" và không còn on_resync
        assert "Đồng bộ lại" not in gui.extra_buttons
        assert not hasattr(gui, "on_resync")

        # Lúc khởi tạo promo_frame không hiện
        assert gui.promo_frame.packed is False

        # Hiện sau nước phong cấp, đặt ngay trước _status_bar
        state.push_uci("e7e8q")
        gui.refresh_display(state.snapshot())
        assert gui.promo_frame.packed is True
        assert gui.promo_frame.pack_kwargs.get("before") is gui._status_bar

        # Ẩn sau khi bấm nút chọn quân phong cấp
        gui.promo_buttons[chess.KNIGHT].config["command"]()
        assert gui.promo_frame.packed is False

        # Hoàn tác rồi phong cấp lại -> hiện lại, sau đó đi nước kế tiếp -> ẩn
        gui.on_undo()
        assert gui.promo_frame.packed is False
        state.push_uci("e7e8q")
        gui.refresh_display(state.snapshot())
        assert gui.promo_frame.packed is True

        state.push_uci("h8g7")
        gui.refresh_display(state.snapshot())
        assert gui.promo_frame.packed is False

        # Hoàn tác nước Đen -> nước cuối lại là phong cấp -> hiện; Hoàn tác nước phong cấp -> ẩn
        gui.on_undo()
        assert gui.promo_frame.packed is True
        gui.on_undo()
        assert gui.promo_frame.packed is False

        # Thanh trạng thái hiển thị notice tự đồng bộ
        snap = state.snapshot()
        snap_notice = DisplayState(
            fen=snap.fen,
            last_move=snap.last_move,
            status=snap.status,
            moves=snap.moves,
            warning=snap.warning,
            eval_cp=snap.eval_cp,
            win_pct=snap.win_pct,
            candidates=snap.candidates,
            notice="Đã tự đồng bộ: lùi 1 nước, đi Nf3",
        )
        gui.refresh_display(snap_notice)
        assert "Đã tự đồng bộ: lùi 1 nước, đi Nf3" in gui.status_var.get()
    finally:
        gui.close()
