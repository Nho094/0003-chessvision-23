# ChessVision Usage Guide

## Architecture Overview

ChessVision tracks over-the-board chess games from a fixed camera in real time without piece-type classification. Each of the 64 squares is classified into 3 classes (`0 = empty`, `1 = white`, `2 = black`), and piece identities are inferred from `chess.Board` by scoring every legal move against the 64x3 probability matrix.

### Package Layout

- `chessvision/__init__.py` — Public package API exporting `board_warp`, `squares`, `SquareNet`, `decoder` (`MoveDecoder`), `tracker` (`BoardTracker`), `live`, and `analysis`.
- `chessvision/vision.py` — Perspective warp (`board_warp`), 64-square slicing in `chess.SQUARES` order (`squares`), and the lightweight 3-class CNN (`SquareNet`).
- `chessvision/game.py` — Legal-move log-likelihood decoder (`MoveDecoder` / `decoder`) and stability/hand-occlusion detector (`BoardTracker` / `tracker`).
- `chessvision/pipeline.py` — Real-time camera loop (`live`, `LiveSession`) that only re-runs `SquareNet` on changed squares, plus Stockfish PGN analysis (`analysis`).
- `tools/data_and_train.py` — Dataset adapters, square extraction, warp preview, and training CLI (`configs/default.yaml`).
- `experiments/runner.py` — Experiment execution and markdown comparison utilities.

## Usage

### Importing the Public API

```python
import numpy as np
import chess
from chessvision import (
    board_warp,
    squares,
    SquareNet,
    decoder,
    tracker,
    live,
    analysis,
)
```

### Live Camera Loop

```python
corners = np.array([[0, 0], [511, 0], [511, 511], [0, 511]], dtype=np.float32)
model = SquareNet(activation="relu")

results = live(
    source=0,          # camera index, video path, or frame iterable
    corners=corners,
    model=model,
    pgn_path="game.pgn",
)
```

Interactive OpenCV window controls:
- `c` — recalibrate 4 board corners
- `u` — undo last move
- `m` — enter a UCI move manually
- `f` — flip board orientation (180 degrees)
- `r` — reset to a new game
- `s` — save current game to PGN
- `q` — quit

### Post-Game Analysis

Set `STOCKFISH_PATH` to your Stockfish binary (or pass `stockfish_path=...`):

```bash
export STOCKFISH_PATH=/usr/bin/stockfish
```

```python
report = analysis("game.pgn", output_json="analysis.json", depth=12)
```

Each move record includes `ply`, `fen_before`, `move`, `best_move`, `score_before`, `score_after`, `cp_loss`, and `classification` (`good`, `inaccuracy`, `mistake`, `blunder`).

### Environment Variables

- `CHESSRED_DIR` — path to the ChessReD dataset root.
- `CHESS_SQUARES_DIR` — output directory for extracted square memmaps (default: `data/squares`).
- `STOCKFISH_PATH` — path to the Stockfish UCI engine binary.

## Training Note

`scripts/run_train.sh` is **human-managed**. Training jobs are launched manually by a human operator outside automated agent sessions; agents only author code and fast CPU tests.

## Verification with pytest

All tests run on CPU (`tests/conftest.py` sets `CUDA_VISIBLE_DEVICES=""` before importing PyTorch) and use synthetic images or `sample_data/`:

```bash
python -m pytest -q
```
