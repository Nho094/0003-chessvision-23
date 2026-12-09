# ChessReD Annotation Format (`annotations.json`)

## Top-Level Structure
Root is a JSON `object` with 5 keys:
- `info`: metadata (`description`, `version`, `year`, `date_created`, `author`).
- `images`: list of **10,800** image objects.
- `annotations`: object with two lists: `pieces` and `corners` (**2,078** items).
- `categories`: list of **13** category objects (`id` `0`–`12`).
- `splits`: object containing `train` (`6,479` `image_ids`), `val` (`2,192` `image_ids`), `test` (`2,129` `image_ids`), and `chessred2k` (`train`, `val`, `test`).

## Key Mappings
- **Image path:** `images[i]["path"]` (relative to `/KINGSTON/Datasets/ChessReD/`, e.g. `images/0/G000_IMG000.jpg`); also has `file_name` and `id`.
- **Game ID:** `images[i]["game_id"]` (integer, e.g. `0`).
- **FEN:** Not stored as a raw FEN string key in `annotations.json`; board state per square is derived from `annotations["pieces"]` using `image_id`, `chessboard_position` (e.g. `"a8"`), and `category_id` (mapped via `categories`).
- **Four board corners:** `annotations["corners"][m]["corners"]`, an object with keys:
  - `top_left`: `[x, y]`
  - `top_right`: `[x, y]`
  - `bottom_right`: `[x, y]`
  - `bottom_left`: `[x, y]`
  Linked to an image via `annotations["corners"][m]["image_id"] == images[i]["id"]`.

## Linking Rules
1. `images[i]["id"]` links an image to `annotations["pieces"][*]["image_id"]` and `annotations["corners"][*]["image_id"]`.
2. `annotations["pieces"][j]["category_id"]` links to `categories[*]["id"]` (`0` = `white-pawn` ... `11` = `black-king`, `12` = `empty`).
3. Group images by `images[i]["game_id"]` before splitting into train/val/test so no single `game_id` spans multiple splits.
