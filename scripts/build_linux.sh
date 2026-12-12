#!/usr/bin/env bash
# Biên dịch file thực thi Linux native ./ChessVision bằng Meson và cài shortcut vào menu ứng dụng.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

meson setup build --wipe 2>/dev/null || meson setup build
meson compile -C build
cp -f build/ChessVision "$ROOT_DIR/ChessVision"
chmod +x "$ROOT_DIR/ChessVision"

DESKTOP_CONTENT="[Desktop Entry]
Type=Application
Version=1.0
Name=ChessVision
GenericName=Nhận diện & Phân tích Bàn cờ thật
Comment=Theo dõi bàn cờ vua thật qua camera với OpenCV, SquareNet, Stockfish và Llama 3.2
Path=${ROOT_DIR}
Exec=${ROOT_DIR}/ChessVision
Icon=${ROOT_DIR}/assets/pieces/wK.png
Terminal=false
Categories=Game;BoardGame;Science;
StartupNotify=true
"

printf "%s" "$DESKTOP_CONTENT" > "$ROOT_DIR/ChessVision.desktop"
chmod +x "$ROOT_DIR/ChessVision.desktop"

if mkdir -p "${HOME}/.local/share/applications" 2>/dev/null; then
  printf "%s" "$DESKTOP_CONTENT" > "${HOME}/.local/share/applications/chessvision.desktop"
  echo "Đã cài menu ứng dụng: ${HOME}/.local/share/applications/chessvision.desktop"
fi

echo "Đã tạo file chạy Linux native: ${ROOT_DIR}/ChessVision"
