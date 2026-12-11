#!/usr/bin/env bash
# Huấn luyện chessvision. Từ chối chạy nếu agent đang hoạt động để không đốt token song song.
# Dùng: bash scripts/run_train.sh configs/member_a.yaml
set -euo pipefail

# Bỏ qua tiến trình nền "agy --hub" (chỉ chờ, không chạy task)
if pgrep -af '(^|/)agy( |$)' | grep -v -e '--hub' >/dev/null || pgrep -f 'python[0-9.]* .*main\.py' >/dev/null; then
  echo "DỪNG: agent (agy hoặc main.py) đang chạy. Đóng agent rồi mới huấn luyện." >&2
  exit 1
fi

: "${CHESS_SQUARES_DIR:?Hãy export CHESS_SQUARES_DIR trước}"
CONFIG="${1:?Cần đường dẫn file config yaml}"

python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA không sẵn sàng (torch.cuda.is_available() = False)"
print("GPU:", torch.cuda.get_device_name(0))
PY

python -m chessvision.train --config "$CONFIG"