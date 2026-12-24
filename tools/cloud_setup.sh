#!/usr/bin/env bash
# Claude Code 雲端 session（Linux）的安裝。Windows 的使用者請用 setup.bat，不要跑這個。
#   bash tools/cloud_setup.sh          # 裝套件（約 1 分鐘；裝過就跳過）
#   bash tools/cloud_setup.sh models   # 另外下載骨架模型（約 360 MB，環境要允許 download.openmmlab.com）
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${DDR_VENV:-$HOME/.venvs/ddr}"
STAMP="$VENV/.ddr-setup"
WANT="$(cat requirements.txt tools/cloud_setup.sh | sha256sum | cut -d' ' -f1)"

if [ "$(cat "$STAMP" 2>/dev/null || true)" != "$WANT" ]; then
  PY=""
  for c in python3.12 python3.13 python3.11 python3; do
    if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 13))'; then PY="$c"; break; fi
  done
  # 雲端沒有螢幕：opencv 換成同版本的 headless，不需要 libGL
  REQ="$(mktemp)"; trap 'rm -f "$REQ"' EXIT      # 中途失敗也會清掉
  sed 's/^opencv-contrib-python==/opencv-contrib-python-headless==/' requirements.txt > "$REQ"
  if command -v uv >/dev/null; then
    uv venv -q --clear --python "${PY:-3.12}" "$VENV"
    uv pip install -q --python "$VENV/bin/python" -r "$REQ"
    uv pip install -q --python "$VENV/bin/python" --no-deps rtmlib==0.0.16
  elif [ -n "$PY" ]; then
    "$PY" -m venv --clear "$VENV"
    "$VENV/bin/python" -m pip install -q --disable-pip-version-check -r "$REQ"
    "$VENV/bin/python" -m pip install -q --disable-pip-version-check --no-deps rtmlib==0.0.16
  else
    echo "需要 Python 3.11〜3.13 或 uv" >&2; exit 1
  fi
  echo "$WANT" > "$STAMP"
fi

if [ "${1:-}" = "models" ]; then "$VENV/bin/python" -m ddrpose.pose --download-models; fi
echo "OK  $VENV/bin/python"
