#!/bin/bash
# 腳別 Viterbi 權重掃描：只跑兩台鏡頭那組，比一致率
cd "$(dirname "$0")/../.."
PY="$LOCALAPPDATA/ddr-pose/venv/Scripts/python.exe"
"$PY" -X utf8 experiments/v2/harness.py snap sw > /dev/null
while read -r name cfg; do
  [ -z "$name" ] && continue
  DDR_ASSIGN="$cfg" "$PY" -X utf8 experiments/v2/harness.py snap "sw_$name" > /dev/null
  DDR_ASSIGN="$cfg" "$PY" -X utf8 experiments/v2/harness.py run "sw_$name" 2026-10-10_DDR_41m26-43m36 2026-10-10_SpanishSnowyDance_footcam > /dev/null
  echo "$name $cfg $("$PY" -X utf8 experiments/v2/eval_lr.py "sw_$name" | head -1)"
done
