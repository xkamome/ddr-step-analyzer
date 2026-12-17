#!/bin/bash
# Astra 看圖標註：run_astra.sh <vid> <起> <迄> [每批張數]，結果 astra_out/<vid>_<a>_<b>.json
cd "$(dirname "$0")"
V=$1; A=$2; B=$3; N=${4:-20}
CODEX="$(npm prefix -g)/codex.cmd"
files=($(ls astra/$V/*.jpg | sort -t/ -k3 -n))
for ((i=A; i<B; i+=N)); do
  j=$((i+N)); [ $j -gt $B ] && j=$B
  out="astra_out/${V}_${i}_${j}.json"
  [ -s "$out" ] && continue
  ARGS=(); LIST=""
  for f in "${files[@]:i:j-i}"; do ARGS+=(-i "$f"); LIST="$LIST $(basename $f)"; done
  { cat astra_prompt.md; echo; echo "Images, in order:$LIST"; } | "$CODEX" exec -m gpt-6.3-astra -c model_reasoning_effort=high \
    -s read-only --skip-git-repo-check --ephemeral --color never --output-schema astra_schema.json -o "$out" "${ARGS[@]}" - \
    > "${out%.json}.log" 2>&1
  echo "$out exit $?"
done
