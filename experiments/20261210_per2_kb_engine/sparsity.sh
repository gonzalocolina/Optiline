#!/usr/bin/env bash
# Item 16 before training: how fast is the chosen v3 shape (layered kb4 x 1536)
# at the sparsity a trained net might have? Random nets with a lower mean FT
# bias have fewer active pairwise outputs; we time them against PER1 and the
# v2 head of the same inputs (simple kb4 x 1536), native and WASM, plus nets
# with the trained PER1 FT weights (transplant_per1.py).
# Needs the builds from check.sh (build-per2/, build-per2-wasm/).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXP="$ROOT/experiments/20261210_per2_kb_engine"
cd "$ROOT"
NETS="$ROOT/build-per2/nets/sparse"
PY="$ROOT/.venv/bin/python"
mkdir -p "$NETS"
list=(nets/nsceper1_simple1024_test80.bin)
[[ -f "$NETS/simple_b40.bin" ]] || "$PY" tools/pack_nsceper2.py --random --arch simple --ft 1536 --layout kb4 \
  -o "$NETS/simple_b40.bin" >/dev/null
list+=("$NETS/simple_b40.bin")
for m in 40 10 -20 -50 -80 -120; do
  [[ -f "$NETS/layered_b$m.bin" ]] || "$PY" tools/pack_nsceper2.py --random --arch layered --ft 1536 --layout kb4 \
    --b0-mean="$m" -o "$NETS/layered_b$m.bin" >/dev/null
  list+=("$NETS/layered_b$m.bin")
done
# Trained FT weights (PER1's, see transplant_per1.py) with a random head: the
# density a trained net really has.
for spec in "layered 1536" "simple 1536" "layered 1024"; do
  # shellcheck disable=SC2086
  set -- $spec
  [[ -f "$NETS/trainedft_$1_$2.bin" ]] || "$PY" "$EXP/transplant_per1.py" --arch "$1" --ft "$2" --layout kb4 \
    -o "$NETS/trainedft_$1_$2.bin" >/dev/null
  list+=("$NETS/trainedft_$1_$2.bin")
done
# Round-robin over the nets, ROUNDS times (bench_nets.sh); the summary keeps
# each net's best round.
bash "$EXP/bench_nets.sh" "$EXP/sparsity" "${list[@]}"
