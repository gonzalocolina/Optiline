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
# The host is shared and its load moves within minutes, so every measurement
# goes round-robin over the nets, ROUNDS times; the summary keeps each net's
# best round.
ROUNDS="${ROUNDS:-3}"
{
  echo "# $(date -Is) $(uptime)"
  for r in $(seq "$ROUNDS"); do
    echo "## round $r"
    for n in "${list[@]}"; do
      echo "native $(nice -n 5 build-per2/nsce_bench_nnue 1000 "$n" 400 | tail -1)"
      echo "wasm $(nice -n 5 node build-per2-wasm/bench_nnue.js 1000 "$n" 400 | tail -1)"
      echo "wasm $(nice -n 5 node build-per2-wasm/bench_search.js 16 1 1 "$n" | tail -1)"
    done
  done
  echo "# end $(date -Is) $(uptime)"
} 2>&1 | sed "s#$NETS/##g" > "$EXP/sparsity.txt"
"$PY" - "$EXP/sparsity.txt" <<'PY' | tee "$EXP/sparsity_summary.md"
import re, sys
best = {}
order = []
for line in open(sys.argv[1]):
    m = re.match(r"(native|wasm) (nnue_walk|nsce_bench) (.*)", line)
    if not m:
        continue
    kv = dict(re.findall(r"(\w+)=(\S+)", m.group(3)))
    net = kv["eval_file"].split("/")[-1].removesuffix(".bin")
    if net not in order:
        order.append(net)
    key = (net, m.group(1), m.group(2))
    if m.group(2) == "nnue_walk":
        v = (float(kv["node_ns"]), float(kv["update_ns"]), float(kv["eval_ns"]), float(kv["nnz_chunk_pct"]))
        if key not in best or v[0] < best[key][0]:
            best[key] = v
    else:
        v = int(kv["nps"])
        best[key] = max(best.get(key, 0), v)
base = order[0]
nw = best[(base, "native", "nnue_walk")][0]
ww = best[(base, "wasm", "nnue_walk")][0]
ws = best[(base, "wasm", "nsce_bench")]
print("| Net | 4-chunks nonzero | native walk ns (update + eval) | vs PER1 | WASM walk ns (update + eval) | vs PER1 | WASM search nps | vs PER1 |")
print("|---|---:|---:|---:|---:|---:|---:|---:|")
for net in order:
    n = best[(net, "native", "nnue_walk")]
    w = best[(net, "wasm", "nnue_walk")]
    s = best[(net, "wasm", "nsce_bench")]
    dens = "—" if n[3] < 0 else f"{n[3]:.0f} %"
    print(f"| {net} | {dens} | {n[0]:.0f} ({n[1]:.0f} + {n[2]:.0f}) | {nw / n[0]:.0%} | {w[0]:.0f} ({w[1]:.0f} + {w[2]:.0f}) | {ww / w[0]:.0%} | {s / 1e3:.0f} k | {s / ws:.0%} |")
PY