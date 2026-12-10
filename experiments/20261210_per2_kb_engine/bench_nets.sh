#!/usr/bin/env bash
# Speed of NNUE nets, native and WASM, measured round-robin so that a shared
# host's changing load hits every net alike. The first net is the reference.
#
#   bash experiments/20261210_per2_kb_engine/bench_nets.sh OUT_PREFIX REF_NET NET...
#
# Writes OUT_PREFIX.txt (raw) and OUT_PREFIX_summary.md (each net's best
# round). Needs build-per2/ and build-per2-wasm/ from check.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
OUT="$1"
shift
PY="$ROOT/.venv/bin/python"
ROUNDS="${ROUNDS:-3}"
{
  echo "# $(date -Is) $(uptime)"
  for r in $(seq "$ROUNDS"); do
    echo "## round $r"
    for n in "$@"; do
      echo "native $(nice -n 5 build-per2/nsce_bench_nnue 1000 "$n" 400 | tail -1)"
      echo "native $(nice -n 5 build-per2/nsce_bench 16 1 1 "$n" | tail -1)"
      echo "wasm $(nice -n 5 node build-per2-wasm/bench_nnue.js 1000 "$n" 400 | tail -1)"
      echo "wasm $(nice -n 5 node build-per2-wasm/bench_search.js 16 1 1 "$n" | tail -1)"
    done
  done
  echo "# end $(date -Is) $(uptime)"
} > "$OUT.txt" 2>&1
"$PY" - "$OUT.txt" <<'PY' | tee "${OUT}_summary.md"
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
        best[key] = max(best.get(key, 0), int(kv["nps"]))
ref = order[0]
nw = best[(ref, "native", "nnue_walk")][0]
ns = best[(ref, "native", "nsce_bench")]
ww = best[(ref, "wasm", "nnue_walk")][0]
ws = best[(ref, "wasm", "nsce_bench")]
print("| Net | 4-chunks nonzero | native walk ns (update + eval) | vs ref | native search nps | vs ref "
      "| WASM walk ns (update + eval) | vs ref | WASM search nps | vs ref |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for net in order:
    n = best[(net, "native", "nnue_walk")]
    s = best[(net, "native", "nsce_bench")]
    w = best[(net, "wasm", "nnue_walk")]
    t = best[(net, "wasm", "nsce_bench")]
    dens = "—" if n[3] < 0 else f"{n[3]:.0f} %"
    print(f"| {net} | {dens} | {n[0]:.0f} ({n[1]:.0f} + {n[2]:.0f}) | {nw / n[0]:.0%} | {s / 1e3:.0f} k | {s / ns:.0%} "
          f"| {w[0]:.0f} ({w[1]:.0f} + {w[2]:.0f}) | {ww / w[0]:.0%} | {t / 1e3:.0f} k | {t / ws:.0%} |")
PY
