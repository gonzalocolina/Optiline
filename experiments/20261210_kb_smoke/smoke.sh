#!/usr/bin/env bash
# Phase 3, item 18: smoke-train the two king-bucket heads end to end.
# For v3 (layered) and v2 (simple), both kb4 x 1536 on the 8 test80 months:
#   train 2 superbatches -> pack -> per2_ref.py parity (8 cp float gate)
#   -> 200 games at fixed nodes against the promoted net (looking for crashes,
#      illegal moves and time losses; the score itself means little this early)
# then the speed of both nets against PER1 with their real sparsity.
#
#   systemd-run --user --unit=nsce-kb-smoke --property=StandardOutput=append:<log> \
#     --property=StandardError=append:<log> bash experiments/20261210_kb_smoke/smoke.sh
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXP="$ROOT/experiments/20261210_kb_smoke"
cd "$ROOT"
SB="${SMOKE_SUPERBATCHES:-2}"
NETS=()
for arch in layered simple; do
  run="kb_${arch}1536_kb4_smoke"
  echo "$(date -Is) == $run: train $SB superbatches"
  if NSCE_GRAPH=kb NSCE_ARCH="$arch" NSCE_FT=1536 NSCE_LAYOUT=kb4 NSCE_SUPERBATCHES="$SB" NSCE_SAVE_RATE=1 \
      NSCE_RUN="$run" NSCE_EXP_DIR="$EXP/$arch" NSCE_CHECKPOINT_DIR="$ROOT/train/bullet_checkpoints_$run" \
      NSCE_PACK_REL="nets/smoke/nsceper2_$run.bin" bash train/run_bullet_binpack.sh; then
    echo "$(date -Is) $run: trained, packed, parity PASS"
  else
    echo "$(date -Is) $run: FAILED (train, pack or parity); see $EXP/$arch/train.log"
  fi
  net="nets/smoke/nsceper2_$run.bin"
  [[ -f "$net" ]] || continue
  NETS+=("$net")
  echo "$(date -Is) == $run: 200 games at 20k nodes vs the promoted net"
  python3 tools/fastchess_match.py --cfg-b "train/candidates/nsceper2_$run.uci" --name-b "$run" \
    --nodes 20000 --rounds 100 --concurrency "${SMOKE_CONCURRENCY:-4}" --outdir "$EXP/$arch/games" \
    > "$EXP/$arch/games.log" 2>&1 || echo "$(date -Is) $run: match runner FAILED"
  tail -5 "$EXP/$arch/games.log"
done
if (( ${#NETS[@]} )); then
  echo "$(date -Is) == speed with real sparsity"
  bash experiments/20261210_per2_kb_engine/bench_nets.sh "$EXP/speed" nets/nsceper1_simple1024_test80.bin "${NETS[@]}"
fi
echo "$(date -Is) == done"
