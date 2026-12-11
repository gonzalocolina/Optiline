#!/usr/bin/env bash
# Controlled A/B of data quality improvements on i8_kb1_1536 (20 superbatches):
#   - clean_wdl0  : 2024 months shuffled, NSCE_FILTER=clean (|score|<=2500, no dead draws, no score/WDL contradictions), WDL=0.0
#   - clean_wdl30 : same clean filter + 2024 shuffled, WDL=0.30
# Compared on out-of-sample validation loss (train/data/val_test80_50k.jsonl, from held-out 2023-11)
# and real fastchess Elo (400 games at 20k nodes and 100 ms/move) vs the prior legacy_wdl0 run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXP="$ROOT/experiments/20261211_data_quality_ab"
cd "$ROOT"
mkdir -p "$EXP"

SB="${AB_SUPERBATCHES:-20}"
CONC="${AB_CONCURRENCY:-6}"
ROUNDS="${AB_ROUNDS:-200}"
ENGINE="$ROOT/build/nsce"
VAL="$ROOT/train/data/val_test80_50k.jsonl"
LEGACY_NET="$ROOT/nets/ab/nsceper2_ab_i8_kb1_1536_sb20.bin"
LEGACY_CFG="$ROOT/train/candidates/nsceper2_ab_i8_kb1_1536_sb20.uci"

run_train() {
  local tag="$1" wdl="$2"
  local run="dq_${tag}_sb${SB}"
  echo "$(date -Is) === TRAIN $run (i8_kb1_1536 filter=clean wdl=$wdl split=2024 sb=$SB) ==="
  NSCE_GRAPH=kb NSCE_ARCH=layered NSCE_LAYOUT=kb1 NSCE_FT=1536 NSCE_W0_BITS=8 \
    NSCE_FILTER=clean NSCE_DATA_SPLIT=2024 NSCE_SHUFFLE_FILES=1 NSCE_WDL="$wdl" \
    NSCE_BUFFER_MB="${AB_BUFFER_MB:-1024}" NSCE_QUEUE="${AB_QUEUE:-8}" \
    NSCE_SUPERBATCHES="$SB" NSCE_SAVE_RATE=5 NSCE_FLOAT_REF_MAX_CP=200 \
    NSCE_RUN="$run" NSCE_EXP_DIR="$EXP/$tag" \
    NSCE_CHECKPOINT_DIR="$ROOT/train/bullet_checkpoints_$run" \
    NSCE_PACK_REL="nets/ab/nsceper2_${run}.bin" \
    bash train/run_bullet_binpack.sh
}

run_train clean_wdl0 0.0
run_train clean_wdl30 0.3

NET_W0="$ROOT/nets/ab/nsceper2_dq_clean_wdl0_sb${SB}.bin"
NET_W30="$ROOT/nets/ab/nsceper2_dq_clean_wdl30_sb${SB}.bin"
CFG_W0="$ROOT/train/candidates/nsceper2_dq_clean_wdl0_sb${SB}.uci"
CFG_W30="$ROOT/train/candidates/nsceper2_dq_clean_wdl30_sb${SB}.uci"

echo "$(date -Is) === OUT-OF-SAMPLE VALIDATION LOSS (val_test80_50k.jsonl, 2023-11 held-out) ==="
for pair in "legacy_wdl0:$LEGACY_NET" "clean_wdl0:$NET_W0" "clean_wdl30:$NET_W30"; do
  name="${pair%%:*}"
  net="${pair#*:}"
  .venv/bin/python tools/eval_val_loss.py --net "$net" --val "$VAL" --json "$EXP/val_${name}.json"
done

echo "$(date -Is) === MATCH 1: clean_wdl0 vs legacy_wdl0 (20k nodes, 400 games) ==="
python3 tools/fastchess_match.py --engine "$ENGINE" \
  --cfg-a "$LEGACY_CFG" --name-a "legacy_wdl0" \
  --cfg-b "$CFG_W0" --name-b "clean_wdl0" \
  --nodes 20000 --rounds "$ROUNDS" --concurrency "$CONC" \
  --outdir "$EXP/match_legacy_vs_clean_wdl0_nodes"

echo "$(date -Is) === MATCH 2: clean_wdl30 vs legacy_wdl0 (20k nodes, 400 games) ==="
python3 tools/fastchess_match.py --engine "$ENGINE" \
  --cfg-a "$LEGACY_CFG" --name-a "legacy_wdl0" \
  --cfg-b "$CFG_W30" --name-b "clean_wdl30" \
  --nodes 20000 --rounds "$ROUNDS" --concurrency "$CONC" \
  --outdir "$EXP/match_legacy_vs_clean_wdl30_nodes"

echo "$(date -Is) === MATCH 3: clean_wdl30 vs clean_wdl0 (20k nodes, 400 games) ==="
python3 tools/fastchess_match.py --engine "$ENGINE" \
  --cfg-a "$CFG_W0" --name-a "clean_wdl0" \
  --cfg-b "$CFG_W30" --name-b "clean_wdl30" \
  --nodes 20000 --rounds "$ROUNDS" --concurrency "$CONC" \
  --outdir "$EXP/match_clean_wdl0_vs_wdl30_nodes"

echo "$(date -Is) === MATCH 4: clean_wdl30 vs clean_wdl0 (100 ms/move, 400 games) ==="
python3 tools/fastchess_match.py --engine "$ENGINE" \
  --cfg-a "$CFG_W0" --name-a "clean_wdl0" \
  --cfg-b "$CFG_W30" --name-b "clean_wdl30" \
  --st 100 --rounds "$ROUNDS" --concurrency "$CONC" \
  --outdir "$EXP/match_clean_wdl0_vs_wdl30_100ms"

echo "$(date -Is) === DONE ==="
