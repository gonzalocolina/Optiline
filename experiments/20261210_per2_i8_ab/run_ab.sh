#!/usr/bin/env bash
# Controlled A/B at ~1 MB gzip budget:
#   i8_kb1_1536 : layered kb1 x 1536, w0 int8 (QA=127, shift=7), ~1.40 MB raw
#   i16_kb1_768 : layered kb1 x 768,  w0 int16 (QA=255, shift=9), ~1.29 MB raw
# Both trained identically on the 8 test80 months, then compared head-to-head
# and against the promoted ~3100 Elo net (nets/nsceper1_simple1024_test80.bin)
# at fixed nodes (20k) and fixed time (100 ms/move), plus native & WASM speed
# and exact raw / gzip -9 sizes.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXP="$ROOT/experiments/20261210_per2_i8_ab"
cd "$ROOT"
mkdir -p "$EXP"

SB="${AB_SUPERBATCHES:-20}"
SAVE_RATE="${AB_SAVE_RATE:-5}"
CONC="${AB_CONCURRENCY:-6}"
ROUNDS="${AB_ROUNDS:-200}"
ENGINE="$ROOT/build/nsce"
PROMOTED_NET="$ROOT/nets/nsceper1_simple1024_test80.bin"
PROMOTED_CFG="$ROOT/train/candidates/nsceper1_simple1024_test80.uci"

run_train() {
  local name="$1" ft="$2" w0_bits="$3"
  local run="ab_${name}_sb${SB}"
  echo "$(date -Is) === TRAIN $run (layered kb1 ft=$ft w0_bits=$w0_bits sb=$SB) ==="
  NSCE_GRAPH=kb NSCE_ARCH=layered NSCE_LAYOUT=kb1 NSCE_FT="$ft" NSCE_W0_BITS="$w0_bits" \
    NSCE_SUPERBATCHES="$SB" NSCE_SAVE_RATE="$SAVE_RATE" \
    NSCE_RUN="$run" NSCE_EXP_DIR="$EXP/$name" \
    NSCE_CHECKPOINT_DIR="$ROOT/train/bullet_checkpoints_$run" \
    NSCE_PACK_REL="nets/ab/nsceper2_${run}.bin" \
    bash train/run_bullet_binpack.sh
}

run_train i8_kb1_1536 1536 8
run_train i16_kb1_768 768 16

NET_I8="$ROOT/nets/ab/nsceper2_ab_i8_kb1_1536_sb${SB}.bin"
NET_I16="$ROOT/nets/ab/nsceper2_ab_i16_kb1_768_sb${SB}.bin"
CFG_I8="$ROOT/train/candidates/nsceper2_ab_i8_kb1_1536_sb${SB}.uci"
CFG_I16="$ROOT/train/candidates/nsceper2_ab_i16_kb1_768_sb${SB}.uci"

echo "$(date -Is) === SIZES (raw & gzip -9) ==="
{
  echo "| Net | Raw bytes | Gzip -9 bytes | Gzip KB |"
  echo "|---|---:|---:|---:|"
  for f in "$PROMOTED_NET" "$NET_I8" "$NET_I16"; do
    raw=$(stat -c%s "$f")
    gz=$(gzip -9 -c "$f" | wc -c)
    kb=$(( (gz + 512) / 1024 ))
    echo "| $(basename "$f") | $raw | $gz | ${kb} KB |"
  done
} | tee "$EXP/sizes.md"

echo "$(date -Is) === MATCH 1: i8_kb1_1536 vs i16_kb1_768 (20k nodes, $((ROUNDS * 2)) games) ==="
python3 tools/fastchess_match.py --engine "$ENGINE" \
  --cfg-a "$CFG_I16" --name-a "i16_kb1_768" \
  --cfg-b "$CFG_I8" --name-b "i8_kb1_1536" \
  --nodes 20000 --rounds "$ROUNDS" --concurrency "$CONC" \
  --outdir "$EXP/match_i16_vs_i8_nodes"

echo "$(date -Is) === MATCH 2: i8_kb1_1536 vs i16_kb1_768 (100 ms/move, $((ROUNDS * 2)) games) ==="
python3 tools/fastchess_match.py --engine "$ENGINE" \
  --cfg-a "$CFG_I16" --name-a "i16_kb1_768" \
  --cfg-b "$CFG_I8" --name-b "i8_kb1_1536" \
  --st 100 --rounds "$ROUNDS" --concurrency "$CONC" \
  --outdir "$EXP/match_i16_vs_i8_100ms"

echo "$(date -Is) === MATCH 3: i8_kb1_1536 vs promoted 3100 Elo (20k nodes, $((ROUNDS * 2)) games) ==="
python3 tools/fastchess_match.py --engine "$ENGINE" \
  --cfg-a "$PROMOTED_CFG" --name-a "promoted_simple1024" \
  --cfg-b "$CFG_I8" --name-b "i8_kb1_1536" \
  --nodes 20000 --rounds "$ROUNDS" --concurrency "$CONC" \
  --outdir "$EXP/match_promoted_vs_i8_nodes"

echo "$(date -Is) === MATCH 4: i8_kb1_1536 vs promoted 3100 Elo (100 ms/move, $((ROUNDS * 2)) games) ==="
python3 tools/fastchess_match.py --engine "$ENGINE" \
  --cfg-a "$PROMOTED_CFG" --name-a "promoted_simple1024" \
  --cfg-b "$CFG_I8" --name-b "i8_kb1_1536" \
  --st 100 --rounds "$ROUNDS" --concurrency "$CONC" \
  --outdir "$EXP/match_promoted_vs_i8_100ms"

echo "$(date -Is) === MATCH 5: i16_kb1_768 vs promoted 3100 Elo (20k nodes, $((ROUNDS * 2)) games) ==="
python3 tools/fastchess_match.py --engine "$ENGINE" \
  --cfg-a "$PROMOTED_CFG" --name-a "promoted_simple1024" \
  --cfg-b "$CFG_I16" --name-b "i16_kb1_768" \
  --nodes 20000 --rounds "$ROUNDS" --concurrency "$CONC" \
  --outdir "$EXP/match_promoted_vs_i16_nodes"

echo "$(date -Is) === MATCH 6: i16_kb1_768 vs promoted 3100 Elo (100 ms/move, $((ROUNDS * 2)) games) ==="
python3 tools/fastchess_match.py --engine "$ENGINE" \
  --cfg-a "$PROMOTED_CFG" --name-a "promoted_simple1024" \
  --cfg-b "$CFG_I16" --name-b "i16_kb1_768" \
  --st 100 --rounds "$ROUNDS" --concurrency "$CONC" \
  --outdir "$EXP/match_promoted_vs_i16_100ms"

echo "$(date -Is) === SPEED BENCH (native AVX2 + WASM SIMD128, real trained sparsity) ==="
bash experiments/20261210_per2_kb_engine/bench_nets.sh "$EXP/speed" "$PROMOTED_NET" "$NET_I8" "$NET_I16"

echo "$(date -Is) === DONE ==="
