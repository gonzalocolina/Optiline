#!/usr/bin/env bash
# NSCEPER2 (king buckets, v2 simple and v3 layered heads): correctness on
# three kernel paths, engine/Python parity, and speed and size budgets with
# random-weight nets of the candidate shapes. No training, no games.
#
#   bash experiments/20261210_per2_kb_engine/check.sh [tests|parity|bench|all]
#
# Needs: cmake + ninja, .venv with numpy, ~/emsdk (em++) and node for WASM.
# Builds in build-per2/, build-per2-scalar/ and build-per2-wasm/ (gitignored).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXP="$ROOT/experiments/20261210_per2_kb_engine"
cd "$ROOT"
WHAT="${1:-all}"
NETS="$ROOT/build-per2/nets"
# /tmp may be a small tmpfs; the tests write nets of up to 31 MB.
export TMPDIR="$ROOT/build-per2/tmp"
mkdir -p "$NETS" "$TMPDIR" build-per2-wasm
JOBS="${JOBS:-3}"
PY="$ROOT/.venv/bin/python"

build_native() {
  cmake -S . -B build-per2 -G Ninja -DCMAKE_BUILD_TYPE=Release >/dev/null
  nice -n 15 cmake --build build-per2 -j"$JOBS" --target nsce nsce_tests nsce_bench nsce_bench_nnue
  cmake -S . -B build-per2-scalar -G Ninja -DCMAKE_BUILD_TYPE=Release -DNSCE_NATIVE=OFF -DNSCE_AVX2=OFF >/dev/null
  nice -n 15 cmake --build build-per2-scalar -j"$JOBS" --target nsce_tests nsce
}

build_wasm() {
  # shellcheck disable=SC1091
  source "${EMSDK:-$HOME/emsdk}/emsdk_env.sh" >/dev/null 2>&1
  local g="$ROOT/build-per2/_deps/googletest-src/googletest"
  local srcs
  srcs=$(ls "$ROOT"/engine/src/*.cpp | grep -v '/main.cpp$')
  cd build-per2-wasm
  printf '#include <cstdint>\nnamespace nsce { void prefetch_position_key(std::uint64_t) {} }\n' > stub_prefetch.cpp
  local flags=(-std=c++20 -msimd128 -ffp-contract=off -fwasm-exceptions -fno-rtti -DNDEBUG -I"$ROOT/engine/include")
  local link=(-sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=134217728 -sSTACK_SIZE=8388608 -sENVIRONMENT=node -sNODERAWFS=1)
  nice -n 15 em++ -O2 "${flags[@]}" -DGTEST_HAS_RTTI=0 '-DNSCE_VERSION="wasm-test"' -I"$g/include" -I"$g" \
    "$g/src/gtest-all.cc" "$g/src/gtest_main.cc" "$ROOT/engine/tests/test_nnue_per2.cpp" \
    "$ROOT"/engine/src/{bitboard,board,movegen,zobrist,nnue,nnue_per2,eval}.cpp stub_prefetch.cpp \
    -o per2_tests.js "${link[@]}"
  # shellcheck disable=SC2086
  nice -n 15 em++ -O3 -flto "${flags[@]}" '-DNSCE_VERSION="wasm-bench"' $srcs \
    "$ROOT/engine/benches/bench_nnue_latency.cpp" -o bench_nnue.js "${link[@]}"
  # shellcheck disable=SC2086
  nice -n 15 em++ -O3 -flto "${flags[@]}" '-DNSCE_VERSION="wasm-bench"' $srcs \
    "$ROOT/engine/benches/bench_search.cpp" -o bench_search.js "${link[@]}"
  # The UCI engine in WASM, for per2_ref.py (it talks UCI over a pipe).
  nice -n 15 em++ -O3 -flto "${flags[@]}" '-DNSCE_VERSION="wasm-uci"' "$ROOT"/engine/src/*.cpp \
    -o nsce_uci.js "${link[@]}"
  printf '#!/bin/sh\nexec node "$(dirname "$0")/nsce_uci.js" "$@"\n' > nsce_uci
  chmod +x nsce_uci
  cd "$ROOT"
}

SHAPES=(
  "simple 1024 kb1" "simple 1024 kb10" "simple 1536 kb10"
  "layered 1024 kb10" "layered 1536 kb1" "layered 1536 kb4" "layered 1536 kb10" "layered 1536 kb16"
  "layered 2048 kb1" "layered 2048 kb10"
)

make_nets() {
  for spec in "${SHAPES[@]}"; do
    # shellcheck disable=SC2086
    set -- $spec
    [[ -f "$NETS/$1_$2_$3.bin" ]] || "$PY" tools/pack_nsceper2.py --random --arch "$1" --ft "$2" --layout "$3" \
      -o "$NETS/$1_$2_$3.bin" >/dev/null
  done
}

run_tests() {
  build_native
  build_wasm
  {
    echo "## AVX2"; build-per2/nsce_tests 2>&1 | tail -1
    echo "## scalar"; build-per2-scalar/nsce_tests --gtest_filter='Per2Test.*:NnueTest.*' 2>&1 | tail -1
    echo "## wasm simd128"; node build-per2-wasm/per2_tests.js 2>&1 | tail -1
    echo "## python"; "$PY" -m unittest tools/tests/test_pack_nsceper2.py 2>&1 | tail -1
  } | tee "$EXP/tests.txt"
}

run_parity() {
  make_nets
  : > "$EXP/parity.jsonl"
  for spec in "simple 1024 kb10" "simple 1536 kb10" "layered 1024 kb10" "layered 1536 kb4" "layered 1536 kb10" \
              "layered 2048 kb1" "layered 2048 kb10"; do
    # shellcheck disable=SC2086
    set -- $spec
    # Random weights: the float gate is off; the integer match is the check.
    for engine in build-per2/nsce build-per2-scalar/nsce build-per2-wasm/nsce_uci; do
      "$PY" tools/per2_ref.py --net "$NETS/$1_$2_$3.bin" --engine "$engine" --n 1000 --max-abs-cp 1e9 \
        | head -1 >> "$EXP/parity.jsonl"
    done
  done
  cat "$EXP/parity.jsonl"
}

run_bench() {
  make_nets
  local list=(nets/nsceper1_simple1024_test80.bin)
  for spec in "${SHAPES[@]}"; do
    # shellcheck disable=SC2086
    set -- $spec
    list+=("$NETS/$1_$2_$3.bin")
  done
  {
    echo "# $(date -Is) $(uptime)"
    echo "## native AVX2, nsce_bench_nnue 1000 <net> 400"
    for n in "${list[@]}"; do nice -n 5 build-per2/nsce_bench_nnue 1000 "$n" 400 | tail -1; done
    echo "## wasm simd128 (node), same"
    for n in "${list[@]}"; do nice -n 5 node build-per2-wasm/bench_nnue.js 1000 "$n" 400 | tail -1; done
    echo "## native AVX2, nsce_bench 16 1 1 <net>"
    for n in "${list[@]}"; do nice -n 5 build-per2/nsce_bench 16 1 1 "$n" | tail -1; done
    echo "## wasm simd128 (node), nsce_bench 16 1 1 <net>"
    for n in "${list[@]}"; do nice -n 5 node build-per2-wasm/bench_search.js 16 1 1 "$n" | tail -1; done
    echo "# end $(date -Is) $(uptime)"
  } 2>&1 | sed "s#$NETS/##g" | tee "$EXP/bench.txt"
}

case "$WHAT" in
  tests) run_tests ;;
  parity) run_parity ;;
  bench) run_bench ;;
  all) run_tests; run_parity; run_bench ;;
  *) echo "usage: $0 [tests|parity|bench|all]" >&2; exit 2 ;;
esac
