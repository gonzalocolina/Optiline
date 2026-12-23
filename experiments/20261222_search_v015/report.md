# Search & SPSA Campaign over `v0.14.0` (`NSCEPER2` v2 `i8 kb1 × 1536`)

- **Date:** 2026-12-22 / 2026-12-23
- **Baseline:** `v0.14.0` (`f1438cf`), frozen binary `experiments/20261222_search_v015/nsce_v0140`, net `nets/nsceper2_i8_kb1_1536_sb100_v2.bin` (`~3210 ± 40 Elo`)
- **Harness:** `fastchess`, `tools/openings_uho.epd`, `Hash=16`, `Threads=1`, full-length games (`resign ±1000 cp × 4`, `draw move 40 |cp| < 10 × 8`, `max 300 moves`)
- **Gate rule:** Every change must prove a statistically significant gain in `fastchess`; neutral or negative changes are reverted cleanly.

## Summary of All Experiments

| # | Experiment | Limit | Games | Elo (95% CI) | LOS | Verdict |
|---|---|---|---:|---:|---:|---|
| 1 | Multi-table `corrhist` (`nonpawn[W/B] + minor + major`) | `30k` nodes | 1,200 | `+0.87 ± 8.09` | 58.4% | **Reverted** (flat; `v1` at `100 ms`: `0.00 ± 10.40`, 600g) |
| 2 | `pawn_history` + `low_ply_history` | `30k` nodes | 1,200 | `-2.03 ± 8.13` | 31.3% | **Reverted** (negative) |
| 3 | Manual SIMD `L2` (`16×32`) with skip-zero branch | Latency | — | — | — | **Reverted** (slower: `552 ns` vs `533 ns` AVX2; `1,076 ns` vs `1,058 ns` WASM) |
| 4 | Search refinements (asp fail-high `depth--`, 4-ply cont LMR, TT cap hist) | `30k` nodes | 1,200 | `-4.34 ± 7.10` | 11.5% | **Reverted** (over-pruned bench `942k → 732k`) |
| 5 | Eval Material Scaling `(204 + mat) / 256` | `40k` nodes | 2,000 | `0.00 ± 5.10` | 50.0% | **Reverted** (`NSCEPER2` already has 8 material output buckets) |
| 6 | Stockfish-style Root Optimism | `40k` nodes | 2,000 | `+1.74 ± 5.25` | 74.2% | **Reverted** (within noise, `LLR +0.21`) |
| 7a | 14,000-pair SPSA (`top12_x4`) — linesearch | `50k` nodes | 800 | `+6.10 ± 8.70` | 91.6% | Winner of 4-way line search (`x2:+3.5`, `x4:+6.1`, `x7:+5.2`, `all48_x3:-0.4`) |
| 7b | 14,000-pair SPSA (`top12_x4`) — independent SPRT (`seed 77115`) | `50k` nodes | 4,000 | **`+5.65 ± 3.83`** | **99.81%** | Real gain at shallow fixed nodes (`Ptnml [23, 119, 1662, 162, 34]`) |
| 7c | 14,000-pair SPSA (`top12_x4`) — Release confirmation (`seed 20261223`) | **`100 ms/mov`** | 2,000 | `+1.56 ± 4.78` | 73.9% | **Not shipped** (`-0.42 ply` depth `14.21` vs `14.63` at equal time) |
| **8** | **Staged `MovePicker` + `is_legal_move` + zero-copy `generate_legal_quiets` + lazy `threats_against` + qsearch TT-move-first** | **`100 ms/mov`** | **2,000** | **`+10.08 ± 5.26`** | **99.99%** | **SHIPPED** (`nElo +29.17 ± 15.23`, `PairsRatio 1.88`, `Ptnml [9, 51, 827, 99, 14]`) |

## Shipped Change: Staged Move Generation & Lazy Threat Map

### Bottleneck Identified
In `v0.14.0`, every main-search node reaching the move loop unconditionally called:
1. `threats_against(pos, us)` (scanning all enemy piece attacks),
2. `generate_legal(pos, mp.list)` (generating all ~35 legal moves through a 1 KB `pseudo` copy + `filter_legal`), and
3. `mp.prescore(...)` over all legal moves,

**before** even trying `tt_move` (which produces a beta cutoff on the majority of cut-nodes) or good captures. Likewise, `quiescence()` always generated all legal noisy moves before trying a noisy `tt_move`.

### Implementation
- **`engine/include/nsce/movegen.hpp` & `engine/src/movegen.cpp`:**
  - Added `is_legal_move(const Position&, Move)` for O(1) validation of TT moves, killers, and countermoves without full move generation.
  - Added `generate_legal_quiets(const Position&, MoveList&)` with a zero-copy fast path when `checkers == 0 && blockers_for_king == 0` (emitting non-king quiets directly into `list` and only validating king moves).
- **`engine/src/search.cpp`:**
  - Added unified `StagedMovePicker` (`STAGE_TT → STAGE_GEN_NOISY → STAGE_GOOD_NOISY → STAGE_KILLERS → STAGE_GEN_QUIETS → STAGE_QUIETS → STAGE_BAD_NOISY`) with preloaded fallback for evasions and restricted `searchmoves`.
  - Deferred `threats_against(pos, us)` via `ensure_threats()` until a quiet move is actually scored or searched (completely skipped on noisy TT and good-capture cutoffs).
  - Tried legal noisy `tt_move` first in `quiescence()` before calling `generate_legal_noisy()`.
- **`engine/tests/test_perft.cpp`:**
  - Added `LegalQuietsPartitionsLegalWithNoisy` and `IsLegalMoveRejectsIllegalMovesAcrossRandomizedPlay`.

### Speed & Strength Results

| Metric | `v0.14.0` | Staged `MovePicker` | Delta |
|---|---:|---:|---:|
| Real match NPS (`100 ms/mov`, 2,000g) | `1,372k` | **`1,482k`** | **`+8.0%`** |
| Real match avg depth (`100 ms/mov`, 2,000g) | `14.69` | **`15.03`** | **`+0.34 ply`** |
| Real match avg seldepth (`100 ms/mov`, 2,000g) | `24.15` | **`24.70`** | **`+0.55 ply`** |
| `bench 17` (startpos, Release AVX2) | `1,511k` | **`1,787k`** | **`+18.3%`** |
| `nsce_bench 16` (6 pos, Release AVX2) | `1,470k` | **`1,581k`** | **`+7.6%`** |
| `bench_search 16` (6 pos, WASM SIMD128) | `938k` | **`968k`** | **`+3.2%`** |
| AVX2 vs WASM parity (`nsce_bench 16`) | exact | exact (`866,509` nodes) | 0 diff |
| Equal-time match (`100 ms/mov`, 2,000g) | — | **`+10.08 ± 5.26 Elo`** | **`LOS 99.99%`** |

### Verification
- `ctest --test-dir build`: **120 / 120 passed**
- `build-per2/nsce_tests` (AVX2): **114 / 114 passed**
- `build-per2-scalar/nsce_tests`: **passed**
- `build-per2-wasm/per2_tests.js` (WASM SIMD128): **18 / 18 passed**
- Python test suite (`check.sh tests`): **OK**

## Strategic Takeaway
`Optiline v0.14.0`'s `search.cpp` already implements a Stockfish-16-class feature set (threat-indexed main history, 1/2/4/6-ply continuation history, capture history, pawn/nonpawn/cont correction history, singular/double/negative extensions + multicut, IIR, ProbCut, NMP with verification, RFP with improving/opp_worsening, razoring, LMP, futility, capture futility, SEE/history pruning, 10-factor LMR with deeper/shallower research). Because of that maturity, incremental pruning/history tweaks and fixed-node SPSA hit diminishing returns (`0` to `+2` Elo at equal time). The clean `+10.1 Elo` win came from eliminating wasted work in the hot loop (`StagedMovePicker` + lazy threats). Reaching the next `+50` to `+100+` Elo will come primarily from **stronger evaluation / data** (e.g., Stockfish-18-rescored corpus + WDL, or a larger native `kb8/kb16 × 1536` network).
