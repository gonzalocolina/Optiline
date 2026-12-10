# NSCEPER2: king buckets (v2) and layered head (v3) in the engine, before any training

Date: 2026-12-10. Branch `eval/king-buckets-v3`. Status: **phases 1 and 2 done; engine side ready, no trained net yet**. Decisions taken before training: shape layered kb4 × 1536 with a 6 MB gzip web limit (item 11), and v3 as the main candidate with v2 as the web fallback (item 16).

This experiment covers items 5–16 of the plan (phases 1 and 2): the network format,
the incremental accumulator with king buckets, the trainer graph and packer, the
layered head with an int8 first layer, a bit-exact Python reference, and speed and
size budgets with random nets of the candidate shapes. Nothing here plays games or
trains; the point is that the first GPU hour on this architecture is not wasted on
a format, quantisation or kernel bug.

Reproduce: `bash experiments/20261210_per2_kb_engine/check.sh [tests|parity|bench|all]`
(writes `tests.txt`, `parity.jsonl` and `bench.txt` next to this file; the `.txt` outputs stay local, and their numbers are in the tables below),
`bash experiments/20261210_per2_kb_engine/sparsity.sh` (item 16: trained-FT nets and density sweep, `sparsity.txt`, `sparsity_summary.md`; the trained-FT nets come from `transplant_per1.py`)
and `.venv/bin/python experiments/20261210_per2_kb_engine/per1_density.py` (density of the trained PER1 net).

## What was built

| Piece | Where | Notes |
|---|---|---|
| Format `NSCEPER2` | `engine/src/nnue_per2.cpp`, `tools/pack_nsceper2.py` | Header (version, arch, FT, input buckets, output buckets, L2/L3, QA/QB, scale, pairwise shift) + the 32-square bucket layout, then the weights. The loader checks every field, that the layout uses exactly `in_buckets` buckets, and the exact file size. |
| Inputs | `per2_feature`, `per2_mirror` | bullet `ChessBucketsMirrored`: 768 × B features, the board mirrored horizontally when the perspective's king is on files e–h. Side-to-move relative, like PER1. |
| Accumulator | `per2_add/remove/king_move/refresh` | Incremental for every move. A king move refreshes only the mover's perspective, and only when its bucket or mirror changes; that refresh goes through a per-position cache (Finny table: one slot per perspective × bucket × mirror, diffed against cached bitboards). The cache is invalidated on net reload through a load serial. |
| Simple head (v2) | `per2_evaluate` | (768·B → N) × 2, SCReLU, 8 material output buckets: the PER1 head with king-bucketed inputs. |
| Layered head (v3) | `per2_evaluate` | (768·B → N) × 2 → pairwise CReLU → N int8 → 16 (int8 weights, sparse) → 32 → 1 (float), 8 output buckets. Bullet `4_multi_layer` design. |
| Kernels | AVX2, WASM SIMD128, scalar | Column add/sub (wrapping int16), SCReLU dot, pairwise product with rounding, sparse L1 (AVX2: 4-input chunks with `maddubs`; WASM: 2-input pairs with `i32x4.dot_i16x8` against int16 weights). Layers after L1 are plain float32, compiled with `-ffp-contract=off` so the result does not depend on FMA contraction. |
| Trainer graph | `train/bullet_nsce_kb_binpack.rs` (`NSCE_GRAPH=kb` in `train/run_bullet_binpack.sh`) | `NSCE_ARCH=layered|simple`, `NSCE_FT` (default 1536), `NSCE_LAYOUT` kb1/kb4/kb8/kb10/kb16 (**default kb4**, see sizes). Factoriser merged at save. A 56-byte header in `quantised.bin` records the shape, and the packer refuses a mismatch. Builds with `cargo build -r --example nsce_kb_binpack --features rocm`. |
| Reference | `tools/per2_ref.py` | numpy: bullet-view features, the exact integer engine arithmetic, and a float evaluation with dequantised weights. Compares with the engine's `eval details` over UCI; run after every training by `run_bullet_binpack.sh`. |

Quantisation (item 13). FT weights and biases are int16 at QA = 255, clipped to ±0.99 in training, so |w| ≤ 252.
Accumulators wrap in int16. Addition is associative, so the wrapped value matches the exact sum whenever that sum fits.
The pairwise product `clamp(a,0,255)·clamp(b,0,255) >> 9` is rounded to nearest and saturates at 127. It is int8 by construction.
L1 weights are int8 at QB = 64. The int32 L1 sum cannot overflow: 2048 · 127 · 128 < 2³¹.
The SCReLU dot of the simple head is split into blocks of 1024 inputs for the same reason. Every kernel is tested against a scalar reference, including saturated and all-zero inputs.

## Correctness (item 7, item 15)

| Path | Result |
|---|---|
| Native AVX2 (`build-per2/nsce_tests`) | 109 / 109 tests pass (94 before + 15 `Per2Test`) |
| Scalar, no SIMD (`-DNSCE_NATIVE=OFF -DNSCE_AVX2=OFF`) | 43 / 43 `Per2Test` + `NnueTest` |
| WASM SIMD128 (Emscripten, node) | 15 / 15 `Per2Test` |
| Python packer and reference | `test_pack_nsceper2.py` OK |

`Per2Test` checks the following.
- Layout expansion and feature indices for both sides to move, against bullet's formulas.
- Volume: 2000 random games of up to 120 plies per head (simple and layered, 16 king buckets), about 512 000 positions checked per head, every move and undo included (`ThousandsOfRandomGamesStayExact`).
- Random walks with do and undo from 7 FENs covering castling both ways, en passant, promotions and underpromotions, and kings crossing every bucket and the mirror line. At every step the incremental accumulator and the eval must equal a reference built independently from the bullet view.
- A snake walk of the king over all 64 squares.
- Single-bucket and single-output nets.
- FT 2048 for both heads.
- Cache invalidation on reload and on Position copies.
- Malformed files rejected: wrong version, QA, pairwise shift, layout, size, width and output-bucket count.
- Every SIMD kernel against its scalar version.

Engine vs Python, 1000 positions from `train/data/lichess_evals_1m.jsonl` per net, run against **three engine builds**: native AVX2 (`build-per2/nsce`), no SIMD (`build-per2-scalar/nsce`) and WASM SIMD128 (`build-per2-wasm/nsce_uci`, the UCI engine compiled with Emscripten and run in node). The three builds gave identical numbers on every row (`parity.jsonl` has one line per net and engine):

| Net (random weights) | Integer mismatches (each build) | Float ref − engine, mean / p99 / max (cp) |
|---|---:|---|
| simple 1024 kb10 | 0 | 0.50 / 1.0 / 1.0 |
| simple 1536 kb10 | 0 | 0.51 / 1.0 / 1.0 |
| layered 1024 kb10 | 0 | 5.4 / 26.5 / 52.2 |
| layered 1536 kb4 | 0 | 5.9 / 35.6 / 59.0 |
| layered 1536 kb10 | 0 | 5.3 / 31.5 / 66.3 |
| layered 2048 kb1 | 0 | 5.7 / 29.8 / 53.7 |
| layered 2048 kb10 | 0 | 6.4 / 34.9 / 46.2 |

The integer reference matches the engine exactly on every position.

The float column is the quantisation error. It is large on these nets because random weights saturate far more activations than a trained net does. Their evals run to thousands of cp, and the 8-bit pairwise output loses most at saturation.

Round-to-nearest in the pairwise product halved that error; the first version floored it and gave a mean of about 9 cp.

The real check comes after training: `run_bullet_binpack.sh` runs `per2_ref.py` with a gate of 8 cp on the trained net.

## Speed (items 10 and 16)

Host: Ryzen 5 6600H, shared with another job (load average 6–8 on 12 threads), so absolute numbers are noisy. Compare rows within a table.

Nets are random, and that is pessimistic for the layered head. About 41 % of pairwise outputs are nonzero, and 87–89 % of 4-input chunks contain at least one nonzero. The sparse L1 therefore skips almost nothing. Trained nets are much sparser; Stockfish-style nets typically have most chunks empty.

`nsce_bench_nnue 1000 <net> 400` replays 400 recorded random games (43 909 moves, with captures, castling and king walks). For each move it times the accumulator update and one evaluation, best of 5. This is a worst case, since search does not evaluate every node.

Native AVX2 (ns per move):

| Net | update | eval | update + eval | vs PER1 |
|---|---:|---:|---:|---:|
| PER1 simple 1024 (current) | 346 | 79 | 425 | 1.00× |
| simple 1024 kb1 | 400 | 62 | 462 | 1.09× |
| simple 1024 kb10 | 741 | 54 | 795 | 1.87× |
| simple 1536 kb10 | 1148 | 157 | 1305 | 3.07× |
| layered 1024 kb10 | 762 | 564 | 1326 | 3.12× |
| layered 1536 kb1 | 540 | 912 | 1451 | 3.41× |
| **layered 1536 kb4** | 767 | 846 | **1613** | **3.79×** |
| layered 1536 kb10 | 976 | 973 | 1949 | 4.59× |
| layered 1536 kb16 | 1199 | 876 | 2075 | 4.88× |
| layered 2048 kb1 | 689 | 1084 | 1773 | 4.17× |
| layered 2048 kb10 | 1547 | 1174 | 2722 | 6.40× |

WASM SIMD128 (node, the same `-msimd128` build as the web board):

| Net | update | eval | update + eval | vs PER1 |
|---|---:|---:|---:|---:|
| PER1 simple 1024 (current) | 530 | 142 | 671 | 1.00× |
| simple 1024 kb1 | 601 | 232 | 833 | 1.24× |
| simple 1024 kb10 | 986 | 131 | 1117 | 1.66× |
| simple 1536 kb10 | 1499 | 233 | 1732 | 2.58× |
| layered 1024 kb10 | 929 | 1433 | 2362 | 3.52× |
| layered 1536 kb1 | 876 | 1972 | 2848 | 4.24× |
| **layered 1536 kb4** | 1137 | 2012 | **3149** | **4.69×** |
| layered 1536 kb10 | 1464 | 2157 | 3620 | 5.39× |
| layered 1536 kb16 | 1868 | 2112 | 3981 | 5.93× |
| layered 2048 kb1 | 1128 | 2586 | 3714 | 5.53× |
| layered 2048 kb10 | 2223 | 2813 | 5036 | 7.50× |

Search, `nsce_bench 16 1 1` (6 positions, depth 16, 1 thread, same loaded run as the walk tables): nps only. With random nets, node counts and tree shape differ wildly between nets, so the column only says how costly a node is in a real search. Hash, ordering and pruning dilute the per-node cost above.

| Net | nodes | native nps | vs PER1 | WASM nps | vs PER1 | WASM / native |
|---|---:|---:|---:|---:|---:|---:|
| PER1 simple 1024 (trained) | 1.0 M | 1265 k | 100% | 548 k | 100% | 43% |
| simple 1024 kb1 | 18.8 M | 1223 k | 97% | 423 k | 77% | 35% |
| simple 1024 kb10 | 11.2 M | 1497 k | 118% | 439 k | 80% | 29% |
| simple 1536 kb10 | 2.5 M | 1124 k | 89% | 414 k | 75% | 37% |
| layered 1024 kb10 | 7.1 M | 808 k | 64% | 301 k | 55% | 37% |
| layered 1536 kb1 | 4.7 M | 457 k | 36% | 210 k | 38% | 46% |
| **layered 1536 kb4** | 6.0 M | 484 k | 38% | 208 k | 38% | 43% |
| layered 1536 kb10 | 7.4 M | 407 k | 32% | 280 k | 51% | 69% |
| layered 1536 kb16 | 6.2 M | 412 k | 33% | 312 k | 57% | 76% |
| layered 2048 kb1 | 12.0 M | 351 k | 28% | 287 k | 52% | 82% |
| layered 2048 kb10 | 2.7 M | 401 k | 32% | 268 k | 49% | 67% |

Every net searched exactly the same number of nodes natively and in WASM. The search is deterministic, so this confirms that the two builds evaluate identically inside a real search, not only in the unit tests.

The PER1 row is a trained net with a tree 3–20× smaller than the random nets' trees; its nps benefits from a hotter cache. Rows for random nets are noisy at ±25 % on this loaded host. For example, layered 1536 kb4 measured below kb10 in WASM, although it does strictly less work per node (walk table).

What the numbers say:

- **Updates.** Cost grows with the number of buckets: kb10 costs about twice kb1 at the same width. Each bucket or mirror change on the mover's side costs a cache refresh. Its size is the piece diff, not a full rebuild, but it touches a separate cache line set per slot, and kb10 and kb16 have many slots. kb4 sits in between.
- **Layered eval.** The cost is pairwise plus the int8 L1, and it is linear in FT. On these dense random nets it is 0.85 µs native and 2.0 µs WASM at FT 1536. WASM pays roughly 2.4× native here, because SIMD128 has no 8-bit dot product (`relaxed_dot_i8x16_i7x16_add` is relaxed SIMD, not yet used) and the L1 runs on int16 pairs.
- **Load bias in the table above.** That run was taken while another job loaded the host, and the load changed during the run. Its search column is biased; for example PER1 measured 548 k nps in WASM there and 917 k on a quieter host (below). The decision below uses the interleaved sweep instead.

### Item 16 before training: v3 vs v2 speed with trained first-layer weights

The layered head's cost depends on how many pairwise outputs are nonzero, and random nets are far denser than trained ones. `sparsity.sh` times the chosen shape, layered kb4 × 1536, against PER1 and against the v2 head on the same inputs (simple kb4 × 1536). It uses two kinds of nets.

- **`trainedft_*`: trained FT weights.** The first layer is the trained PER1 net's: its 768 × 1024 weights and biases, copied into every king bucket, with neurons repeated up to FT 1536 (`transplant_per1.py`). The head is random. The head's values do not change its cost, but the FT weights set the sparsity, and these are trained weights. This is the measurement the decision uses.
- **`layered_b*`: a sweep.** Random nets whose mean FT bias is shifted down, so that fewer outputs are active. It shows how the cost moves with density, in case the trained v3 net ends up denser or sparser than PER1's FT.

Every measurement goes round-robin over the nets, 3 rounds, and the table keeps each net's best round. Rounds agreed within 3 % (within 1 % for the trained-FT rows), at load average about 2 (`sparsity.txt`, `sparsity_summary.md`).

| Net | 4-chunks nonzero | native walk ns (update + eval) | vs PER1 | WASM walk ns (update + eval) | vs PER1 | WASM search nps | vs PER1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| nsceper1_simple1024_test80 | — | 356 (295 + 61) | 100% | 626 (508 + 117) | 100% | 914 k | 100% |
| simple_b40 | — | 760 (662 + 98) | 47% | 1288 (1089 + 199) | 49% | 721 k | 79% |
| layered_b40 | 89 % | 1443 (647 + 796) | 25% | 2971 (1110 + 1861) | 21% | 418 k | 46% |
| layered_b10 | 72 % | 1425 (645 + 780) | 25% | 2765 (1127 + 1638) | 23% | 447 k | 49% |
| layered_b-20 | 50 % | 1355 (648 + 708) | 26% | 2439 (1113 + 1327) | 26% | 466 k | 51% |
| layered_b-50 | 28 % | 1234 (647 + 586) | 29% | 2164 (1127 + 1038) | 29% | 486 k | 53% |
| layered_b-80 | 14 % | 1103 (645 + 458) | 32% | 1921 (1131 + 790) | 33% | 520 k | 57% |
| layered_b-120 | 5 % | 920 (646 + 274) | 39% | 1608 (1116 + 492) | 39% | 538 k | 59% |
| trainedft_layered_1536 | 13 % | 1087 (649 + 438) | 33% | 1889 (1129 + 760) | 33% | 524 k | 57% |
| trainedft_simple_1536 | — | 733 (637 + 96) | 49% | 1259 (1058 + 202) | 50% | 795 k | 87% |
| trainedft_layered_1024 | 13 % | 771 (468 + 303) | 46% | 1345 (812 + 533) | 47% | 688 k | 75% |

The walk columns are per move with every node evaluated, an upper bound on the cost. Search nps comes from a different tree per net. Speeds are relative to PER1, and higher is better.

The trained FT activates 3.5 % of pairwise outputs and 13 % of 4-input chunks. That matches `per1_density.py`'s estimate from the same net (3 % and 11 %) and the `layered_b-80` sweep row (14 %, 57 %).

On this net the engine still equals the Python reference exactly on all three builds over 1000 positions. Float-vs-engine error is 2.8 / 11.4 / 22.7 cp (mean / p99 / max) with these realistic activations, against 5.9 cp mean on the dense random net (`parity_trainedft.jsonl`). The head is still random, so the 8 cp gate is checked only after training.

**Decision (item 16): train v3 (layered kb4 × 1536) as the main candidate, for native and for the web. v2 (simple kb4 × 1536) is the baseline and the web fallback.**
- With trained FT weights, v3 runs at **57 % of PER1's WASM search nps**, above the 50 % cut-off, and at 33 % of PER1's per-move cost bound. v2 runs at 87 %.
- The sweep shows v3 at or above 50 % up to about 50–60 % of chunks active, against the 13 % measured. The decision changes only if the trained v3 FT is about 4× denser than PER1's.
- Item 18 re-measures with the real trained nets (`check.sh bench`). If v3 there falls below 50 % of PER1 in WASM search, the web keeps v2 and v3 goes native only.
- **Cheaper option if speed matters more:** v3 at FT 1024 runs at 75 % (47 % of the per-move bound) and weighs about 3.8 MB gzip. The owner chose kb4 × 1536 (item 11). If phase 3 shows v3 kb4 × 1536 losing to v2 on the web levels, kb4 × 1024 is the shape to try next.
- **The update is now half the per-move cost in WASM:** 1.13 µs of 1.9 µs. v2 pays the same update, because FT is 1.5× wider than PER1's and kb4 adds bucket refreshes. The accumulator stack with lazy updates (next steps) attacks exactly that cost, for both heads.
- **Speed is not free:** as a rule of thumb, halving speed costs about 50–70 Elo at blitz, and the web levels use movetime. v3 must win that back on eval quality, and the phase 3 games measure exactly that.

## Size (item 11)

Raw file sizes, then gzip -9 estimated from the trained PER1 net, which compresses to 0.59 of its size (xz 0.50, zstd -19 0.53). Random nets do not compress, so their ratio is meaningless.

GitHub Pages serves the `.wasm` gzipped: 1.06 MB measured today, with the net embedded.

| Layout | Buckets | FT 1024 | FT 1536 | FT 2048 |
|---|---:|---|---|---|
| kb1 | 1 | 1.6 MB → ~1.0 MB | 2.6 MB → ~1.5 MB | 3.4 MB → ~2.0 MB |
| **kb4** | 4 | 6.4 MB → ~3.8 MB | **9.7 MB → ~5.7 MB** | 12.9 MB → ~7.6 MB |
| kb8 | 8 | 12.7 MB → ~7.5 MB | 19.1 MB → ~11.3 MB | 25.4 MB → ~15.0 MB |
| kb10 | 10 | 15.9 MB → ~9.4 MB | 23.8 MB → ~14.1 MB | 31.7 MB → ~18.7 MB |
| kb16 | 16 | 25.4 MB → ~14.9 MB | 38.0 MB → ~22.4 MB | 50.7 MB → ~29.9 MB |

FT dominates the file (768 · B · FT int16 weights); the layered head adds about 0.1 MB.

**Decision (owner, 2026-12-10): layered, FT 1536, kb4, about 5.7 MB gzipped; the web download limit is 6 MB gzipped.** Why this shape:
- On size, it is the largest shape that stays within about 6 MB for the web, roughly 5× today's download, cached after the first visit.
- On speed, it is the cheapest bucketed shape after kb1.
- On strength, kb4 already separates the king in the corner (a/b files of rank 1, mirrored), the king in the centre of rank 1, the king on rank 2 and an advanced king. Those cases are where king safety and pawn shelters differ most, and they are most of what buckets buy; the gain from more buckets is smaller.

This is why `NSCE_LAYOUT` now defaults to kb4 in the trainer, the run script and the packer. Two alternatives:
- kb10 for a native-only net, if the web accepts a separate smaller net.
- kb10 compressed later by storing each bucket as a delta from a shared base, which the factoriser makes small. Not implemented.

Phase 3 trains this shape; the v2 probe uses the same inputs (simple head, kb4 × 1536) so that the two heads are compared like for like.

## Caveats

- Every speed and accuracy number here comes from random weights. Sparsity, saturation, and so quantisation error and L1 cost will all change with a trained net. Item 18 re-measures them.
- The host was shared during every measurement. The walk benchmark takes the best of 5 to reduce noise.
- The bucket layouts are guesses at what will win. Only training says which is stronger; kb1 vs kb4 vs kb10 is a cheap smoke-training probe.
- The web board (`GonzaloColinaWebPersonal/jugar/`) builds from commit 9cec21b and applies `experiments/20261116_wasm_speed_odds/wasm_simd128.patch` itself. That patch is already in this branch. If the web build moves to this branch, it must drop the `git apply` step and add `-ffp-contract=off`. Without that flag the eval stays correct but may differ by 1 cp from native.

## Next steps

1. Phase 3, item 17: smoke training on the GPU. Short runs of layered kb4×1536 and simple kb4×1536, enough for the eval to be non-random. Then `per2_ref.py` with the 8 cp gate.
2. Item 18: re-run `check.sh bench` on those nets. It confirms the item 16 decision, or moves the web to v2 if trained v3 falls below 50 % of PER1 in WASM search.
3. Speed work that does not change the format, and can run in parallel with training:
   - an accumulator stack with lazy updates (no undo work; nodes that are never evaluated skip the update), the largest lever left;
   - relaxed-SIMD int8 dot for the WASM L1;
   - permuting FT neurons at pack time so that active ones cluster into chunks.
