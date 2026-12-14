# `NSCEPER2` v2 (`w0` int8) `layered kb1 × 1536` — 100-superbatch full run (`v2`, anti-collapse init)

- **Fecha:** 2026-12-13 → 2026-12-14 (28 h 30 min en AMD Radeon 680M / ROCm)
- **Red empaquetada:** `nets/nsceper2_i8_kb1_1536_sb100_v2.bin` (`sha256: fe318e2f6e09533c6c978c506391588230745ba98eca55d84383ff0f2f43a9d5`)
- **Configuración UCI:** `train/candidates/nsceper2_i8_kb1_1536_sb100_v2.uci` (`UseExtras=false`)
- **Baseline de referencia (~3100 Elo):** `nets/nsceper1_simple1024_test80.bin` (`train/candidates/nsceper1_simple1024_test80.uci`, `UseExtras=true`)

## 1. Cambios respecto al run colapsado (`v1`)

En el run previo (`nsce-i8-long`), el bucket de salida 6 colapsó a `0/16` neuronas vivas en `L1` (`h1 <= 0` permanente bajo SCReLU), cayendo a `-222 ± 51 Elo`. En este run `v2` (commit `302ab66`) se aplicó la inicialización anti-colapso validada en `6287e9b`:

- `l0b ~ N(0.15, 0.02)`, `l1_stdev / 4`, `l1b ~ N(0.40, 0.05)`, `l2_stdev / 2`, `l2b ~ N(0.35, 0.05)`
- `LR = 0.0005` con `lr::Warmup` de 1.000 batches y decaimiento coseno hasta `sb 100`
- Dataset: `test80` split `2024` (`2024-01`..`2024-06`, filtro `legacy` `|score| <= 10000`, `WDL = 0.0`, `NSCE_SHUFFLE_FILES=1`)
- Empaquetado final con permutación greedy Jaccard de neuronas FT (`4000` FENs: `4-chunk nonzero 69.6% → 51.4%`)

## 2. Tamaño, paridad, salud de L1 y pérdida de validación

| Métrica | Promovido (`PER1 simple1024`) | Nuevo (`PER2 v2 i8 kb1×1536`) |
|---|---:|---:|
| Formato / `w0` | `NSCEPER1` (`int16`) | `NSCEPER2` v2 (`int8`, `QA=127`, `shift=7`) |
| Tamaño raw | `1.607.752 B` (`1.570 KB`) | `1.398.388 B` (`1.366 KB`, **-13%**) |
| Tamaño `gzip -9` | `949.325 B` (`927 KB`) | `1.027.749 B` (`1.004 KB` ≈ **1,00 MB**) |
| Paridad entera (`2000` FENs) | — | **0 mismatches** (`max |int - C++| = 0`) |
| Error float vs C++ (`mean` / `p99` / `max`) | — | `4.54` / `25.19` / `184.46 cp` |
| Salud `L1` en `sb 100` (8 buckets) | — | `[14, 16, 16, 16, 16, 16, 16, 14]` (`min = 14/16`) |
| `val_loss_score` (`val_test80_50k`) | — | `0.008198` (`mae_cp_500 = 89.07`, `mae_cp_all = 136.96`) |

## 3. Velocidad (nativo AVX2 y WASM SIMD128)

Medido round-robin (mejor de 3 rondas con `bench_nets.sh`):

| Red | 4-chunks nonzero | Native walk ns (upd + eval) | Native search nps | vs ref | WASM walk ns (upd + eval) | WASM search nps | vs ref |
|---|---:|---:|---:|---:|---:|---:|---:|
| `nsceper1_simple1024_test80` | — | `285 (77 + 208)` | `1.725 k` | `100%` | `461 (92 + 369)` | `1.232 k` | `100%` |
| `nsceper2_i8_kb1_1536_sb100_v2` | `47%` | `977 (82 + 895)` | `1.196 k` | `69%` | `1.891 (95 + 1.795)` | `722 k` | `59%` |

La actualización incremental del FT (`update`) cuesta prácticamente lo mismo que en `simple1024` (`82 ns` vs `77 ns` nativo; `95 ns` vs `92 ns` WASM) gracias a `w0` en `int8` y la pila perezosa. El coste adicional está concentrado en la evaluación de la capa `L1` (`1536 → pairwise 768 → 16 → 32 → 1`).

## 4. Evolución durante el entrenamiento (`evals.md`, 200 partidas @ 20k nodos)

| Superbatch | Paridad | `L1 alive min` | Elo vs promovido (20k nodos) | Partidas |
|---:|---|---:|---:|---:|
| 10 | pass | 12/16 | `-65 ± 26` | 200 |
| 20 | pass | 13/16 | `-12 ± 24` | 200 |
| 30 | pass | 14/16 | `-2 ± 24` | 200 |
| 40 | pass | 13/16 | `+19 ± 26` | 200 |
| 50 | pass | 15/16 | `+14 ± 20` | 200 |
| 60 | pass | 15/16 | `+5 ± 30` | 200 |
| 70 | pass | 15/16 | `+28 ± 25` | 200 |
| 80 | pass | 14/16 | `+7 ± 26` | 200 |
| 90 | pass | 14/16 | `+31 ± 23` | 200 |
| 100 | pass | 14/16 | `+54 ± 26` | 200 |

## 5. Comparación final frente al motor promovido (~3100 Elo)

Matches de **400 partidas** (`openings_uho.epd`, pares repetidos con cambio de color, 1 hilo, Hash 16 MB):

| Control | Elo (`v2` vs promovido) | nElo | LOS | W / D / L | Ptnml (0–2) |
|---|---:|---:|---:|---:|---|
| **20.000 nodos/mov** | **`+41.89 ± 19.60`** | `+73.56 ± 34.05` | **`100.00%`** | `196 / 56 / 148` (`56.0%`) | `[3, 14, 138, 22, 23]` |
| **100 ms/mov (tiempo igual)** | **`+10.43 ± 12.44`** | `+28.56 ± 34.05` | **`94.99%`** | `178 / 56 / 166` (`51.5%`) | `[2, 12, 161, 22, 3]` |

## 6. Conclusión

- La cuantización `int8` del FT (`NSCEPER2` v2) junto con la inicialización anti-colapso y la permutación Jaccard funciona de principio a fin sin ninguna neurona muerta (`L1 alive = 14–16/16` en los 8 buckets) y manteniendo el presupuesto de **~1,00 MB `gzip -9`**.
- **A nodos fijos**, `nsceper2_i8_kb1_1536_sb100_v2` supera claramente al motor promovido de ~3100 Elo por **`+41.9 ± 19.6 Elo` (`LOS 100%`)**.
- **A tiempo igual (`100 ms/mov`)**, absorbe el 31% de diferencia en NPS y aun así queda por delante con **`+10.4 ± 12.4 Elo` (`LOS 95.0%`)**, incluso sin activar `UseExtras`.
