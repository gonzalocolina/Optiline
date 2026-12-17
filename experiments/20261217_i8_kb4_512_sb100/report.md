# `NSCEPER2` v2 (`w0` int8) `layered kb4 × 512` — 100 superbatches

- **Fecha:** 2026-12-17 (10 h 47 min en AMD Radeon 680M / ROCm)
- **Red empaquetada:** `nets/nsceper2_i8_kb4_512_sb100.bin` (`sha256: c287e83b0f746c04edcd878ce62eeed48c72ae18991e2d293c13d572049fc7cc`)
- **Hipótesis evaluada:** sacrificar anchura del FT (`1536 → 512`) para ganar 4 buckets de rey (`kb4` con factoriser) y recuperar casi el 100% del NPS de `simple1024` manteniendo un tamaño cercano a ~1 MB.

## 1. Comparativa frente a `i8 kb1 × 1536` y al promovido (~3100 Elo)

| Red | Raw | `gzip -9` | `val_loss_score` (50k) | Native NPS | WASM NPS | Elo vs promovido (20k nodos) | Elo vs promovido (`100 ms/mov`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `PER1 simple1024_test80` | `1.570 KB` | `927 KB` | — | `1.725 k` (100%) | `1.208 k` (100%) | `0` | `0` |
| **`PER2 v2 i8 kb1 × 1536` (`sb100_v2`)** | **`1.366 KB`** | **`1.004 KB`** | **`0.008198`** | `1.202 k` (70%) | `722 k` (60%) | **`+41.9 ± 19.6`** (`LOS 100%`) | **`+10.4 ± 12.4`** (`LOS 95%`) |
| `PER2 v2 i8 kb4 × 512` (`sb100`) | `1.620 KB` | `1.269 KB` | `0.009080` | **`1.686 k` (98%)** | **`1.070 k` (89%)** | `-9.6 ± 19.0` (`LOS 16%`) | `-6.1 ± 14.9` (`LOS 21%`) |

### Match directo a tiempo igual (`100 ms/mov`, 400 partidas)

- **`i8_kb4_512` vs `i8_kb1_1536_sb100_v2`:** **`-31.35 ± 13.47 Elo`** (`nElo: -79.73 ± 34.05`, **`LOS: 0.00%`**, `154 W / 56 D / 190 L`, `Ptnml: [6, 33, 153, 7, 1]`).

## 2. Paridad y salud durante el entrenamiento

- Paridad exacta: `int_mismatches = 0` en 2.000 FENs (`float_minus_cpp_mean = 3.24 cp`, `p99 = 18.04 cp`, `max = 120.28 cp`).
- Salud de `L1`: `l1_alive_min = 14/16` en `sb 100` (ningún bucket colapsado en toda la carrera).
- Permutación Jaccard (`4000` FENs): `4-chunk nonzero 87.3% → 72.1%`.

## 3. Conclusión

A igualdad de presupuesto de archivo (~1 MB `gzip -9`), **la anchura del FT (`kb1 × 1536`) domina claramente a dividir el FT en 4 buckets estrechos (`kb4 × 512`)**:
- `kb4 × 512` cumplió exactamente la promesa de velocidad (`98%` NPS nativo y `89%` WASM), pero `FT = 512` (`256` unidades tras `pairwise`) pierde demasiada capacidad representativa (`val_loss = 0.009080` vs `0.008198`, `-51 Elo` a nodos fijos) y pesa un 26% más en `gzip -9` (`1.269 KB` vs `1.004 KB`).
- **`nsceper2_i8_kb1_1536_sb100_v2.bin`** se consolida como la ganadora indiscutible (`+31.4 ± 13.5 Elo` sobre `kb4 × 512` a tiempo igual y `+10.4 ± 12.4 Elo` sobre el promovido de ~3100 Elo). El siguiente paso de alto impacto es acelerar la evaluación `L1` de `kb1 × 1536` (que consume `892 ns` de los `975 ns` por nodo) para convertir más de sus `+42 Elo` a nodos fijos en Elo neto a tiempo igual.
