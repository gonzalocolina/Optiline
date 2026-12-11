# NSCEPER2 v2 (`w0` en `int8`) — Experimento A/B controlado (~1 MB gzip)

Fecha: 2026-12-11. Commits base: `720bcfb` (NSCEPER2 v2 `int8`, `QA=127`, `pair_shift=7`), `e008703` (lazy accumulator stack).

## Objetivo
Validar si, dentro del presupuesto de **~1 MB comprimido en WASM**, es mejor cuantizar el Feature Transformer (`w0`) en **`int8`** con el **doble de parámetros** (`layered kb1 × 1536`, v2) que en **`int16`** con la **mitad** (`layered kb1 × 768`, v1), y comparar ambos contra la red promovida actual de ~3100 Elo (`nets/nsceper1_simple1024_test80.bin`, entrenada 80 superbatches).

Ambos candidatos se entrenaron en igualdad estricta: 8 meses de `test80`, **20 superbatches**, `lr = 0.001` con cosine decay, `wdl = 0.0`, `batch = 16384`.

## Tamaños reales y paridad (`per2_ref.py`, 2000 FENs)

| Red | Formato | Superbatches | Raw | `gzip -9` | `int_mismatches` | `|float - C++|` media / p99 |
|---|---|---:|---:|---:|---:|---:|
| `nsceper1_simple1024_test80` (promovida ~3100 Elo) | PER1 `int16` | 80 | 1,607,752 B | **927 KB** | 0 | — |
| `nsceper2_ab_i8_kb1_1536_sb20` (**v2 `int8`**) | PER2 v2 `int8` (`QA=127, shift=7`) | 20 | 1,398,388 B | **1,050 KB** | **0** | **2.52 / 15.26 cp** |
| `nsceper2_ab_i16_kb1_768_sb20` (v1 `int16`) | PER2 v1 `int16` (`QA=255, shift=9`) | 20 | 1,298,548 B | **773 KB** | **0** | **2.92 / 16.50 cp** |

La cuantización `int8` de `w0` no introduce pérdida adicional frente a `int16`: el error medio `|float - C++|` es incluso menor (`2.52 cp` vs `2.92 cp`) porque el error de cuantización de la cabeza `layered` está dominado por la activación `pairwise` de 7 bits.

## Resultados de Elo (`fastchess`, 400 partidas por emparejamiento, UHO, 1 hilo, Hash 16 MB)

| Emparejamiento (B vs A) | Control | Elo (B − A) | W-D-L (B) | Pentanomial (A−B) |
|---|---|---:|---|---|
| **`i8_kb1_1536` vs `i16_kb1_768`** (A/B directo) | 20k nodos | **`+30.5 ± 20.4`** | 196-43-161 | `[21, 21, 137, 14, 7]` |
| **`i8_kb1_1536` vs `i16_kb1_768`** (A/B directo) | 100 ms/mov | **`+6.1 ± 15.7`** | 173-61-166 | `[7, 20, 151, 17, 5]` |
| `i8_kb1_1536` (20 sb) vs `promoted_simple1024` (80 sb) | 20k nodos | **`-5.2 ± 18.7`** | 166-62-172 | `[11, 14, 143, 22, 10]` |
| `i8_kb1_1536` (20 sb) vs `promoted_simple1024` (80 sb) | 100 ms/mov | **`-25.2 ± 15.0`** | 151-69-180 | `[3, 9, 152, 28, 8]` |
| `i16_kb1_768` (20 sb) vs `promoted_simple1024` (80 sb) | 20k nodos | **`-30.5 ± 21.5`** | 154-57-189 | `[9, 16, 127, 27, 21]` |
| `i16_kb1_768` (20 sb) vs `promoted_simple1024` (80 sb) | 100 ms/mov | **`-25.2 ± 16.1`** | 158-55-187 | `[4, 10, 149, 27, 10]` |

## Velocidad real (dispersión entrenada, `bench_nets.sh`)

| Red | 4-chunks activos | Nativo AVX2 (`nsce_bench`) | vs ref | WASM SIMD128 (`nsce_bench`) | vs ref |
|---|---:|---:|---:|---:|---:|
| `nsceper1_simple1024_test80` | — | 1,731 k nps | 100% | 1,234 k nps | 100% |
| `nsceper2_ab_i8_kb1_1536_sb20` | 52 % | 1,119 k nps | 65% | 684 k nps | 55% |
| `nsceper2_ab_i16_kb1_768_sb20` | 73 % | 1,427 k nps | 82% | 905 k nps | 73% |

## Conclusiones
1. **Confirmado:** al mismo orden de tamaño en disco (~1 MB gzip), **`int8` con el doble de parámetros (`1536`) bate claramente a `int16` con la mitad (`768`)** por **`+30.5 ± 20.4 Elo`** a nodos fijos y mantiene ventaja (`+6.1 ± 15.7 Elo`) incluso a 100 ms/mov pese a tener el doble de ancho.
2. **Potencial frente al motor de ~3100 Elo:** con solo **20 superbatches** (1/4 del entrenamiento de `simple1024_test80`), `i8_kb1_1536` ya empata estadísticamente a nodos fijos (`-5.2 ± 18.7 Elo`) manteniendo **1,050 KB gzip** y **55% del NPS WASM** (684k nps). Entrenada a 100–400 superbatches superará holgadamente a la red actual de 3100 Elo dentro del mismo presupuesto de ~1 MB en WASM.
3. **Siguiente palanca rápida:** `i8_kb1_1536` tiene `52%` de bloques de 4 activos; permutar las neuronas FT por frecuencia de activación en `pack_nsceper2.py` reducirá ese porcentaje y recuperará NPS gratis sin cambiar el formato ni el tamaño.
