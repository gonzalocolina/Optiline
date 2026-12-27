# Fase 0 — Baseline Real en WASM SIMD128 y Auditoría OOD (2026-12-27)

## 1. Tamaño (`gzip -9`) y NPS (5 posiciones × 1s/pos, Hash 64)

| Motor | Tamaño `gzip -9` | Avg Depth | NPS (1T) | NPS vs SF19-Lite ST |
|---|---:|---:|---:|---:|
| **Optiline v2 Native AVX2 (1T)** | — | 22.20 | 1,506,543 | 170.8% |
| **Optiline v2 WASM ST (1T)** (`v0.14.0`) | **1.01 MiB** (`1,061,620 B`) | 20.60 | **825,931** | **93.7%** |
| **Optiline v3 WASM ST (1T)** (`audit_sb36`) | **0.88 MiB** (`919,644 B`) | 21.00 | **747,112** | **84.7%** |
| **SF19-Lite WASM ST (1T)** (`stockfish@19.0.2`) | **1.16 MiB** (`1,213,047 B`) | 19.00 | **881,881** | 100.0% |
| **SF19-Lite WASM MT (2T)** (`stockfish@19.0.2`) | **1.13 MiB** (`1,182,584 B`) | 22.40 | 2,000,986 (2T) | — |
| **SF19-Full WASM ST (1T)** (`stockfish@19.0.2`) | **75.5 MiB** (`79,167,115 B`) | 19.40 | 533,168 | 60.5% |
| **SF18 Native AVX2 (1T)** | — | 22.80 | 1,153,305 | — |

- **Paridad WASM SIMD128 (`per2_ref.py`, N=200):** `int_mismatches = 0`, `max_abs_int_minus_cpp = 0` tanto en `v2` como en `v3`.
- **Nota MT WASM en Node.js:** Emscripten `-pthread` con `std::getline(std::cin)` bloquea el hilo principal JS; para ejecutar `Optiline` multi-hilo en Node/navegador se necesita un puente JS `readline -> ccall` (como `stockfish-19-lite.js`), quedando pendiente si se abre pista MT WASM.

## 2. Match Baseline Real en WASM (400 partidas, tiempo fijo `100 ms/mov`, 1T, Hash 64, `openings_uho.epd`)

| A vs B | Partidas | W-L-D | Score | Elo (A − B) | nElo | Ptnml(0-2) |
|---|---:|---|---:|---:|---:|---|
| **Optiline-v2-WASM** vs **SF19-Lite-WASM** | 400 | `122-216-62` | `38.25%` | **`-83.2 ± 17.3`** | `-170.4 ± 34.1` | `[21, 52, 127, 0, 0]` |

- **Conclusión Fase 0.1:** La brecha exacta contra **Stockfish 19 Lite WASM** a igual tiempo y 1 hilo es de **`-83.2 ± 17.3` Elo** (siendo Optiline **151 KB gzip más pequeño** y al **93.7% de su NPS**).

## 3. Auditoría de Solapamiento de Datasets vs OOD (`dataset_overlap_audit.json`)

| Dataset de entrenamiento | Conjunto evaluado | Chunks compartidos | % Solapamiento | Estado |
|---|---|---:|---:|---|
| `mix_2026_pure_sf.binpack` | `ltc-2026-11-c.v6.binpack` | `768 / 768` | **100.0%** | **CONTAMINADO** |
| `mix_2026_bt4_ltc.binpack` | `ltc-2026-11-c.v6.binpack` | `399 / 768` | **52.0%** | **CONTAMINADO** |
| `mix_2026_pure_sf.binpack` | `test80-2023-11` (`val_test80_50k.jsonl`) | `0 / 6797` | **0.0%** | **LIMPIO** |
| `mix_2026_pure_sf.binpack` | `test80-2023-12` | `0 / 7527` | **0.0%** | **LIMPIO** |
| `mix_2026_bt4_ltc.binpack` | `test80-2023-11` (`val_test80_50k.jsonl`) | `0 / 6797` | **0.0%** | **LIMPIO** |

- **Acción:** Nunca usar `ltc-2026-11-c` como OOD para modelos entrenados en `mix_2026_*`; excluir `ltc-2026-11-c` de futuros mixes y usar `test80-2023-11` / `test80-2023-12` como OOD limpio.
