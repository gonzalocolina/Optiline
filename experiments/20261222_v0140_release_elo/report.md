# NSCE 0.14.0 — Stockfish 18 `UCI_Elo` calibration (100 ms/move)

- **Date:** 2026-12-22
- **Engine:** `NSCE 0.14.0` (`build-per2/nsce` + `tools/configs/baseline.uci` → `nets/nsceper2_i8_kb1_1536_sb100_v2.bin`, `UseExtras=false`)
- **Conditions:** `100 ms/move`, 1 thread, Hash 16 MB, `openings_balanced.epd`, fastchess full games (`concurrency 6`)

## Results vs Stockfish 18 (`UCI_Elo`)

| Opponent | Games | W–D–L | Score | Elo (95% CI) | LOS | vs `v0.12.0` |
|---|---:|---|---:|---:|---:|---:|
| SF18 `UCI_Elo=2900` | 200 | `140–35–25` | `78.75%` | **`+227.6 ± 43.8`** | `100.00%` | `+102.6 Elo` (was `+125.0 ± 42.9`) |
| SF18 `UCI_Elo=3190` | 200 | `86–67–47` | `59.75%` | **`+68.6 ± 34.4`** | `100.00%` | `+108.7 Elo` (was `-40.1 ± 37.3`) |

## Strength Estimate

- **Maximum-likelihood logistic fit (400 games across 2900 and 3190 rungs):** **`3210 ± 40 Elo`** (`se = 20.1`, 95% CI), up **~+110 Elo** over `v0.12.0` (`3100 ± 35 Elo`).
- **Head-to-head vs `simple1024_test80` on the same v0.14 engine (400 games):** **`+41.9 ± 19.6 Elo`** at 20k nodes (`LOS 100.0%`), **`+23.5 ± 13.8 Elo`** at `100 ms/move` (`LOS 99.96%`).
