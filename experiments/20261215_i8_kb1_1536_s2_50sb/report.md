# Fase 2 (`cosine warm restart`, +50 superbatches) — `i8 kb1 × 1536`

- **Fecha:** 2026-12-15 (14 h 25 min en AMD Radeon 680M / ROCm)
- **Inicio:** `NSCE_INIT_CKPT=train/bullet_checkpoints_i8_kb1_1536_sb100_v2/nsce-100`
- **Calendario:** 50 superbatches adicionales (`sb 101..150` totales), `LR = 0.00015 → 3.65e-7` (coseno + warmup 500 batches), mismos datos (`test80 2024`, filtro `legacy`)
- **Red final:** `nets/nsceper2_i8_kb1_1536_s2_50sb.bin` (`1.398.388 B` raw, `1.014.200 B` `gzip -9`, `0` mismatches enteros, `L1 alive min = 15/16`)

## 1. Evolución de `val_loss` (50.000 posiciones fuera de muestra)

| Hito | `val_loss_score` | `val_loss_wdl` | `mae_cp_500` | `L1 alive min` | Elo watcher (200g, 20k) |
|---|---:|---:|---:|---:|---:|
| `sb 100` (fin Fase 1) | `0.008198` | `0.072707` | `89.07` | `14/16` | `+54 ± 26` |
| `s2 sb 10` (`110` tot.) | `0.008514` | `0.072967` | `91.26` | `14/16` | `+3 ± 23` |
| `s2 sb 20` (`120` tot.) | `0.008365` | `0.072759` | `90.27` | `15/16` | `+35 ± 25` |
| `s2 sb 30` (`130` tot.) | `0.008357` | `0.072753` | `90.32` | `15/16` | `+28 ± 25` |
| `s2 sb 40` (`140` tot.) | `0.008227` | `0.072646` | `90.09` | `15/16` | `+33 ± 27` |
| `s2 sb 50` (`150` tot.) | `0.008189` | `0.072632` | `89.46` | `15/16` | `+14 ± 24` |

## 2. Matches de 400 partidas (20.000 nodos/mov)

| Match | Elo (A − B) | nElo | LOS | W / D / L | Ptnml (0–2) |
|---|---:|---:|---:|---:|---|
| **`s2_50sb` vs `sb100_v2`** | **`-1.74 ± 16.16`** | `-3.66 ± 34.05` | `41.65%` | `168 / 62 / 170` (`49.75%`) | `[5, 23, 149, 15, 8]` |
| **`s2_50sb` vs `promoted_simple1024`** | **`+38.37 ± 18.44`** | `+71.49 ± 34.05` | `100.00%` | `198 / 48 / 154` (`55.50%`) | `[3, 14, 136, 30, 17]` |

## 3. Conclusión

La arquitectura `NSCEPER2` v2 `int8 layered kb1 × 1536` **ha tocado techo claramente alrededor de los 100 superbatches** (`val_loss_score ≈ 0.00819`, `+40 Elo` a nodos fijos y `+10 Elo` a tiempo igual frente al motor promovido de ~3100 Elo). Añadir 50 superbatches más con warm restart produce una diferencia estadísticamente indistinguible de cero (`-1.7 ± 16.2 Elo` directo, `-0.000009` en `val_loss`). Se conserva `nets/nsceper2_i8_kb1_1536_sb100_v2.bin` como la mejor red de esta serie (además pasa el gate `float_max_cp <= 200` con `184.5 cp` frente a `217.5 cp` de `s2_50sb`).
