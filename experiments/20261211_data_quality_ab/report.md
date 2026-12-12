# Experimento A/B de calidad de datos (`clean` vs `legacy`, `WDL 0.0` vs `0.30`)

Fecha: 2026-12-12. Arquitectura fija: `NSCEPER2 v2 layered int8` (`kb1 × 1536`, 20 superbatches, 1,050 KB gzip).

## Comparativa de modelos
- **`legacy_wdl0`**: filtro estándar de `bullet` (`ply >= 16`, sin jaque/captura/promoción, `|score| <= 10000`), `WDL = 0.0`, 8 meses de `test80`.
- **`clean_wdl0`**: filtro restrictivo (`|score| <= 2500`, descarta finales `<= 4` piezas con `|score| < 20`, descarta tablas `score == 0 && ply >= 80`, descarta contradicciones `|score| >= 500` vs resultado), `WDL = 0.0`, 6 meses de 2024 barajados.
- **`clean_wdl30`**: igual que `clean_wdl0` con `WDL = 0.30`.

## Validation loss fuera de muestra (`val_test80_50k.jsonl`, 50,000 posiciones de `2023-11`)

| Modelo | `val_loss_score` | `val_loss_wdl` | `val_loss_wdl30` | `mae_cp_all` | `mae_cp_500` |
|---|---:|---:|---:|---:|---:|
| `legacy_wdl0` | 0.009131 | 0.073952 | **0.016008** | **144.24** | 94.40 |
| `clean_wdl0` | **0.009124** | 0.074355 | 0.016124 | 145.48 | **92.81** |
| `clean_wdl30` | 0.009220 | **0.073752** | 0.016010 | 145.46 | 95.53 |

## Resultados de Elo real (`fastchess`, 400 partidas/match, UHO, 1 hilo, Hash 16 MB)

| Emparejamiento (A vs B) | Control | Elo (A − B) | W-D-L (A) | Pentanomial |
|---|---|---:|---|---|
| **`legacy_wdl0` vs `clean_wdl0`** | 20k nodos | **`+41.0 ± 17.9`** | 186-75-139 | `[4, 11, 132, 40, 13]` |
| **`legacy_wdl0` vs `clean_wdl30`** | 20k nodos | **`+44.5 ± 18.7`** | 193-65-142 | `[3, 13, 131, 36, 17]` |
| `clean_wdl0` vs `clean_wdl30` | 20k nodos | `-4.3 ± 19.5` | 172-51-177 | `[13, 18, 141, 17, 11]` |
| `clean_wdl0` vs `clean_wdl30` | 100 ms/mov | `-5.2 ± 14.0` | 168-58-174 | `[5, 20, 153, 20, 2]` |

## Conclusión
- **El filtro `clean` pierde ~41–45 Elo en partidas reales** frente al filtro estándar `legacy` (`|score| <= 10000`), aunque sus pérdidas de validación en posiciones filtradas parezcan empatadas. Recortar `|score| > 2500` y los finales de tablas de ≤ 4 piezas impide que la red aprenda a convertir ventajas grandes y reconocer finales tablas en partidas reales.
- **`NSCE_FILTER` vuelve a `legacy` por defecto** en `train/bullet_nsce_kb_binpack.rs`.
- `WDL = 0.30` vs `0.0` es prácticamente neutro (`+4–5 ± 14–19 Elo`); se mantiene `WDL = 0.0` o `0.20` para el entrenamiento largo sobre `legacy`.
