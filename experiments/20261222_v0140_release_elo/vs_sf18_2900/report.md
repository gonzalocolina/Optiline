# fastchess match — vs_sf18_2900

- A: `nsce_0140` = `build-per2/nsce` + `tools/configs/baseline.uci`
- B: `sf18_2900` = `third_party/stockfish/stockfish-18` + `tools/configs/sf18_elo2900.uci`
- Limit: 100 ms/move; concurrency 6; openings `openings_balanced.epd` random seed 20260915
- Games play to a result (resign ±1000cp × 4, draw after move 40 |cp|<10 × 8, max 300 moves)
- Date: 2026-12-22

## Result (A − B)

```text
d4 b7c6 f6g7 c6b7 d4e5 b7c6 g7h7 c6b7 e5d4 b7c6 h7g7 c6b7 d4e3 b7c6 g7h6 c6b7 e3d4 b7c6 h6g5 c6b7 d4f2 b7c6 g5h6 c6b7 f2e1 b7c6 e1c3 c6b7 c3e1 b7c6 e1b4 c6b7 h6g5 b7c6 b4d2 c6b7 g5f6 b7c6 d2b4 c6b7 b4d2 b7c6 d2f4 c6b7 f4e3 b7c6 e3g1 c6b7 g1f2 b7c6 f6g5 c6b7 f2d4 b7c6 g5f6 c6b7 f6g5 b7c6 d4e5 c6b7 e5g3 b7c6 g5f6 c6b7 g3f4 b7c6 f4g3 c6b7 g3f4 b7c6 f6g7 c6b7 f4h6 b7c6 h6f4 c6b7 f4e3 b7c6 g7f6 c6b7 e3f2 b7c6 f2e3 c6b7 h3h4 b7c6 e3f4 c6b7 f4d2 b7c6 d2e3 c6b7 e3d4 b7c6 d4e5 c6b7 f6g5 b7c6 e5c3 c6b7 c3g7 b7c6 g5f6 c6d7 g7h6 d7c6 h6d2 c6b7 d2e1 b7c6 f6g5 c6b7 e1g3 b7c6 g3f2 c6b7 g5f6 b7c6 f2e1 c6b7 e1d2 b7c6 f6g5 c6b7 d2c1 b7c6 g5f6 c6b7 c1f4 b7c6 f4d2 c6b7 f6g5 b7c6 d2b4 c6b7 b4d2 b7c6 d2e3 c6b7 e3c1 b7c6 c1b2 c6b7 b2g7 b7c6 g7d4 c6b7 d4e3 b7c6 e3d2 c6b7 d2f4 b7c6 f4e3 c6b7 e3d4 b7c6 d4g7 c6b7 g7h6 b7c6 h6f8 c6b7 f8h6 b7c6 g5f6 c6b7 h6f4 b7c6 f4h6 c6b7 h6f8 b7c6 f8d6 c6b7 d6c7 b7c6 c7f4 c6b7 f6g5 b7c6 f4g3 c6b7 c5c6 b7c6 g3f4 c6b7 g5h6 b7c8 f4d6 c8b7 d6e5 b7c6 e5f4 c6b7 f4e3 b7b8 e3c5 b8b7 h6g5 b7c6 g5f6 c6b7 f6e5 b7c8 e5d4 h5d1 c5d6 d1g4 d6f4 g4d1 d4d3 c8b7 f4d6 d1g4 d6b4 g4h5 d3d4 h5f3 b4e7 f3g4 d4e3 b7b8 e7c5 b8a8 e3d2 g4h5 c5f2 a8b8 f2g3 b8b7 g3d6 b7c8 d6e7 c8b8 e7c5 h5g4 c5e3 b8a8 e3c5 g4f3 c5f8 f3h5 f8h6 h5g4 h6f4 g4h5 d2c2 h5f3 f4e3 f3e4 c2c3 e4f3 c3d4 f3h5 e3h6 h5e2 h6f8 e2d1 f8d6 d1h5 d4d3 a8b7 d3d2 b7c8 d6b4 c8b7 b4e7 b7b8 d2e3 h5d1 e7f8 b8c8 e3f4 d1h5 f4e3 h5g4 f8a3 g4d1 h4h5 d1h5 e3f4 c8b8 f4g5 b8c8 a3b2 h5d1 g5g6 d1g4 g6f6 c8b7 b2e5
Finished game 189 (nsce_0140 vs sf18_2900): 1/2-1/2 {Draw by adjudication}
--------------------------------------------------
Results of nsce_0140 vs sf18_2900 (0.1/move, 1t, 16MB, openings_balanced.epd):
Elo: 227.56 +/- 43.84, nElo: 331.24 +/- 48.15
LOS: 100.00 %, DrawRatio: 24.00 %, PairsRatio: 37.00
Games: 200, Wins: 140, Losses: 25, Draws: 35, Points: 157.5 (78.75 %)
Ptnml(0-2): [0, 2, 24, 31, 43], WL/DD Ratio: 23.00
--------------------------------------------------
Finished match
Total Time: 00:07:45 (hours:minutes:seconds)
```

**140-35-25**, N=200, Elo A−B **+227.6 ± 43.8**, nElo +331.2 ± 48.1, draw ratio 24.0%, pentanomial [0, 2, 24, 31, 43]
