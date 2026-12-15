# fastchess match — s2_vs_promoted_nodes20k

- A: `s2_50sb` = `build-per2/nsce` + `train/candidates/nsceper2_i8_kb1_1536_s2_50sb.uci`
- B: `promoted_simple1024` = `build-per2/nsce` + `train/candidates/nsceper1_simple1024_test80.uci`
- Limit: 20000 nodes/move; concurrency 6; openings `openings_uho.epd` random seed 20260915
- Games play to a result (resign ±1000cp × 4, draw after move 40 |cp|<10 × 8, max 300 moves)
- Date: 2026-12-15

## Result (A − B)

```text
- 0 1
Moves; e3h6 g8h6 b2b3 h6f5 e2e3 c7c5 b1a3 b8c6 c3b2 c5d4 e3d4 f5d4 c2c3 d4e6 f1g2 e6c5 c1d2 c8a6 d2d5 d6d5 g2d5 a8d8 a1d1 d7c7 d5c4 a6c4 a3c4 h7h6 h3f4 e7e6 b2c2 h8e8 h1f1 e8h8 f1e1 h8g8 d1d8 g8d8 e1e3 d8d7 f4d3 d7d3 e3d3 c5d3 c2d3 g6g5 d3e4 f7f6 f2f3 h6h5 f3f4 g5f4 g3f4 f6f5 e4d3 h5h4 h2h3 c6e7 c4e5 c7b8 c3c4 b8b7 d3c2 b7c8 c2d3 c8b7 d3d4 e7c6 e5c6 b7c6 d4e5 c6d7 e5f6 d7d6 f6g5 e6e5 g5f5 e5f4 f5f4 d6c5 f4g4 c5b4 g4h4 b4b3 h4g5 b3c4 h3h4 b6b5 a4b5 a5a4 b5b6 a4a3 b6b7 a3a2 b7b8q a2a1q b8f4 c4b3 f4f3 b3c2 f3f5 c2d2 f5d7 d2c1 d7c6 c1d2 c6d5 d2c2 d5f5 c2d2 f5d5 d2c2 d5c5 c2b3 c5b5 b3c2 b5c5 c2b3 c5b5 b3c2 b5c4 c2d2 c4c5 a1g7 g5f4 d2d1 c5d6 d1c1 d6c5 c1b1 c5e5 g7h6 f4g4 h6g6 g4f3 g6d3 f3f4 d3f1 f4g4 f1g2 e5g3 g2e4 g4g5 e4e7 g5h6 b1a2 g3g8 a2a3 h4h5 e7f6 g8g6 f6f4 h6h7 f4e5 h5h6 e5e7 h7g8 e7d8 g8g7 d8e7 g6f7 e7g5 g7h7 g5d8 f7e6 d8d3 h7g7 d3g3 g7f8 g3f4 f8e8 f4b8 e8e7 b8c7 e7f6 c7f4 f6g6 f4g3 g6f7 g3h2 e6a6 a3b2 a6f6 b2a2 f6e6 a2b2 e6b6 b2a3 f7e7 h2c2 e7f6 c2h7 b6e3 a3a2 e3f2 a2a1 f2g1 a1a2 g1g6 h7h8 f6f7 h8b8 g6c2 a2a1 c2c3 a1a2 c3c4 a2b2 h6h7 b8b7 f7g6 b7g2 g6f6 g2f3 f6g5 f3g3 c4g4 g3e5 g4f5 e5g3 g5h5 g3h2 h5g6 h2g3 g6f6 g3d6 f6f7 d6c7 f7e8 c7b8 e8d7 b8b7 d7d6 b7b6 d6e7 b6c7 f5d7 c7e5 e7f7 e5f4 f7e6 f4g4 e6e7 g4b4 e7f6 b4f4 d7f5 f4d6 f5e6 d6f4 f6g6 f4g3 g6f7 g3c7 e6e7 c7c4 f7g6 c4g4 e7g5 g4e4 g5f5 e4g2 g6f7 g2b7 f7g8 b7b8 f5f8 b8b3 g8h8 b3b6 f8e7 b6b8 h8g7 b8g3 g7f7 g3b3 e7e6 b3b7 f7g6 b7g2 g6h6 g2h2 h6g7 h2c7 e6f7 c7g3
Finished game 399 (s2_50sb vs promoted_simple1024): 1/2-1/2 {Draw by fifty moves rule}
--------------------------------------------------
Results of s2_50sb vs promoted_simple1024 (20000 nodes, 1t, 16MB, openings_uho.epd):
Elo: 38.37 +/- 18.44, nElo: 71.49 +/- 34.05
LOS: 100.00 %, DrawRatio: 68.00 %, PairsRatio: 2.76
Games: 400, Wins: 198, Losses: 154, Draws: 48, Points: 222.0 (55.50 %)
Ptnml(0-2): [3, 14, 136, 30, 17], WL/DD Ratio: 67.00
--------------------------------------------------
Finished match
Total Time: 00:01:15 (hours:minutes:seconds)
```

**198-48-154**, N=400, Elo A−B **+38.4 ± 18.4**, nElo +71.5 ± 34.0, draw ratio 68.0%, pentanomial [3, 14, 136, 30, 17]
