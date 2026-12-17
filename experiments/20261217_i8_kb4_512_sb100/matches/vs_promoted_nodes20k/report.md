# fastchess match — vs_promoted_nodes20k

- A: `i8_kb4_512` = `build-per2/nsce` + `train/candidates/nsceper2_i8_kb4_512_sb100.uci`
- B: `promoted_simple1024` = `build-per2/nsce` + `train/candidates/nsceper1_simple1024_test80.uci`
- Limit: 20000 nodes/move; concurrency 6; openings `openings_uho.epd` random seed 20260915
- Games play to a result (resign ±1000cp × 4, draw after move 40 |cp|<10 × 8, max 300 moves)
- Date: 2026-12-18

## Result (A − B)

```text
00 hashfull 16 time 6 pv b4b7 a7a6 b7b3 c1g1 d5c4 a6a7 b3d3 a7a8
Position; fen rnb3nr/2pkpp1p/1p1q2pb/p2p4/P2P4/2K1B1PN/1PP1PP1P/RNQ2B1R w - - 0 1
Moves; e3h6 g8h6 b2b3 h6f5 e2e3 c7c5 g3g4 f5g7 b1a3 d7e8 f2f3 e7e5 c3b2 h7h5 h1g1 c8a6 f1a6 b8a6 a3b5 d6e7 c1f1 e8f8 a1e1 a8e8 h3f2 e5d4 e3d4 e7e1 f1e1 e8e1 g1e1 h5g4 d4c5 b6c5 f2g4 g7e6 e1d1 e6f4 d1d2 f8e7 g4e5 a6b8 b5a7 e7e6 e5d3 f4d3 d2d3 h8h2 d3c3 b8a6 a7c6 e6d6 c6a5 d5d4 a5c4 d6d5 c3d3 h2f2 d3d2 f2f3 d2e2 f3f5 c2c3 d4c3 b2c3 f5f3 c3b2 a6b4 a4a5 g6g5 e2e5 d5d4 e5g5 f3f2 b2c1 f7f5 c1d1 d4c3 a5a6 b4a6 d1e1 f2f4 c4e3 f4e4 e1f2 f5f4 e3d5 c3b3 f2f3 e4e8 f3f4 a6b4 g5g3 b3c4 d5e3 c4c3 g3g5 b4d3 f4f3 e8f8 g5f5 f8h8 f3e4 h8e8 e4f3 e8d8 f5d5 d8f8 d5f5 f8e8 f5h5 e8d8 e3d5 c3b3 d5e3 d8d4 h5f5 d3e1 f3e2 e1d3 e2f3 b3c3 f5d5 d4f4 f3g3 f4f8 d5f5 f8h8 f5g5 h8h6 g5d5 h6c6 d5d8 c6e6 g3f3 e6f6 f3g3 f6c6 g3f3 c6f6 f3g3 f6e6 g3f3 d3b4 e3d1 c3c4 d1e3 c4b3 d8d7 b4c6 d7d5 b3b4 d5g5 c6d4 f3f4 e6e8 g5e5 d4e2 f4f5 e8f8 f5e6 e2c3 e6d6 f8f2 d6c6 f2f6 c6d7 b4b5 e5e6 f6f2 e6e5 f2d2 d7e6 d2d4 e3f5 d4d2 f5d6 b5b4 d6b7 c5c4 b7a5 d2d3 a5c6 b4a4 e5a5 a4b3 c6e5 d3d8 e6e7 d8d4 e5c4 b3c4 a5a8 d4d5 e7e6 c4d4 a8b8 d5e5 e6d6 c3e4 d6c6 e5e6 c6c7 e6g6 b8b6 g6g2 c7d8 g2g7 b6b5 g7a7 b5b6 a7g7 b6b4 d4d5 b4b6 e4d6 b6b2 d6c4 b2a2 d5e6 a2e2 e6d6 e2e1 g7d7 d8e8 d7g7 e1h1 c4e5 e8f8 g7f7 f8e8 f7e7 e8f8 e7f7 f8g8 d6e6 h1h6 e6d5 h6h2 f7a7 g8f8 e5g6 f8e8 d5e6 e8d8 g6e5 h2h1 e5f7 d8c8 f7d6 c8b8 a7b7 b8a8 b7b4 a8a7 e6d5 h1c1
Finished game 399 (i8_kb4_512 vs promoted_simple1024): 1/2-1/2 {Draw by fifty moves rule}
--------------------------------------------------
Results of i8_kb4_512 vs promoted_simple1024 (20000 nodes, 1t, 16MB, openings_uho.epd):
Elo: -9.56 +/- 19.02, nElo: -17.13 +/- 34.05
LOS: 16.20 %, DrawRatio: 66.00 %, PairsRatio: 0.70
Games: 400, Wins: 161, Losses: 172, Draws: 67, Points: 194.5 (48.62 %)
Ptnml(0-2): [9, 31, 132, 18, 10], WL/DD Ratio: 13.67
--------------------------------------------------
Finished match
Total Time: 00:01:05 (hours:minutes:seconds)
```

**161-67-172**, N=400, Elo A−B **-9.6 ± 19.0**, nElo -17.1 ± 34.0, draw ratio 66.0%, pentanomial [9, 31, 132, 18, 10]
