# fastchess match — st100ms_400g

- A: `i8_kb1_1536_sb100_v2` = `build-per2/nsce` + `train/candidates/nsceper2_i8_kb1_1536_sb100_v2.uci`
- B: `promoted_simple1024` = `build-per2/nsce` + `train/candidates/nsceper1_simple1024_test80.uci`
- Limit: 100 ms/move; concurrency 6; openings `openings_uho.epd` random seed 20260915
- Games play to a result (resign ±1000cp × 4, draw after move 40 |cp|<10 × 8, max 300 moves)
- Date: 2026-12-14

## Result (A − B)

```text
d2d4 e7e8 h4f3 e5d4 c3d4 c5e4 a3b5 c7c6 b5c3 e4c3 b2c3 h5h4 h2h3 b8a6 a1b1 a6c7 c3c4 c8a6 f1g1 c7e6 d4d5 e6c5 c1f4 d8f6 f4e5 f6f5 g1h2 d7d6 e5d4 f5f4 h2g1 f8e7 d5c6 f4e4 g1h2 e8f8 h1e1 e4c6 f3d2 a8e8 e2f3 c6d7 b1b6 h8h6 d4e3 h6f6 d1b1 f8g8 h2g1 d7d8 f3d5 a6c8 b6b8 d8c7 e3g5 e8f8 g5f6 e7f6 b8a8 f6c3 b1c2 c3b4 e1e3
Finished game 399 (i8_kb1_1536_sb100_v2 vs promoted_simple1024): 1-0 {White wins by adjudication}
Finished game 398 (promoted_simple1024 vs i8_kb1_1536_sb100_v2): 1-0 {White wins by adjudication}
Warning; Bestmove does not match beginning of last PV - move b7a7 from i8_kb1_1536_sb100_v2
Info; info depth 14 seldepth 23 score cp -132 nodes 23888 nps 1592533 hashfull 8 time 15 pv g7f7 d8d4 b7f3 d4c4 f7e8 c4b5 e8f7 b5b4 f3f2 c2c3 f2e3 c3b2 e3g3 a4a5 g6g5 b4b7 f7g6 a5a6 g3e5 b2a2
Position; fen rnb3nr/2pkpp1p/1p1q2pb/p2p4/P2P4/2K1B1PN/1PP1PP1P/RNQ2B1R w - - 0 1
Moves; b2b3 h6g7 c3b2 d7e8 c2c3 b8d7 b1a3 c7c6 f1g2 e7e5 d4e5 g7e5 h1d1 d6e7 h3f4 c8b7 b2a2 a8c8 a1b1 g8f6 f4d3 e5d6 c3c4 b7a6 c4d5 f6d5 g2d5 c6d5 c1b2 f7f6 d3f4 d5d4 e3d4 e8f7 d1d2 h8d8 b1d1 d6b4 f4d5 e7e6 d5b4 a5b4 a3c2 d7c5 d4c5 d8d2 d1d2 b6c5 c2e3 c5c4 d2d4 c4c3 b2c2 e6e7 a2b1 c8d8 d4d8 e7d8 b1c1 d8e7 c2d1 a6c8 d1d4 c8e6 e3d5 e6d5 d4d5 f7g7 e2e3 h7h5 h2h4 e7a7 c1c2 a7e7 c2c1 e7a7 d5d4 a7b7 c1c2 g7h6 f2f3 h6h7 d4d6 h7g7 d6d4 g7h7 d4d6 h7g7 d6d8
Finished game 397 (i8_kb1_1536_sb100_v2 vs promoted_simple1024): 1-0 {White wins by adjudication}
Finished game 400 (promoted_simple1024 vs i8_kb1_1536_sb100_v2): 1/2-1/2 {Draw by adjudication}
--------------------------------------------------
Results of i8_kb1_1536_sb100_v2 vs promoted_simple1024 (0.1/move, 1t, 16MB, openings_uho.epd):
Elo: 10.43 +/- 12.44, nElo: 28.56 +/- 34.05
LOS: 94.99 %, DrawRatio: 80.50 %, PairsRatio: 1.79
Games: 400, Wins: 178, Losses: 166, Draws: 56, Points: 206.0 (51.50 %)
Ptnml(0-2): [2, 12, 161, 22, 3], WL/DD Ratio: 13.64
--------------------------------------------------
Finished match
Total Time: 00:06:33 (hours:minutes:seconds)
```

**178-56-166**, N=400, Elo A−B **+10.4 ± 12.4**, nElo +28.6 ± 34.0, draw ratio 80.5%, pentanomial [2, 12, 161, 22, 3]
