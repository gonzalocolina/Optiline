# fastchess match — s2_vs_sb100_nodes20k

- A: `s2_50sb` = `build-per2/nsce` + `train/candidates/nsceper2_i8_kb1_1536_s2_50sb.uci`
- B: `sb100_v2` = `build-per2/nsce` + `train/candidates/nsceper2_i8_kb1_1536_sb100_v2.uci`
- Limit: 20000 nodes/move; concurrency 6; openings `openings_uho.epd` random seed 20260915
- Games play to a result (resign ±1000cp × 4, draw after move 40 |cp|<10 × 8, max 300 moves)
- Date: 2026-12-15

## Result (A − B)

```text
b7e7 a6b6 e7e5 b6a6 e5e6 a6b7 c4c3
Position; fen rnbq1b1r/2ppkpp1/8/ppn1p2p/7N/N1P5/PP1PBPPP/R1BQ1K1R w - - 0 1
Moves; a3b5 e7e8 d2d4 c5e6 d4d5 e6c5 b2b4 a5b4 c3b4 c7c6 d5c6 d7c6 d1d8 e8d8 c1g5 f8e7 b5d6 e7g5 d6f7 d8c7 b4c5 g5h4 f7h8 b8d7 g2g3 h4e7 a2a4 d7c5 f1g2 c8e6 h8g6 e7f6 h1d1 h5h4 g3h4 c5b3 a1a3 b3d4 e2d3 e6d5 g2f1 a8a5 h4h5 e5e4 d3e2 d4e2 f1e2 d5c4 e2e3 f6b2 a3a1 b2a1 d1a1 a5h5 h2h4 c4f7 a1g1 c7d6 g6f4 h5h4 g1g7 f7c4 a4a5 d6c5 e3e4 c5b4 g7a7 h4h2 f2f3 h2h8 f4d3 c4d3 e4d3 h8f8 d3e4 f8e8 e4f5 e8f8 f5g4 f8g8 g4f5 g8f8 f5e4 f8e8 e4d4 c6c5 d4d3 c5c4 d3c2 e8f8 f3f4 f8f4 a7b7 b4a5 c2c3
Finished game 394 (sb100_v2 vs s2_50sb): 1/2-1/2 {Draw by adjudication}
Warning; Bestmove does not match beginning of last PV - move d4e4 from sb100_v2
Info; info depth 11 seldepth 17 score cp 114 nodes 14191 nps 1576777 hashfull 3 time 9 pv d4c4 d7c6 g8e8 g1g7 e8e6 c6d7 e6h6 g7g2 c4d5 g2d2 d5e4 d2b2 h6h7 d7e6 h7c7
Position; fen rnb3nr/2pkpp1p/1p1q2pb/p2p4/P2P4/2K1B1PN/1PP1PP1P/RNQ2B1R w - - 0 1
Moves; e3h6 g8h6 b2b3 h6f5 e2e3 e7e5 c3b2 c8b7 b1c3 d7e8 c1d2 e5e4 f2f3 e4f3 a1e1 d6b4 h3g5 f5d6 g5f3 b8d7 f1d3 d6e4 d3e4 d5e4 f3e5 d7e5 d4e5 b4e7 e1d1 a8d8 d2d8 e7d8 d1d8 e8d8 h1f1 d8e7 f1f6 h8d8 c3b5 d8d7 g3g4 b7d5 h2h4 d5e6 g4g5 e6h3 f6c6 e7d8 b5d4 d7e7 c6f6 d8e8 d4b5 h3e6 b2c3 e7d7 b5d4 e8e7 d4e6 f7e6 h4h5 g6h5 f6h6 e7e8 h6h5 e8d8 c3c4 d7d2 h5h7 d2c2 c4d4 c2g2 h7g7 g2g4 g5g6 d8c8 g7g8 c8d7 g6g7 g4g1
Finished game 398 (sb100_v2 vs s2_50sb): 1/2-1/2 {Draw by adjudication}
Finished game 400 (sb100_v2 vs s2_50sb): 1/2-1/2 {Draw by adjudication}
--------------------------------------------------
Results of s2_50sb vs sb100_v2 (20000 nodes, 1t, 16MB, openings_uho.epd):
Elo: -1.74 +/- 16.16, nElo: -3.66 +/- 34.05
LOS: 41.65 %, DrawRatio: 74.50 %, PairsRatio: 0.82
Games: 400, Wins: 168, Losses: 170, Draws: 62, Points: 199.0 (49.75 %)
Ptnml(0-2): [5, 23, 149, 15, 8], WL/DD Ratio: 11.42
--------------------------------------------------
Finished match
Total Time: 00:01:05 (hours:minutes:seconds)
```

**168-62-170**, N=400, Elo A−B **-1.7 ± 16.2**, nElo -3.7 ± 34.0, draw ratio 74.5%, pentanomial [5, 23, 149, 15, 8]
