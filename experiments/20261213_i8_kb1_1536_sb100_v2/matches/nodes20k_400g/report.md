# fastchess match — nodes20k_400g

- A: `i8_kb1_1536_sb100_v2` = `build-per2/nsce` + `train/candidates/nsceper2_i8_kb1_1536_sb100_v2.uci`
- B: `promoted_simple1024` = `build-per2/nsce` + `train/candidates/nsceper1_simple1024_test80.uci`
- Limit: 20000 nodes/move; concurrency 6; openings `openings_uho.epd` random seed 20260915
- Games play to a result (resign ±1000cp × 4, draw after move 40 |cp|<10 × 8, max 300 moves)
- Date: 2026-12-14

## Result (A − B)

```text
7 b8c8 h7h2 c8d8 h2f2 d8c7 c1b2 c7b7 b2h8 b7a7 f2f6 b6c8 f6h6 a7b7
Warning; Bestmove does not match beginning of last PV - move e1d2 from i8_kb1_1536_sb100_v2
Info; info depth 41 seldepth 2 score cp 1 nodes 15518 nps 2216857 hashfull 9 time 7 pv h8a1
Position; fen r1bq2nr/2ppkBp1/1pn4p/p1P1p3/1P2P3/PQ3P2/3P2PP/RNB1K1bR w KQ - 0 1
Moves; h1g1 b6c5 f7g6 d8f8 b4b5 c6d4 b3d5 f8f4 d5a8 f4h2 e1f1 e7d8 b1c3 g8e7 g6f5 a5a4 c1b2 d4f5 e4f5 d7d6 c3e2 e7f5 a8e4 g7g5 f1f2 f5h4 b5b6 c7b6 e4c6 d8e7 e2g3 h8f8 g3f1 h2f4 f1e3 e7e6 c6d5 e6e7 d5c6 e7e6 g1h1 c8d7 c6d5 e6e7 d5b7 e7e6 f2g1 h6h5 a1f1 b6b5 h1h3 b5b4 f1f2 b4b3 f2e2 f8e8 d2d3 e8f8 b7b6 f8f6 b6b7 f6f7 e3d5 f4f5 e2e3 f7g7 h3g3 h4g6 e3e4 h5h4 g3g4 h4h3 d5e3 f5f8 g4g5 e6f6 f3f4 f8c8 b7c8 d7c8 g2h3 g6f4 g5g7 f4h3 g1f1 f6g7 e3c4 c8a6 e4h4 a6c4 d3c4 h3g5 f1e2 g7g6 h4h1 g6f6 e2d3 g5e6 h1h6 f6e7 h6h7 e7d8 d3d2 d8c8 h7h8 c8c7 d2c3 e6f4 h8h7 c7c8 h7f7 f4e6 b2c1 e5e4 f7e7 e6c7 e7e4 c8b7 e4e1 b7c6 e1g1 c7a8 g1g7 a8b6 g7h7 b6c8 h7h6 c6c7 h6h1 c8b6 c3d3 c7b7 c1b2 b7b8 b2c3 b8c8 h1h6 c8d7 c3g7 d7c7 h6h1 c7b7 h1g1 b6c8 g7b2 c8b6 g1f1 b6d7 b2c3 b7c8 f1g1 c8c7 c3h8 d7b6 g1h1 c7d8 h8c3 b6d7 h1h8 d8c7 h8h6 c7c6 h6e6 d7b6 e6e7 b6d7 c3b2 c6c7 e7h7 c7d8 h7h8 d8c7 h8h7 c7c8 b2g7 c8c7 g7c3 c7d8 h7h6 d8e7 c3b2 d7b6 h6h2 e7d8 h2h1 b6d7 h1h8 d8c7 h8h6 d7b6 h6h7 c7b8 b2c1 b8c8 h7h8 c8c7 h8h1 c7b8 h1h7 b8c8 h7h2 c8d8 h2f2 d8c7 c1b2 c7b7 b2h8 b7a7 f2f6 b6c8 f6h6 a7b7 d3d2 c8b6 d2e1 b7c6
Finished game 395 (i8_kb1_1536_sb100_v2 vs promoted_simple1024): 1/2-1/2 {Draw by fifty moves rule}
--------------------------------------------------
Results of i8_kb1_1536_sb100_v2 vs promoted_simple1024 (20000 nodes, 1t, 16MB, openings_uho.epd):
Elo: 41.89 +/- 19.60, nElo: 73.56 +/- 34.05
LOS: 100.00 %, DrawRatio: 69.00 %, PairsRatio: 2.65
Games: 400, Wins: 196, Losses: 148, Draws: 56, Points: 224.0 (56.00 %)
Ptnml(0-2): [3, 14, 138, 22, 23], WL/DD Ratio: 12.80
--------------------------------------------------
Finished match
Total Time: 00:01:19 (hours:minutes:seconds)
```

**196-56-148**, N=400, Elo A−B **+41.9 ± 19.6**, nElo +73.6 ± 34.0, draw ratio 69.0%, pentanomial [3, 14, 138, 22, 23]
