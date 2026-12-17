# fastchess match — vs_promoted_st100ms

- A: `i8_kb4_512` = `build-per2/nsce` + `train/candidates/nsceper2_i8_kb4_512_sb100.uci`
- B: `promoted_simple1024` = `build-per2/nsce` + `train/candidates/nsceper1_simple1024_test80.uci`
- Limit: 100 ms/move; concurrency 6; openings `openings_uho.epd` random seed 20260915
- Games play to a result (resign ±1000cp × 4, draw after move 40 |cp|<10 × 8, max 300 moves)
- Date: 2026-12-18

## Result (A − B)

```text
96, Wins: 167, Losses: 176, Draws: 53, Points: 193.5 (48.86 %)
Ptnml(0-2): [6, 19, 156, 12, 5], WL/DD Ratio: 13.18
--------------------------------------------------
Warning; Bestmove does not match beginning of last PV - move f5h5 from promoted_simple1024
Info; info depth 14 seldepth 23 score cp -834 nodes 208344 nps 3156727 hashfull 42 time 66 pv f5f6 d8c8 c2b3 e2e1 b3b4 e3e2 b4a5 c8d8 f6b6 d8d5 a5a6 e1d2 b6b2 d2e3 b2b1 d5d1
Position; fen r1bq2nr/2ppkBp1/1pn4p/p1P1p3/1P2P3/PQ3P2/3P2PP/RNB1K1bR w KQ - 0 1
Moves; h1g1 b6c5 f7g6 d8f8 b4b5 c6d4 b3d5 c7c6 d5e5 e7d8 c1b2 d7d6 e5g3 f8f6 e4e5 d6e5 b5c6 g8e7 g6e4 d4c6 b1c3 a8b8 c3a4 e7f5 e4f5 c8f5 a1c1 g7g5 g1h1 h8f8 h2h4 g5g4 h1f1 f5c8 b2a1 c5c4 a1c3 b8b5 f1f2 f6f4 g3f4 f8f4 f3g4 f4e4 e1f1 d8e7 f1g1 e4g4 c1f1 c8e6 h4h5 g4g5 f2f6 g5h5 f6g6 c6d4 g6g7 e7e8 f1e1 d4c6 e1f1 h5g5 g7h7 e6d5 f1f2 b5b1 g1h2 g5h5 h2g3 h5g5 g3h2 g5h5 h2g3 c6e7 h7h8 e8d7 h8f8 b1b5 c3a1 d5e6 f2f6 e7d5 f6g6 d7e7 f8h8 d5f4 h8h6 b5b3 a1c3 e6f7 g6a6 h5h6 a6h6 b3a3 a4b6 f4e2 g3f3 e2c3 d2c3 a3c3 f3e4 c3c1 b6d5 f7d5 e4d5 c4c3 d5c4 c3c2 c4d3 a5a4 h6a6 c1g1 d3c2 g1g2 c2d3 a4a3 d3e4 g2e2 e4d3 e2a2 d3c4 a2a1 c4c3 a1f1 c3c4 f1f3 c4d5 f3e3 a6c6 e3e1 c6a6 e1a1 d5c4 e5e4 c4b3 e4e3 a6a4 e7f6 a4e4 a1e1 b3a3 f6f5 e4e7 f5f4 a3b2 f4f3 b2c2 e1h1 e7f7 f3e2 f7f5 h1h2 c2c3 h2h7 c3d4 h7h4 d4c3 h4h1 c3c2 h1h8 c2c3 h8d8 f5e5 e2f2 e5f5 f2e1 c3c2 e1e2
Finished game 388 (promoted_simple1024 vs i8_kb4_512): 1/2-1/2 {Draw by adjudication}
Finished game 396 (promoted_simple1024 vs i8_kb4_512): 0-1 {Black wins by adjudication}
--------------------------------------------------
Results of i8_kb4_512 vs promoted_simple1024 (0.1/move, 1t, 16MB, openings_uho.epd):
Elo: -6.08 +/- 14.93, nElo: -13.88 +/- 34.05
LOS: 21.21 %, DrawRatio: 78.00 %, PairsRatio: 0.76
Games: 400, Wins: 169, Losses: 176, Draws: 55, Points: 196.5 (49.12 %)
Ptnml(0-2): [6, 19, 156, 14, 5], WL/DD Ratio: 13.18
--------------------------------------------------
Finished match
Total Time: 00:06:27 (hours:minutes:seconds)
```

**169-55-176**, N=400, Elo A−B **-6.1 ± 14.9**, nElo -13.9 ± 34.0, draw ratio 78.0%, pentanomial [6, 19, 156, 14, 5]
