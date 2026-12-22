# fastchess match — match_st100ms_400g

- A: `i8_kb1_1536_fast` = `build-per2/nsce` + `train/candidates/nsceper2_i8_kb1_1536_sb100_v2.uci`
- B: `promoted_simple1024` = `build-per2/nsce` + `train/candidates/nsceper1_simple1024_test80.uci`
- Limit: 100 ms/move; concurrency 6; openings `openings_uho.epd` random seed 20260915
- Games play to a result (resign ±1000cp × 4, draw after move 40 |cp|<10 × 8, max 300 moves)
- Date: 2026-12-22

## Result (A − B)

```text
4f5 g3f4 g5f4 h1g1 a6c7 e2d3 c7e8 g1g4 f5d4 g4f4 d4e6 f4h4 h8h4 f3h4 a8a7 d3g6 a7g7 g6f5 e6c7 f5c8 d8c8 h4f5 g7g5 e1f1 c7e6 h2h4 g5h5 f1f3 e6c5 c2c4 e8c7 f5d6 c8d7 f3f6 h5h4 d2f3 c5d3 b2c3 h4f4 f6f4 d3f4 d6f5 c7a6 c4d5 c6d5 f5d4 a6b4 d4b5 f4d3 c3d4 d3c5 f3d2 d7e6 b5a7 e6d6 a7b5 d6d7 d4e5 c5d3 e5d4 d3c5 d4e5 d7c6 b5a7 c6c7 a7b5 c7d7 e5d4 c5e6 d4e5 e6d8 d2f3 d8c6 e5f5 b4d3 f5f6 d3c1 f3d2
Warning; Bestmove does not match beginning of last PV - move f3e5 from i8_kb1_1536_fast
Info; info depth 16 seldepth 34 score cp -132 nodes 132245 nps 1944779 hashfull 45 time 68 pv f3d2 c5e6 d4e5 e6g7 e5d4 g7f5 d4e5 f5e3 b5d4 c6d7 d4b5 b4c2 b5d4 c2e1 d4b5 d7c6 b5d4 c6c5 d4e6 c5b4 e5d4
Position; fen rnb3nr/2pkpp1p/1p1q2pb/p2p4/P2P4/2K1B1PN/1PP1PP1P/RNQ2B1R w - - 0 1
Moves; e3h6 g8h6 b2b3 h6f5 e2e3 e7e5 c3b2 c7c6 c1d2 b8a6 g3g4 f5h4 f2f4 e5d4 e3d4 h7h5 g4h5 h8h5 h3g5 d7e8 d2f2 f7f6 f1e2 h5h8 g5f3 d6f4 b1d2 g6g5 a1e1 e8d8 f2g3 h4f5 g3f4 g5f4 h1g1 a6c7 e2d3 c7e8 g1g4 f5d4 g4f4 d4e6 f4h4 h8h4 f3h4 a8a7 d3g6 a7g7 g6f5 e6c7 f5c8 d8c8 h4f5 g7g5 e1f1 c7e6 h2h4 g5h5 f1f3 e6c5 c2c4 e8c7 f5d6 c8d7 f3f6 h5h4 d2f3 c5d3 b2c3 h4f4 f6f4 d3f4 d6f5 c7a6 c4d5 c6d5 f5d4 a6b4 d4b5 f4d3 c3d4 d3c5 f3d2 d7e6 b5a7 e6d6 a7b5 d6d7 d4e5 c5d3 e5d4 d3c5 d4e5 d7c6 b5a7 c6c7 a7b5 c7d7 e5d4 c5e6 d4e5 e6d8 d2f3 d8c6 e5f5 b4d3 f5f6 d3c1 f3d2 c6b4 f6e5 c1d3 e5d4 d7c6 d2f3 d3c5
Finished game 400 (promoted_simple1024 vs i8_kb1_1536_fast): 1/2-1/2 {Draw by adjudication}
Finished game 399 (i8_kb1_1536_fast vs promoted_simple1024): 1/2-1/2 {Draw by adjudication}
--------------------------------------------------
Results of i8_kb1_1536_fast vs promoted_simple1024 (0.1/move, 1t, 16MB, openings_uho.epd):
Elo: 23.49 +/- 13.83, nElo: 58.02 +/- 34.05
LOS: 99.96 %, DrawRatio: 80.50 %, PairsRatio: 2.90
Games: 400, Wins: 190, Losses: 163, Draws: 47, Points: 213.5 (53.37 %)
Ptnml(0-2): [1, 9, 161, 20, 9], WL/DD Ratio: 16.89
--------------------------------------------------
Finished match
Total Time: 00:06:33 (hours:minutes:seconds)
```

**190-47-163**, N=400, Elo A−B **+23.5 ± 13.8**, nElo +58.0 ± 34.0, draw ratio 80.5%, pentanomial [1, 9, 161, 20, 9]
