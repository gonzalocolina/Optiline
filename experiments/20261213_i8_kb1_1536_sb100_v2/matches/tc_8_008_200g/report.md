# fastchess match — tc_8_008_200g

- A: `i8_kb1_1536_sb100_v2` = `build-per2/nsce` + `train/candidates/nsceper2_i8_kb1_1536_sb100_v2.uci`
- B: `promoted_simple1024` = `build-per2/nsce` + `train/candidates/nsceper1_simple1024_test80.uci`
- Limit: tc 8+0.08; concurrency 6; openings `openings_uho.epd` random seed 20260915
- Games play to a result (resign ±1000cp × 4, draw after move 40 |cp|<10 × 8, max 300 moves)
- Date: 2026-12-17

## Result (A − B)

```text
ame 191 (i8_kb1_1536_sb100_v2 vs promoted_simple1024): 1-0 {White wins by adjudication}
Started game 199 of 200 (i8_kb1_1536_sb100_v2 vs promoted_simple1024)
Finished game 197 (i8_kb1_1536_sb100_v2 vs promoted_simple1024): 1-0 {White wins by adjudication}
Started game 200 of 200 (promoted_simple1024 vs i8_kb1_1536_sb100_v2)
Warning; Bestmove does not match beginning of last PV - move h6f4 from i8_kb1_1536_sb100_v2
Info; info depth 16 seldepth 30 score cp -1566 nodes 397358 nps 1026764 hashfull 201 time 387 pv g3h2 g2h2 h6d2 e1d1 h8h2 d3e4 d2f4 a4a3 h2h6 d4c6 b8c8 g6g7 h6h1 d1c2 h1c1 c2b2 c1e1 b2b3 f4e5 g7f8 c8b7 f8f7 b7b6 c6e5 d6e5
Position; fen r1bqkb1r/1p1pp1pn/p1n5/2p2p1p/N1P1Q3/P4PP1/RP1PP2P/2B1KBNR w Kkq - 0 1
Moves; e4f5 d7d6 f5h5 e8d7 a4c3 d7c7 b2b4 c5b4 a3b4 c7b8 b4b5 c6b4 a2a4 a6a5 f3f4 e7e5 f1h3 e5f4 h3c8 d8c8 d2d3 g7g5 g1f3 f4g3 h5g6 g3g2 h1g1 b7b6 c1a3 b4c2 e1d2 c2a3 c3d5 g5g4 f3d4 h7g5 d5b6 g4g3 g1g2 f8h6 b6c8 g5e4 d2e1
Finished game 194 (promoted_simple1024 vs i8_kb1_1536_sb100_v2): 1-0 {White wins by adjudication}
Finished game 193 (i8_kb1_1536_sb100_v2 vs promoted_simple1024): 1-0 {White wins by adjudication}
Finished game 198 (promoted_simple1024 vs i8_kb1_1536_sb100_v2): 1-0 {White wins by adjudication}
Finished game 195 (i8_kb1_1536_sb100_v2 vs promoted_simple1024): 1-0 {White wins by adjudication}
Finished game 200 (promoted_simple1024 vs i8_kb1_1536_sb100_v2): 1-0 {White wins by adjudication}
Finished game 199 (i8_kb1_1536_sb100_v2 vs promoted_simple1024): 1/2-1/2 {Draw by adjudication}
--------------------------------------------------
Results of i8_kb1_1536_sb100_v2 vs promoted_simple1024 (8+0.08, 1t, 16MB, openings_uho.epd):
Elo: 5.21 +/- 16.31, nElo: 15.40 +/- 48.15
LOS: 73.46 %, DrawRatio: 83.00 %, PairsRatio: 1.43
Games: 200, Wins: 85, Losses: 82, Draws: 33, Points: 101.5 (50.75 %)
Ptnml(0-2): [1, 6, 83, 9, 1], WL/DD Ratio: 8.22
--------------------------------------------------
Finished match
Total Time: 00:08:43 (hours:minutes:seconds)
```

**85-33-82**, N=200, Elo A−B **+5.2 ± 16.3**, nElo +15.4 ± 48.1, draw ratio 83.0%, pentanomial [1, 6, 83, 9, 1]
