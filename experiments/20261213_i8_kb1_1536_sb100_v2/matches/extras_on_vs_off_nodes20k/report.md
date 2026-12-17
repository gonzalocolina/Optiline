# fastchess match — extras_on_vs_off_nodes20k

- A: `v2_extras_on` = `build-per2/nsce` + `train/candidates/nsceper2_i8_kb1_1536_sb100_v2_extras_on.uci`
- B: `v2_extras_off` = `build-per2/nsce` + `train/candidates/nsceper2_i8_kb1_1536_sb100_v2.uci`
- Limit: 20000 nodes/move; concurrency 6; openings `openings_uho.epd` random seed 20260915
- Games play to a result (resign ±1000cp × 4, draw after move 40 |cp|<10 × 8, max 300 moves)
- Date: 2026-12-17

## Result (A − B)

```text
6 f7a7 h6h5 g2f2 h5h6 a7g7 g5f6 g7b7 h6h5 f2f3 f6g5 b7g7 g5f6 g7b7 f6g5 b7g7 g5f6 g7c7 f6g5 f3g2 f5e4 g2f2 h5h2 f2e3 e4f5 c7g7 g5f6 g7b7
Warning; Bestmove does not match beginning of last PV - move c5b4 from v2_extras_on
Info; info depth 8 seldepth 14 score cp 76 nodes 13999 nps 1749875 hashfull 10 time 8 pv c5b5 c2b2 b5a4 b2h2 a4b3 h2h1 b3c4 h1c1 c4b5 c1h1 h7h8r
Position; fen rnbq1b1r/2ppkpp1/8/ppn1p2p/7N/N1P5/PP1PBPPP/R1BQ1K1R w - - 0 1
Moves; a3b5 e7e8 d2d4 c5e6 d4d5 d8h4 d5e6 f8c5 g2g3 h4f6 e2f3 b8a6 b2b4 a5b4 c1g5 f6g5 f3a8 g5f6 d1e2 c7c6 c3b4 a6b4 a1c1 c5b6 e2d2 b4d3 f1g2 e5e4 b5d6 e8f8 d6e4 f6d4 e4g5 d4d5 f2f3 f7e6 g5e6 f8e7 h1d1 d3c1 d2d5 c6d5 e6f4 c1a2 f4d5 e7d8 d5b6 d8c7 b6d5 c7b8 d1a1 b8a8 a1a2 a8b8 h2h4 h8f8 d5f4 f8f5 a2d2 f5b5 d2d5 b5b2 g2g1 b2b1 g1f2 b1b2 f2g1 b2b1 g1f2 b1b2 f2e1 c8b7 d5h5 b7f3 h5g5 b8c7 g5g7 c7d6 e1f1 b2d2 h4h5 d6e5 h5h6 f3e4 f4g6 e5f6 g6f8 d2h2 f8d7 f6f5 h6h7 f5e6 d7f8 e6f6 g7c7 f6g5 c7e7 e4c2 f1g1 h2h5 e7g7 g5f6 g7c7 c2f5 g1g2 f5e4 g2f2 e4f5 f2e3 h5h2 e3f4 h2f2 f4e3 f2h2 c7a7 h2h1 e3f3 f6g5 a7g7 g5f6 g7a7 f6g5 a7f7 h1h2 f3e3 h2h3 e3f2 h3h2 f2e3 h2h3 e3f3 h3h1 f7g7 g5f6 g7c7 f6g5 c7f7 h1h2 f7c7 h2h1 f3g2 h1h5 c7f7 h5h6 f7a7 h6h5 g2f2 h5h6 a7g7 g5f6 g7b7 h6h5 f2f3 f6g5 b7g7 g5f6 g7b7 f6g5 b7g7 g5f6 g7c7 f6g5 f3g2 f5e4 g2f2 h5h2 f2e3 e4f5 c7g7 g5f6 g7b7 f6g5 b7g7 g5f6 g7c7 f6g5 e3d4 g5f6 d4c5 h2c2
Finished game 397 (v2_extras_on vs v2_extras_off): 1/2-1/2 {Draw by fifty moves rule}
Finished game 400 (v2_extras_off vs v2_extras_on): 1/2-1/2 {Draw by insufficient mating material}
--------------------------------------------------
Results of v2_extras_on vs v2_extras_off (20000 nodes, 1t, 16MB, openings_uho.epd):
Elo: -7.82 +/- 14.32, nElo: -18.61 +/- 34.05
LOS: 14.20 %, DrawRatio: 78.00 %, PairsRatio: 0.76
Games: 400, Wins: 167, Losses: 176, Draws: 57, Points: 195.5 (48.88 %)
Ptnml(0-2): [6, 19, 156, 16, 3], WL/DD Ratio: 13.18
--------------------------------------------------
Finished match
Total Time: 00:01:02 (hours:minutes:seconds)
```

**167-57-176**, N=400, Elo A−B **-7.8 ± 14.3**, nElo -18.6 ± 34.0, draw ratio 78.0%, pentanomial [6, 19, 156, 16, 3]
