# fastchess match — vs_kb1_1536_st100ms

- A: `i8_kb4_512` = `build-per2/nsce` + `train/candidates/nsceper2_i8_kb4_512_sb100.uci`
- B: `i8_kb1_1536` = `build-per2/nsce` + `train/candidates/nsceper2_i8_kb1_1536_sb100_v2.uci`
- Limit: 100 ms/move; concurrency 6; openings `openings_uho.epd` random seed 20260915
- Games play to a result (resign ±1000cp × 4, draw after move 40 |cp|<10 × 8, max 300 moves)
- Date: 2026-12-18

## Result (A − B)

```text
does not match beginning of last PV - move h7h6 from i8_kb4_512
Info; info depth 14 seldepth 22 score cp -874 nodes 90772 nps 1891083 hashfull 34 time 48 pv a2a1 c4c3 a1d1 f3g4 h7g6 d6a3 d1d3 c3d3 f7f6 d3d8 g6h7 e5f6 g7f6
Position; fen rnbq1b1r/2ppkpp1/8/ppn1p2p/7N/N1P5/PP1PBPPP/R1BQ1K1R w - - 0 1
Moves; a3b5 c7c6 h4f5 e7f6 b5d6 c5b7 d6b7 c8b7 d2d4 d8e8 d1d2 f6g6 d4e5 g6h7 f5d6 f8d6 d2d6 b7a6 c1e3 e8e6 d6e6 d7e6 a1d1 h8c8 c3c4 c6c5 f2f4 b8c6 f1f2 a5a4 d1d2 c6a5 h1c1 h7g8 d2d6 c8b8 c1c2 h5h4 e3c5 a6c4 e2c4 a5c4 c2c4 b8b2 f2f3 h4h3 g2h3 b2a2 d6d3 a8c8 d3c3 g8h7 c5d6 c8c4 c3c4
Warning; Bestmove does not match beginning of last PV - move g8g7 from i8_kb1_1536
Info; info depth 15 seldepth 22 score cp 2 nodes 72685 nps 1275175 hashfull 30 time 57 pv b7e7 e3e7 f7e7 d6b6 f6h5 f4f5 h5g3 f5f6 e7f7 b6d6 g3f5 d6d5 f7f6 b5b6
Position; fen rnb3nr/2pkpp1p/1p1q2pb/p2p4/P2P4/2K1B1PN/1PP1PP1P/RNQ2B1R w - - 0 1
Moves; e3h6 g8h6 b2b3 h6f5 e2e3 c7c6 f2f4 d7e8 h3f2 c6c5 c3b2 c5d4 e3d4 f5d4 b1a3 h7h5 c1d2 b8c6 a1d1 c8g4 f2g4 h5g4 c2c3 d4f5 a3b5 d6d8 f1e2 e7e6 e2g4 f5d6 h1e1 d6b5 a4b5 c6e7 h2h4 h8h7 d2d4 d8d6 b2a2 a8c8 e1e5 e8f8 a2b2 c8c7 e5e1 d6c5 d4f6 c7c8 g4e6 e7g8 f6d4 c5d4 c3d4 f7e6 e1e6 h7b7 e6g6 f8f7 g6d6 g8f6 d1e1 c8g8 e1e3
Finished game 398 (i8_kb1_1536 vs i8_kb4_512): 1-0 {White wins by adjudication}
Finished game 400 (i8_kb1_1536 vs i8_kb4_512): 1/2-1/2 {Draw by adjudication}
Finished game 397 (i8_kb4_512 vs i8_kb1_1536): 1/2-1/2 {Draw by adjudication}
Finished game 399 (i8_kb4_512 vs i8_kb1_1536): 1/2-1/2 {Draw by adjudication}
--------------------------------------------------
Results of i8_kb4_512 vs i8_kb1_1536 (0.1/move, 1t, 16MB, openings_uho.epd):
Elo: -31.35 +/- 13.47, nElo: -79.73 +/- 34.05
LOS: 0.00 %, DrawRatio: 76.50 %, PairsRatio: 0.21
Games: 400, Wins: 154, Losses: 190, Draws: 56, Points: 182.0 (45.50 %)
Ptnml(0-2): [6, 33, 153, 7, 1], WL/DD Ratio: 18.12
--------------------------------------------------
Finished match
Total Time: 00:05:14 (hours:minutes:seconds)
```

**154-56-190**, N=400, Elo A−B **-31.4 ± 13.5**, nElo -79.7 ± 34.0, draw ratio 76.5%, pentanomial [6, 33, 153, 7, 1]
