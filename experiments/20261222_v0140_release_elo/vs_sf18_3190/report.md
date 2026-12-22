# fastchess match — vs_sf18_3190

- A: `nsce_0140` = `build-per2/nsce` + `tools/configs/baseline.uci`
- B: `sf18_3190` = `third_party/stockfish/stockfish-18` + `tools/configs/sf18_elo3190.uci`
- Limit: 100 ms/move; concurrency 6; openings `openings_balanced.epd` random seed 20260915
- Games play to a result (resign ±1000cp × 4, draw after move 40 |cp|<10 × 8, max 300 moves)
- Date: 2026-12-22

## Result (A − B)

```text
ll 45 tbhits 0 time 100 pv e4f3 b7c6 f3e3 h6f6 e3e4 f6f8 e4e5 c6c5 e5e6 f8e8 e6f5 c5d5 f5g4 e8f8 g4g5 d5c5 g5h5 c5d6
Position; fen rnb1kbnr/p1pp1pp1/7p/1p2p1q1/4P1P1/1P6/P1PPNP1P/RNBQKB1R w KQkq - 0 5
Moves; d2d4 g5g4 h1g1 g4h4 d4e5 b8c6 c1b2 f8c5 e2g3 g8e7 b1d2 e7g6 e5e6 d7e6 b2g7 h8g8 d2f3 h4g4 h2h3 g4f4 f1b5 c8b7 g3h5 f4e4 e1f1 c5e7 g1g3 a8d8 d1e2 e4e2 b5e2 d8d6 h5f6 e7f6 g7f6 c6e7 a1e1 a7a6 f3h4 b7e4 h4g6 e4g6 f6e5 d6d2 e1c1 e8d7 f1e1 d2d5 c1d1 e7c6 d1d5 e6d5 e5f4 c6d4 e2g4 d4e6 f4h6 d7d6 g4e6 d6e6 g3c3 g8e8 e1d2 e8h8 h6f4 d5d4 c3c7 h8h3 f4g3 a6a5 c7c4 d4d3 c2d3 h3h5 c4c6 e6e7 c6c7 e7e6 c7c6 e6e7 d2c3 h5f5 c6c7 e7e6 c7c6 e6d7 c6a6 f7f6 a6a7 d7e8 d3d4 g6h5 c3b2 h5f7 a7a8 e8e7 a8a7 e7e6 a2a4 f7h5 a7a6 e6f7 g3c7 h5e2 a6a5 f5f2 a5c5 e2f3 b2a3 f2d2 c7b6 f7e6 c5c8 f3d5 c8e8 e6f5 e8d8 f5e4 a4a5 d2d3 a3a4 d3g3 d8e8 e4d3 e8d8 d3e4 a5a6 g3g5 a6a7 d5b7 a7a8q b7a8 d8a8 f6f5 d4d5 g5g7 a8d8 f5f4 b3b4 g7g5 d5d6 e4d5 b6c5 g5g7 d8f8 d5c6 f8c8 c6d5 c8f8 f4f3 a4b3 f3f2 f8f2 d5c6 f2f6 g7g2 f6f7 g2h2 d6d7 h2d2 d7d8n d2d8 b3a4 d8g8 f7f6 c6d5 a4b5 g8d8 f6g6 d8b8 c5b6 b8b7 g6c6 b7f7 c6c5 d5e4 b5c4 f7d7 c4b5 d7f7 c5c4 e4d3 c4d4 d3c3 d4d1 f7e7 d1c1 c3b3 c1b1 b3c3 b1c1 c3d2 c1c7 e7e6 b6e3 d2e3 c7d7 e6g6 b5a5 g6g2 b4b5 g2a2 a5b4 a2b2 b4a5 b2a2 a5b6 e3e4 d7d6 a2c2 d6d7 e4e5 b6b7 c2c5 b5b6 c5c1 b7a6 c1g1 d7d8 g1a1 a6b7 a1h1 b7b8 h1c1 d8e8 e5d4 e8c8 c1g1 c8c7 d4d5 b6b7 g1b1 c7e7 b1f1 e7c7 f1b1 c7c2 b1b7 b8b7 d5e4 c2c6 e4d5 c6h6 d5e4 h6g6 e4f5 g6g1 f5f4 g1g6 f4e4 g6h6
Finished game 197 (nsce_0140 vs sf18_3190): 1-0 {White wins by adjudication}
--------------------------------------------------
Results of nsce_0140 vs sf18_3190 (0.1/move, 1t, 16MB, openings_balanced.epd):
Elo: 68.63 +/- 34.40, nElo: 98.93 +/- 48.15
LOS: 100.00 %, DrawRatio: 39.00 %, PairsRatio: 2.59
Games: 200, Wins: 86, Losses: 47, Draws: 67, Points: 119.5 (59.75 %)
Ptnml(0-2): [2, 15, 39, 30, 14], WL/DD Ratio: 2.55
--------------------------------------------------
Finished match
Total Time: 00:08:33 (hours:minutes:seconds)
```

**86-67-47**, N=200, Elo A−B **+68.6 ± 34.4**, nElo +98.9 ± 48.1, draw ratio 39.0%, pentanomial [2, 15, 39, 30, 14]
