"""Activation density of the trained PER1 net, paired as the v3 head pairs it.

Run from the repo root: .venv/bin/python experiments/20261210_per2_kb_engine/per1_density.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import numpy as np
from per1_float_ref import Per1Net, load_fens, pieces_from_fen
net = Per1Net(Path("nets/nsceper1_simple1024_test80.bin"))
fens = load_fens(Path("train/data/lichess_evals_1m.jsonl"), 300)
act_pos = []; pw = []; chunk = []
for fen in fens:
    pieces, stm = pieces_from_fen(fen)
    a, b = net._accumulators(pieces)
    for acc in (a, b):
        x = np.clip(np.array(acc, dtype=np.int64), 0, 255)
        act_pos.append((x > 0).mean())
        h = len(x) // 2
        p = (x[:h] * x[h:] + 256) >> 9
        pw.append((p > 0).mean())
        chunk.append((p.reshape(-1, 4).max(1) > 0).mean())
print(f"FT={len(a)} clamp>0 {np.mean(act_pos):.1%}  pairwise nonzero {np.mean(pw):.1%}  4-chunks nonzero {np.mean(chunk):.1%}")
