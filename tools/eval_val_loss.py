#!/usr/bin/env python3
"""Evaluate out-of-sample validation loss of an NSCEPER2 net on a fixed JSONL set.

Computes bullet's exact sigmoid-MSE loss (scale=400) against:
  - score target: sigmoid(score / 400)
  - WDL target:   wdl (0.0 / 0.5 / 1.0)
  - mixed target: 0.7 * score_target + 0.3 * wdl
plus MAE in centipawns on competitive positions (|score| <= 500).

    .venv/bin/python tools/eval_val_loss.py --net nets/ab/nsceper2_ab_i8_kb1_1536_sb20.bin \
        --val train/data/val_test80_50k.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import per2_ref  # noqa: E402


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--val", type=Path, default=TOOLS.parent / "train/data/val_test80_50k.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="max positions (0 = all)")
    ap.add_argument("--scale", type=float, default=400.0)
    ap.add_argument("--json", type=Path, help="optional JSON output path")
    args = ap.parse_args()

    net = per2_ref.Per2Net(args.net)
    preds: list[float] = []
    scores: list[float] = []
    wdls: list[float] = []
    with args.val.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if args.limit and i >= args.limit:
                break
            row = json.loads(line)
            preds.append(float(net.eval_int(row["fen"])))
            scores.append(float(row["score"]))
            wdls.append(float(row["wdl"]))

    p = np.asarray(preds, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    w = np.asarray(wdls, dtype=np.float64)
    sp = sigmoid(p / args.scale)
    ss = sigmoid(s / args.scale)
    sm30 = 0.7 * ss + 0.3 * w
    comp = np.abs(s) <= 500.0

    out = {
        "net": str(args.net),
        "val": str(args.val),
        "n": int(len(p)),
        "val_loss_score": round(float(np.mean((sp - ss) ** 2)), 6),
        "val_loss_wdl": round(float(np.mean((sp - w) ** 2)), 6),
        "val_loss_wdl30": round(float(np.mean((sp - sm30) ** 2)), 6),
        "mae_cp_all": round(float(np.mean(np.abs(p - s))), 2),
        "mae_cp_500": round(float(np.mean(np.abs(p[comp] - s[comp]))), 2) if np.any(comp) else math.nan,
    }
    print(json.dumps(out))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
