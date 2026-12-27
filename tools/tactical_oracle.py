#!/usr/bin/env python3
"""Expanded tactical/ordering oracle (>= 2,000 clean OOD positions).

Two subcommands:
  build  Sample N positions from clean held-out val_test80_50k.jsonl (2023-11),
         score top-5 legal moves (MultiPV=5) with pinned Stockfish 18, and write
         a reproducible JSONL oracle dataset.
  eval   Evaluate any NSCEPER2 .bin net on the oracle (bit-exact integer eval
         via per2_ref.Per2Net) and report:
           - Oracle Top-1 (%)
           - Oracle Top-3 (%)
           - Mean Regret (cp) across all positions
           - Tactical Regret (cp) & Tactical Top-1 (%) where cp1 - cp2 >= 100 cp
           - OOD WDL-CE (cross-entropy vs sigmoid(sf_cp / 400)) & OOD MAE (cp)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import chess
import numpy as np

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import per2_ref  # noqa: E402

PV_RE = re.compile(r"multipv\s+(\d+).*?score\s+(cp|mate)\s+(-?\d+).*?\bpv\s+([a-h][1-8][a-h][1-8][qrbn]?)")


def score_to_cp(kind: str, val: int) -> int:
    if kind == "cp":
        return max(-10000, min(10000, val))
    return 10000 if val > 0 else -10000


def sf_worker(args: tuple[str, list[dict], int, int]) -> list[dict]:
    sf_path, rows, nodes, multipv = args
    p = subprocess.Popen(
        [sf_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    assert p.stdin and p.stdout

    def send(cmd: str) -> None:
        p.stdin.write(cmd + "\n")
        p.stdin.flush()

    def wait_for(prefix: str) -> list[str]:
        out = []
        for line in p.stdout:
            line = line.strip()
            out.append(line)
            if line.startswith(prefix):
                return out
        return out

    send("uci")
    wait_for("uciok")
    send("setoption name Threads value 1")
    send("setoption name Hash value 32")
    send(f"setoption name MultiPV value {multipv}")
    send("isready")
    wait_for("readyok")

    results: list[dict] = []
    for row in rows:
        fen = row["fen"]
        board = chess.Board(fen)
        send("ucinewgame")
        send("isready")
        wait_for("readyok")
        send(f"position fen {fen}")
        send(f"go nodes {nodes}")
        lines = wait_for("bestmove")

        best_by_pv: dict[int, tuple[str, int]] = {}
        for ln in lines:
            if "multipv" not in ln or " pv " not in ln:
                continue
            m = PV_RE.search(ln)
            if m:
                pv_idx = int(m.group(1))
                cp = score_to_cp(m.group(2), int(m.group(3)))
                mv = m.group(4)
                best_by_pv[pv_idx] = (mv, cp)

        cands = []
        seen = set()
        for pv_idx in sorted(best_by_pv):
            mv, cp = best_by_pv[pv_idx]
            if mv in seen:
                continue
            try:
                move_obj = chess.Move.from_uci(mv)
                if move_obj not in board.legal_moves:
                    continue
                board.push(move_obj)
                is_term = board.is_game_over()
                child_fen = board.fen()
                board.pop()
                if is_term:
                    continue
                seen.add(mv)
                cands.append({"move": mv, "cp": cp, "child_fen": child_fen})
            except Exception:
                continue

        if len(cands) < 3:
            continue
        cands.sort(key=lambda c: c["cp"], reverse=True)
        gap = cands[0]["cp"] - cands[1]["cp"]
        results.append(
            {
                "fen": fen,
                "sf_cp": cands[0]["cp"],
                "gap12": gap,
                "wdl": row.get("wdl", 0.5),
                "ply": row.get("ply", 0),
                "candidates": cands,
            }
        )

    send("quit")
    try:
        p.wait(timeout=3)
    except subprocess.TimeoutExpired:
        p.kill()
    return results


def cmd_build(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    rng = random.Random(args.seed)
    pool: list[dict] = []
    with args.source.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if abs(float(row["score"])) > args.max_abs_cp:
                continue
            b = chess.Board(row["fen"])
            if b.is_check() or b.legal_moves.count() < 6:
                continue
            pool.append(row)

    rng.shuffle(pool)
    selected = pool[: args.n]
    workers = max(1, args.workers)
    chunks = [selected[i::workers] for i in range(workers)]
    work_args = [(str(args.sf), ch, args.nodes, args.multipv) for ch in chunks if ch]

    out_rows: list[dict] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(sf_worker, work_args):
            out_rows.extend(part)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r) + "\n")

    tact = sum(1 for r in out_rows if r["gap12"] >= 100)
    dt = time.monotonic() - t0
    print(
        json.dumps(
            {
                "out": str(args.out),
                "positions": len(out_rows),
                "tactical_ge_100cp": tact,
                "nodes": args.nodes,
                "multipv": args.multipv,
                "elapsed_s": round(dt, 1),
            }
        )
    )
    return 0


_NET: per2_ref.Per2Net | None = None


def _init_eval_worker(net_path: str) -> None:
    global _NET
    _NET = per2_ref.Per2Net(Path(net_path))


def _eval_chunk(rows: list[dict]) -> list[dict]:
    assert _NET is not None
    out = []
    for r in rows:
        root_eval = float(_NET.eval_int(r["fen"]))
        cand_scores = []
        for idx, c in enumerate(r["candidates"]):
            # Negamax: child position is from opponent's perspective.
            sc = -float(_NET.eval_int(c["child_fen"]))
            cand_scores.append((sc, idx, c["cp"]))
        cand_scores.sort(key=lambda t: t[0], reverse=True)
        best_cp = r["candidates"][0]["cp"]
        chosen_cp = cand_scores[0][2]
        top1 = int(best_cp - chosen_cp <= 15)
        top3 = int(any(best_cp - t[2] <= 15 for t in cand_scores[:3]))
        regret = max(0, best_cp - chosen_cp)
        out.append(
            {
                "root_eval": root_eval,
                "sf_cp": float(r["sf_cp"]),
                "gap12": int(r["gap12"]),
                "top1": top1,
                "top3": top3,
                "regret": regret,
            }
        )
    return out


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def cmd_eval(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    rows = [json.loads(ln) for ln in args.oracle.open(encoding="utf-8")]
    workers = max(1, args.workers)
    chunks = [rows[i::workers] for i in range(workers)]
    res: list[dict] = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, initializer=_init_eval_worker, initargs=(str(args.net),)
    ) as ex:
        for part in ex.map(_eval_chunk, [c for c in chunks if c]):
            res.extend(part)

    pred = np.array([r["root_eval"] for r in res], dtype=np.float64)
    sf = np.array([r["sf_cp"] for r in res], dtype=np.float64)
    gap = np.array([r["gap12"] for r in res], dtype=np.int64)
    top1 = np.array([r["top1"] for r in res], dtype=np.float64)
    top3 = np.array([r["top3"] for r in res], dtype=np.float64)
    regret = np.array([r["regret"] for r in res], dtype=np.float64)

    p = np.clip(sigmoid(pred / args.scale), 1e-7, 1.0 - 1e-7)
    y = sigmoid(sf / args.scale)
    ce = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    mse = (p - y) ** 2

    tact = gap >= 100
    summary = {
        "net": str(args.net),
        "oracle": str(args.oracle),
        "n": int(len(res)),
        "n_tactical": int(np.sum(tact)),
        "top1_pct": round(100.0 * float(np.mean(top1)), 2),
        "top3_pct": round(100.0 * float(np.mean(top3)), 2),
        "mean_regret_cp": round(float(np.mean(regret)), 2),
        "tact_top1_pct": round(100.0 * float(np.mean(top1[tact])), 2) if np.any(tact) else math.nan,
        "tact_regret_cp": round(float(np.mean(regret[tact])), 2) if np.any(tact) else math.nan,
        "ood_wdl_ce": round(float(np.mean(ce)), 5),
        "ood_wdl_mse": round(float(np.mean(mse)), 6),
        "ood_mae_cp": round(float(np.mean(np.abs(pred - sf))), 2),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    print(json.dumps(summary, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build")
    pb.add_argument("--source", type=Path, default=ROOT / "train/data/val_test80_50k.jsonl")
    pb.add_argument("--sf", type=Path, default=ROOT / "third_party/stockfish/stockfish-18")
    pb.add_argument("--out", type=Path, default=ROOT / "train/data/oracle_test80_2400.jsonl")
    pb.add_argument("--n", type=int, default=2400)
    pb.add_argument("--nodes", type=int, default=30000)
    pb.add_argument("--multipv", type=int, default=5)
    pb.add_argument("--max-abs-cp", type=float, default=600.0)
    pb.add_argument("--seed", type=int, default=20261227)
    pb.add_argument("--workers", type=int, default=min(10, max(1, (os.cpu_count() or 4) - 2)))

    pe = sub.add_parser("eval")
    pe.add_argument("--net", type=Path, required=True)
    pe.add_argument("--oracle", type=Path, default=ROOT / "train/data/oracle_test80_2400.jsonl")
    pe.add_argument("--scale", type=float, default=400.0)
    pe.add_argument("--workers", type=int, default=min(8, max(1, (os.cpu_count() or 4) - 2)))
    pe.add_argument("--json", type=Path)

    args = ap.parse_args()
    return cmd_build(args) if args.cmd == "build" else cmd_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
