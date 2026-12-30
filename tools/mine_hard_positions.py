#!/usr/bin/env python3
"""Mine hard disagreement positions from real Optiline vs Stockfish WASM PGNs.

Extracts quiet non-check positions (ply >= 16) from games played against SF19-Lite-WASM,
evaluates them with our current best Optiline NNUE and deep Stockfish 18, and saves
high-disagreement positions (|sf18 - optiline| >= min_diff_cp) in JSONL and Bullet text
format (<fen> | <score> | <wdl>) for Escalón 2 hard-position fine-tuning & diagnostics.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import chess
import chess.pgn

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

from per2_ref import Per2Net  # noqa: E402


def extract_candidates(pgn_paths: list[Path], max_positions: int, seed: int) -> list[tuple[str, float, int]]:
    """Return [(fen, stm_wdl, ply), ...] deduplicated by board FEN."""
    seen: set[str] = set()
    cands: list[tuple[str, float, int]] = []
    for p in pgn_paths:
        with p.open(encoding="utf-8", errors="ignore") as fh:
            while True:
                game = chess.pgn.read_game(fh)
                if game is None:
                    break
                res = game.headers.get("Result", "*")
                if res == "1-0":
                    white_wdl = 1.0
                elif res == "0-1":
                    white_wdl = 0.0
                elif res == "1/2-1/2":
                    white_wdl = 0.5
                else:
                    continue
                board = game.board()
                ply = 0
                for move in game.mainline_moves():
                    if (
                        ply >= 16
                        and not board.is_check()
                        and not board.is_capture(move)
                        and move.promotion is None
                        and len(board.piece_map()) >= 5
                    ):
                        key = board.board_fen() + (" w" if board.turn else " b")
                        if key not in seen:
                            seen.add(key)
                            stm_wdl = white_wdl if board.turn == chess.WHITE else (1.0 - white_wdl)
                            cands.append((board.fen(), stm_wdl, ply))
                    board.push(move)
                    ply += 1
    rng = random.Random(seed)
    rng.shuffle(cands)
    if max_positions > 0 and len(cands) > max_positions:
        cands = cands[:max_positions]
    return cands


def _score_chunk(args: tuple[str, int, list[tuple[str, float, int]]]) -> list[tuple[str, float, int, int, str]]:
    sf_path, nodes, chunk = args
    proc = subprocess.Popen(
        [sf_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    assert proc.stdin and proc.stdout
    proc.stdin.write("uci\nsetoption name Threads value 1\nsetoption name Hash value 32\nisready\n")
    proc.stdin.flush()
    while True:
        line = proc.stdout.readline()
        if not line or line.strip() == "readyok":
            break
    out: list[tuple[str, float, int, int, str]] = []
    for fen, wdl, ply in chunk:
        proc.stdin.write(f"position fen {fen}\ngo nodes {nodes}\n")
        proc.stdin.flush()
        cp = None
        best = ""
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            s = line.strip()
            if " score cp " in s:
                parts = s.split(" score cp ")[1].split()
                cp = int(parts[0])
            elif " score mate " in s:
                parts = s.split(" score mate ")[1].split()
                m = int(parts[0])
                cp = 30000 if m > 0 else -30000
            if s.startswith("bestmove "):
                best = s.split()[1]
                break
        if cp is not None:
            out.append((fen, wdl, ply, cp, best))
    proc.stdin.write("quit\n")
    proc.stdin.flush()
    proc.wait(timeout=5)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgns", type=Path, nargs="+", required=True)
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--sf", type=Path, default=ROOT / "third_party/stockfish/stockfish-18")
    ap.add_argument("--max-positions", type=int, default=6000)
    ap.add_argument("--nodes", type=int, default=30000)
    ap.add_argument("--min-diff-cp", type=int, default=80)
    ap.add_argument("--max-abs-cp", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--out-bullet", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    cands = extract_candidates(args.pgns, args.max_positions, args.seed)
    print(f"Extracted {len(cands)} unique quiet positions from {len(args.pgns)} PGNs in {time.monotonic()-t0:.1f}s")

    net = Per2Net(args.net)
    opt_evals = {fen: net.eval_int(fen) for fen, _, _ in cands}
    print(f"Evaluated with {args.net.name} in {time.monotonic()-t0:.1f}s")

    chunks = [cands[i :: args.workers] for i in range(args.workers)]
    scored: list[tuple[str, float, int, int, str]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for part in pool.map(_score_chunk, [(str(args.sf), args.nodes, c) for c in chunks if c]):
            scored.extend(part)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out_bullet.parent.mkdir(parents=True, exist_ok=True)

    hard = []
    all_diffs = []
    phase_diffs = {"opening_mid": [], "late_mid": [], "endgame": []}
    for fen, wdl, ply, sf_cp, best in scored:
        if abs(sf_cp) > args.max_abs_cp:
            continue
        opt_cp = opt_evals[fen]
        diff = abs(sf_cp - opt_cp)
        all_diffs.append(diff)
        pc_cnt = sum(1 for ch in fen.split()[0] if ch.isalpha())
        if pc_cnt >= 24:
            phase_diffs["opening_mid"].append(diff)
        elif pc_cnt >= 14:
            phase_diffs["late_mid"].append(diff)
        else:
            phase_diffs["endgame"].append(diff)
        if diff >= args.min_diff_cp:
            hard.append(
                {
                    "fen": fen,
                    "sf18_cp": sf_cp,
                    "optiline_cp": opt_cp,
                    "diff_cp": diff,
                    "wdl": wdl,
                    "ply": ply,
                    "pieces": pc_cnt,
                    "bestmove": best,
                }
            )

    hard.sort(key=lambda r: -r["diff_cp"])
    with args.out_jsonl.open("w", encoding="utf-8") as fj, args.out_bullet.open("w", encoding="utf-8") as fb:
        for row in hard:
            fj.write(json.dumps(row) + "\n")
            fb.write(f"{row['fen']} | {row['sf18_cp']} | {row['wdl']:.1f}\n")

    mean_diff = sum(all_diffs) / max(1, len(all_diffs))
    summary = {
        "scored": len(all_diffs),
        "hard_count": len(hard),
        "hard_pct": round(100.0 * len(hard) / max(1, len(all_diffs)), 2),
        "mean_abs_diff_cp": round(mean_diff, 2),
        "by_phase_mae_cp": {k: round(sum(v) / max(1, len(v)), 2) for k, v in phase_diffs.items()},
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
