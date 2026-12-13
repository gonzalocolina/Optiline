#!/usr/bin/env python3
"""Evaluate a king-bucket (NSCEPER2) training while it runs.

Every --every superbatches, the newest checkpoint is:
  packed (tools/pack_nsceper2.py) -> checked against the Python reference
  (tools/per2_ref.py, integer match + float gate) -> played against the
  promoted net at fixed nodes (tools/fastchess_match.py).
Results are appended to <outdir>/evals.jsonl and evals.md.

A plateau is K evaluations in a row that do not beat the best score so far
by more than its error bar. The watcher reports it and, with --stop-unit,
stops that systemd unit (the training resumes from its last checkpoint if
restarted later).

    python3 tools/watch_training.py --ckpt-dir train/bullet_checkpoints_<run> \\
        --outdir experiments/<date>_<run>/evals --every 10 --unit nsce-<run>

It exits when --unit is given and has stopped, after evaluating the last
checkpoint, or after --max-evals evaluations. It only uses the CPU.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_PY = ROOT / ".venv" / "bin" / "python"


def checkpoints(ckpt_dir: Path) -> dict[int, Path]:
    found = {}
    for d in ckpt_dir.glob("nsce-*"):
        m = re.fullmatch(r"nsce-(\d+)", d.name)
        if m and (d / "quantised.bin").is_file():
            found[int(m.group(1))] = d
    return found


def unit_active(unit: str) -> bool:
    r = subprocess.run(["systemctl", "--user", "is-active", unit], capture_output=True, text=True)
    return r.stdout.strip() in ("active", "activating", "reloading")


def run(cmd: list[str], log: Path) -> int:
    with log.open("a") as fh:
        fh.write(f"$ {' '.join(cmd)}\n")
        fh.flush()
        return subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode


def check_l1_alive(py: str, net: Path, fens_path: Path, n: int = 1000) -> dict:
    """Return min alive L1 neurons across output buckets for a layered PER2 net."""
    code = (
        "import json, sys, numpy as np\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, 'tools')\n"
        "import per2_ref\n"
        "net = per2_ref.Per2Net(Path(sys.argv[1]))\n"
        "if net.shape.arch != 1:\n"
        "    print(json.dumps({'l1_alive': None, 'l1_alive_min': None}))\n"
        "    raise SystemExit(0)\n"
        "fens = per2_ref.load_fens(Path(sys.argv[2]), int(sys.argv[3]))\n"
        "ob = net.shape.out_buckets\n"
        "hits = np.zeros((ob, 16), dtype=np.int64)\n"
        "cnt = np.zeros(ob, dtype=np.int64)\n"
        "half = net.shape.ft // 2\n"
        "rnd = 1 << (net.shift - 1)\n"
        "for fen in fens:\n"
        "    us, them, npcs = net._accs(fen)\n"
        "    b = net._bucket(npcs)\n"
        "    cnt[b] += 1\n"
        "    act = np.concatenate([(np.clip(a[:half], 0, net.qa) * np.clip(a[half:], 0, net.qa) + rnd) >> net.shift for a in (us, them)])\n"
        "    l1 = (net.l1w[b] * act).sum(1)\n"
        "    h1 = np.clip(l1.astype(np.float32) * net.dequant + net.l1b[b], 0, 1)\n"
        "    hits[b] += (h1 > 0) & (h1 < 1)\n"
        "alive = [int((hits[b] > 0).sum()) for b in range(ob) if cnt[b] >= 5]\n"
        "print(json.dumps({'l1_alive': [int((hits[b] > 0).sum()) for b in range(ob)], 'l1_alive_min': min(alive) if alive else 0}))\n"
    )
    r = subprocess.run([py, "-c", code, str(net), str(fens_path), str(n)], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        return {}
    return json.loads(r.stdout.strip().splitlines()[-1])


def evaluate(sb: int, ckpt: Path, args: argparse.Namespace) -> dict:
    out = Path(args.outdir)
    py = str(VENV_PY if VENV_PY.exists() else Path(sys.executable))
    log = out / "watch.log"
    net = out / "nets" / f"sb{sb:04d}.bin"
    net.parent.mkdir(parents=True, exist_ok=True)
    row: dict = {"superbatch": sb, "checkpoint": str(ckpt), "utc": datetime.now(timezone.utc).isoformat()}
    if run([py, "tools/pack_nsceper2.py", "--from-quantised", str(ckpt / "quantised.bin"), "-o", str(net)], log):
        row["error"] = "pack failed"
        return row
    ref_json = out / f"per2_ref_sb{sb:04d}.json"
    rc = run([py, "tools/per2_ref.py", "--net", str(net), "--engine", args.engine, "--n", str(args.ref_n),
              "--max-abs-cp", str(args.max_abs_cp), "--json", str(ref_json)], log)
    ref = json.loads(ref_json.read_text()) if ref_json.exists() else {}
    row["parity_pass"] = rc == 0
    row["int_mismatches"] = ref.get("int_mismatches")
    row["float_max_cp"] = ref.get("float_minus_cpp_max")
    val_fens = ROOT / "train/data/val_test80_50k.jsonl"
    if not val_fens.is_file():
        val_fens = ROOT / "train/data/lichess_evals_1m.jsonl"
    row.update(check_l1_alive(py, net, val_fens, n=1000))
    cfg = out / "nets" / f"sb{sb:04d}.uci"
    rel = net.resolve().relative_to(ROOT) if net.resolve().is_relative_to(ROOT) else net.resolve()
    if run([sys.executable, "tools/write_per1_uci.py", "--eval-file", str(rel), "--extras", "false", "-o", str(cfg)], log):
        row["error"] = "uci config failed"
        return row
    games = out / f"games_sb{sb:04d}"
    name = f"sb{sb}"
    rc = run([sys.executable, "tools/fastchess_match.py", "--engine", args.engine, "--cfg-b", str(cfg),
              "--name-b", name, "--nodes", str(args.nodes), "--rounds", str(args.rounds),
              "--concurrency", str(args.concurrency), "--outdir", str(games)], log)
    match = games / f"match_baseline_vs_{name}.json"
    if rc or not match.exists():
        row["error"] = f"match failed (exit {rc})"
        return row
    m = json.loads(match.read_text())
    if "elo_a_minus_b" in m:
        # The runner reports A (baseline) minus B (candidate).
        row["elo"] = -float(m["elo_a_minus_b"])
        row["elo_err"] = float(m.get("elo_err_95", float("nan")))
    row["games"] = m.get("games")
    row["wdl_candidate"] = [m.get("L"), m.get("D"), m.get("W")]
    return row


def plateau(rows: list[dict], k: int) -> bool:
    scored = [r for r in rows if "elo" in r]
    if len(scored) <= k:
        return False
    best_before = max(scored[: -k], key=lambda r: r["elo"])
    return all(r["elo"] <= best_before["elo"] + best_before.get("elo_err", 0.0) for r in scored[-k:])


def write_md(rows: list[dict], path: Path) -> None:
    lines = ["| superbatch | parity | L1 alive min | float max cp | Elo vs promoted (fixed nodes) | games |", "|---:|---|---:|---:|---|---:|"]
    for r in rows:
        elo = f"{r['elo']:+.0f} ± {r['elo_err']:.0f}" if "elo" in r else r.get("error", "—")
        par = "pass" if r.get("parity_pass") else "FAIL"
        fmax = r.get("float_max_cp")
        l1min = r.get("l1_alive_min")
        l1s = f"{l1min}/16" if l1min is not None else "—"
        lines.append(f"| {r['superbatch']} | {par} | {l1s} | {fmax if fmax is not None else '—'} | {elo} | {r.get('games', '—')} |")
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--every", type=int, default=10, help="evaluate superbatches that are multiples of this")
    ap.add_argument("--unit", default="", help="systemd user unit of the training; exit once it stops")
    ap.add_argument("--stop-unit", action="store_true", help="stop --unit on a plateau")
    ap.add_argument("--abort-dead-bucket", action="store_true", help="stop --unit if any output bucket has < --min-alive-l1 live L1 neurons")
    ap.add_argument("--min-alive-l1", type=int, default=4, help="minimum alive L1 neurons per output bucket")
    ap.add_argument("--plateau", type=int, default=3, help="evaluations without a significant gain")
    ap.add_argument("--engine", default=str(ROOT / "build" / "nsce"))
    ap.add_argument("--nodes", type=int, default=20000)
    ap.add_argument("--rounds", type=int, default=100, help="opening pairs per evaluation (games = 2x)")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--ref-n", type=int, default=300)
    ap.add_argument("--max-abs-cp", type=float, default=8.0)
    ap.add_argument("--poll", type=int, default=120, help="seconds between checks")
    ap.add_argument("--max-evals", type=int, default=0)
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    state = args.outdir / "evals.jsonl"
    rows = [json.loads(l) for l in state.read_text().splitlines() if l.strip()] if state.exists() else []
    done = {r["superbatch"] for r in rows}
    while True:
        alive = unit_active(args.unit) if args.unit else True
        found = checkpoints(args.ckpt_dir)
        due = sorted(sb for sb in found if sb % args.every == 0 and sb not in done)
        if not alive and found and max(found) not in done:
            due = sorted(set(due) | {max(found)})  # always score the final checkpoint
        if due:
            sb = due[-1]  # newest first; older ones that were skipped stay skipped
            for old in due[:-1]:
                done.add(old)
            row = evaluate(sb, found[sb], args)
            rows.append(row)
            done.add(sb)
            with state.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            write_md(rows, args.outdir / "evals.md")
            print(json.dumps(row), flush=True)
            l1min = row.get("l1_alive_min")
            if args.abort_dead_bucket and l1min is not None and l1min < args.min_alive_l1:
                print(
                    f"DEAD_BUCKET: min alive L1 neurons = {l1min}/16 (< {args.min_alive_l1}), per-bucket={row.get('l1_alive')}",
                    flush=True,
                )
                if args.unit:
                    subprocess.run(["systemctl", "--user", "stop", args.unit])
                return 2
            if plateau(rows, args.plateau):
                print(f"PLATEAU: no gain beyond the error bar in the last {args.plateau} evaluations", flush=True)
                if args.stop_unit and args.unit:
                    subprocess.run(["systemctl", "--user", "stop", args.unit])
                    return 0
            if args.max_evals and len(rows) >= args.max_evals:
                return 0
            continue
        if not alive:
            return 0
        time.sleep(args.poll)


if __name__ == "__main__":
    raise SystemExit(main())
