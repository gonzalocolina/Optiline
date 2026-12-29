#!/usr/bin/env python3
"""Check an NSCEPER2 net in the engine against an independent reference.

Three evaluations per FEN:
  C++     the engine's `eval details` nnue field (UseExtras off).
  int     this file's copy of the engine arithmetic: int16 accumulators,
          integer SCReLU or pairwise (rounded to nearest) + int8 first layer, then the float32
          layers in the engine's order. It must equal C++ exactly.
  float   the same weights, dequantised, with float activations: the net
          bullet trained, up to weight rounding. |float - C++| measures what
          activation quantisation costs; the gate (default 8 cp) catches a
          broken export, not a weak net.

Features come from bullet's own view of a position (bulletformat::ChessBoard,
side-to-move relative, ChessBucketsMirrored), not from the engine's
per2_feature, so a disagreement between trainer and engine shows up here.

    .venv/bin/python tools/per2_ref.py --net nets/x.bin --engine build/nsce --n 2000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

from pack_nsceper2 import FEATURES, L2, L2_V3_IN, L3, PP3_FEATURES, PSQT_SCALE, V6_EXTRA_FEATURES, read_shape, reconstruct_v4_w0  # noqa: E402

PP3_FWD = {
    (1, 0): 0,
    (-1, 1): 1,
    (0, 1): 2,
    (1, 1): 3,
    (-1, 2): 4,
    (0, 2): 5,
    (1, 2): 6,
    (0, 3): 7,
}
PP3_OPP = {
    (0, -3): 0,
    (-1, -2): 1, (0, -2): 2, (1, -2): 3,
    (-1, -1): 4, (0, -1): 5, (1, -1): 6,
    (-1, 0): 7, (1, 0): 8,
    (-1, 1): 9, (0, 1): 10, (1, 1): 11,
    (-1, 2): 12, (0, 2): 13, (1, 2): 14,
    (0, 3): 15,
}


def pp3_features(fen: str) -> tuple[list[int], list[int]]:
    pieces, stm = parse_fen(fen)
    rel = (lambda s: s) if stm == 0 else (lambda s: s ^ 56)
    ksq = next(rel(s) for c, pt, s in pieces if pt == 5 and c == stm)
    opp_ksq = next(rel(s) for c, pt, s in pieces if pt == 5 and c != stm) ^ 56
    stm_flip = 7 if ksq % 8 > 3 else 0
    ntm_flip = 7 if opp_ksq % 8 > 3 else 0

    def extract(own_sq_list: list[int], opp_sq_list: list[int]) -> list[int]:
        feats: list[int] = []
        own_s = sorted(own_sq_list)
        opp_s = sorted(opp_sq_list)
        for i, a in enumerate(own_s):
            for b in own_s[i + 1 :]:
                idx = PP3_FWD.get(((b & 7) - (a & 7), (b >> 3) - (a >> 3)))
                if idx is not None:
                    feats.append((a - 8) * 8 + idx)
        for i, a in enumerate(opp_s):
            for b in opp_s[i + 1 :]:
                idx = PP3_FWD.get(((b & 7) - (a & 7), (b >> 3) - (a >> 3)))
                if idx is not None:
                    feats.append(384 + (a - 8) * 8 + idx)
        for a in own_s:
            for b in opp_s:
                idx = PP3_OPP.get(((b & 7) - (a & 7), (b >> 3) - (a >> 3)))
                if idx is not None:
                    feats.append(768 + (a - 8) * 16 + idx)
        return feats

    s_own = [rel(sq) ^ stm_flip for c, pt, sq in pieces if pt == 0 and c == stm]
    s_opp = [rel(sq) ^ stm_flip for c, pt, sq in pieces if pt == 0 and c != stm]
    n_own = [(rel(sq) ^ 56) ^ ntm_flip for c, pt, sq in pieces if pt == 0 and c != stm]
    n_opp = [(rel(sq) ^ 56) ^ ntm_flip for c, pt, sq in pieces if pt == 0 and c == stm]
    return extract(s_own, s_opp), extract(n_own, n_opp)


def psk_features(fen: str) -> tuple[list[int], list[int]]:
    """Phase 2.4: PawnStruct (384, offsets 1536..1919) + symmetric KingShield (144, offsets 1920..2063)."""
    pieces, stm = parse_fen(fen)
    rel = (lambda s: s) if stm == 0 else (lambda s: s ^ 56)
    ksq = next(rel(s) for c, pt, s in pieces if pt == 5 and c == stm)
    opp_ksq = next(rel(s) for c, pt, s in pieces if pt == 5 and c != stm) ^ 56
    stm_flip = 7 if ksq % 8 > 3 else 0
    ntm_flip = 7 if opp_ksq % 8 > 3 else 0

    FILE_A = 0x0101010101010101
    MASK64 = (1 << 64) - 1

    def extract_pstruct(own_sqs: list[int], opp_sqs: list[int]) -> list[int]:
        own = 0
        for s in own_sqs:
            own |= 1 << s
        opp = 0
        for s in opp_sqs:
            opp |= 1 << s
        feats: list[int] = []
        for s in own_sqs:
            f, r = s & 7, s >> 3
            idx = s - 8
            fbb = FILE_A << f
            adj = (FILE_A << (f - 1) if f > 0 else 0) | (FILE_A << (f + 1) if f < 7 else 0)
            above = (MASK64 << (8 * (r + 1))) & MASK64 if r < 7 else 0
            if (opp & (fbb | adj) & above) == 0:
                feats.append(PP3_FEATURES + 0 + idx)
            if (own & adj) == 0:
                feats.append(PP3_FEATURES + 48 + idx)
            if (own & fbb & ~(1 << s)) != 0:
                feats.append(PP3_FEATURES + 96 + idx)
            if (own & adj & ((0xFF << (8 * r)) | (0xFF << (8 * (r - 1))))) != 0:
                feats.append(PP3_FEATURES + 144 + idx)
        for s in opp_sqs:
            f, r = s & 7, s >> 3
            idx = s - 8
            fbb = FILE_A << f
            adj = (FILE_A << (f - 1) if f > 0 else 0) | (FILE_A << (f + 1) if f < 7 else 0)
            below = (1 << (8 * r)) - 1 if r > 0 else 0
            if (own & (fbb | adj) & below) == 0:
                feats.append(PP3_FEATURES + 192 + idx)
            if (opp & adj) == 0:
                feats.append(PP3_FEATURES + 240 + idx)
            if (opp & fbb & ~(1 << s)) != 0:
                feats.append(PP3_FEATURES + 288 + idx)
            if (opp & adj & ((0xFF << (8 * r)) | (0xFF << (8 * (r + 1))))) != 0:
                feats.append(PP3_FEATURES + 336 + idx)
        return feats

    def extract_kshield_side(own_sqs: list[int], opp_sqs: list[int], k_rel: int) -> list[int]:
        own = 0
        for s in own_sqs:
            own |= 1 << s
        opp = 0
        for s in opp_sqs:
            opp |= 1 << s
        kf, kr = k_rel & 7, k_rel >> 3
        slots: list[int] = []
        if kr <= 2 and kf <= 3:
            for df in (-1, 0, 1):
                f = kf + df
                if f < 0 or f > 7:
                    continue
                for dr in (1, 2, 3):
                    sq = (kr + dr) * 8 + f
                    slot = kf * 9 + (df + 1) * 3 + (dr - 1)
                    if (own >> sq) & 1:
                        slots.append(slot)
                    if (opp >> sq) & 1:
                        slots.append(36 + slot)
        return slots

    s_own = [rel(sq) ^ stm_flip for c, pt, sq in pieces if pt == 0 and c == stm]
    s_opp = [rel(sq) ^ stm_flip for c, pt, sq in pieces if pt == 0 and c != stm]
    n_own = [(rel(sq) ^ 56) ^ ntm_flip for c, pt, sq in pieces if pt == 0 and c != stm]
    n_opp = [(rel(sq) ^ 56) ^ ntm_flip for c, pt, sq in pieces if pt == 0 and c == stm]
    s_feats = extract_pstruct(s_own, s_opp)
    n_feats = extract_pstruct(n_own, n_opp)
    ks_stm = extract_kshield_side(s_own, s_opp, ksq ^ stm_flip)
    ks_ntm = extract_kshield_side(n_own, n_opp, opp_ksq ^ ntm_flip)
    ks_base = PP3_FEATURES + 384
    s_feats += [ks_base + slot for slot in ks_stm] + [ks_base + 72 + slot for slot in ks_ntm]
    n_feats += [ks_base + slot for slot in ks_ntm] + [ks_base + 72 + slot for slot in ks_stm]
    return s_feats, n_feats

PIECES = "PNBRQKpnbrqk"
FOLD = (0, 1, 2, 3, 3, 2, 1, 0)
f32 = np.float32


def trunc_div(numer: int, denom: int) -> int:
    """C++ integer `/` (toward zero)."""
    q = abs(numer) // abs(denom)
    return q if (numer >= 0) == (denom > 0) else -q


def parse_fen(fen: str) -> tuple[list[tuple[int, int, int]], int]:
    """[(colour, piece type, square)], side to move (0 white, 1 black)."""
    board, stm, *_ = fen.split()
    pieces = []
    rank, file = 7, 0
    for ch in board:
        if ch == "/":
            rank, file = rank - 1, 0
        elif ch.isdigit():
            file += int(ch)
        else:
            idx = PIECES.index(ch)
            pieces.append((idx // 6, idx % 6, rank * 8 + file))
            file += 1
    return pieces, 0 if stm == "w" else 1


def bullet_features(fen: str, layout: tuple[int, ...]) -> tuple[list[int], list[int], int]:
    """bulletformat ChessBoard + Chess768 + ChessBucketsMirrored: stm and ntm features."""
    expanded = [layout[(sq // 8) * 4 + FOLD[sq % 8]] for sq in range(64)]
    pieces, stm = parse_fen(fen)
    rel = (lambda s: s) if stm == 0 else (lambda s: s ^ 56)
    ksq = next(rel(s) for c, pt, s in pieces if pt == 5 and c == stm)
    opp_ksq = next(rel(s) for c, pt, s in pieces if pt == 5 and c != stm) ^ 56

    def get(k: int) -> tuple[int, int]:
        return (7 if k % 8 > 3 else 0), 768 * expanded[k]

    stm_flip, stm_bucket = get(ksq)
    ntm_flip, ntm_bucket = get(opp_ksq)
    s_feats, n_feats = [], []
    for c, pt, sq in pieces:
        own = 0 if c == stm else 1
        r = rel(sq)
        s_feats.append(stm_bucket + (((0, 384)[own] + 64 * pt + r) ^ stm_flip))
        n_feats.append(ntm_bucket + (((384, 0)[own] + 64 * pt + (r ^ 56)) ^ ntm_flip))
    return s_feats, n_feats, len(pieces)


class Per2Net:
    def __init__(self, path: Path) -> None:
        data = path.read_bytes()
        self.shape = read_shape(data)
        s = self.shape
        self.qa, self.qb, self.scale, self.shift = s.qa, 64, 400, s.pair_shift
        off = s.header_size
        blocks = {}
        for name, n in s.blocks():
            blocks[name] = data[off : off + n]
            off += n
        ft, ob = s.ft, s.out_buckets
        w0_dtype = "i1" if s.w0_bits == 8 else "<i2"
        if s.arch == 3:
            self.w0 = reconstruct_v4_w0(
                blocks["w0_base"], blocks["w0_u"], blocks["w0_v"], s.in_buckets, ft, s.rank, s.uv_mul
            )
        elif s.arch in (2, 4, 5) and s.in_buckets > 1:
            base = np.frombuffer(blocks["w0_base"], "i1").reshape(FEATURES, ft).astype(np.int64)
            delta = np.frombuffer(blocks["w0_delta"], "i1").reshape(s.in_buckets, FEATURES, ft).astype(np.int64)
            self.w0 = np.clip(base[None, :, :] + delta, -127, 127).reshape(s.in_buckets * FEATURES, ft)
        else:
            self.w0 = np.frombuffer(blocks["w0"], w0_dtype).reshape(s.in_buckets * FEATURES, ft).astype(np.int64)
        self.w0_pp3 = (
            np.frombuffer(blocks["w0_pp3"], "i1").reshape(s.extra_features, ft).astype(np.int64)
            if s.extra_features
            else None
        )
        self.b0 = np.frombuffer(blocks["b0"], "<i2").astype(np.int64)
        self.psqt = None
        self.psqt_pp3 = None
        if s.arch in (2, 3, 4, 5):
            if s.arch == 3 or s.in_buckets > 1:
                pb = np.frombuffer(blocks["psqt_base"], "<i2").reshape(FEATURES, ob).astype(np.int64)
                pd = np.frombuffer(blocks["psqt_delta"], "<i2").reshape(s.in_buckets, FEATURES, ob).astype(np.int64)
                self.psqt = np.clip(pb[None, :, :] + pd, -32768, 32767).reshape(s.in_buckets * FEATURES, ob)
            else:
                self.psqt = np.frombuffer(blocks["psqt"], "<i2").reshape(FEATURES, ob).astype(np.int64)
            if s.extra_features:
                self.psqt_pp3 = np.frombuffer(blocks["psqt_pp3"], "<i2").reshape(s.extra_features, ob).astype(np.int64)
        if s.arch == 0:
            self.w1 = np.frombuffer(blocks["w1"], "<i2").reshape(ob, 2 * ft).astype(np.int64)
            self.b1 = np.frombuffer(blocks["b1"], "<i4").astype(np.int64)
        else:
            l2_in = L2_V3_IN if s.arch in (2, 3, 4, 5) else L2
            self.l1w = np.frombuffer(blocks["l1w"], "i1").reshape(ob, L2, ft).astype(np.int64)
            self.l1b = np.frombuffer(blocks["l1b"], "<f4").reshape(ob, L2)
            # [bucket][output][input] -> [bucket][input][output], the engine's loop order
            self.l2w_t = np.ascontiguousarray(
                np.frombuffer(blocks["l2w"], "<f4").reshape(ob, L3, l2_in).transpose(0, 2, 1)
            )
            self.l2b = np.frombuffer(blocks["l2b"], "<f4").reshape(ob, L3)
            self.l3w = np.frombuffer(blocks["l3w"], "<f4").reshape(ob, L3)
            self.l3b = np.frombuffer(blocks["l3b"], "<f4")
            self.dequant = f32((1 << self.shift) / (self.qa * self.qa * self.qb))

    def _accs(self, fen: str) -> tuple[np.ndarray, np.ndarray, int, list[int], list[int]]:
        s_feats, n_feats, n = bullet_features(fen, self.shape.layout)
        wrap = lambda a: ((a + 32768) % 65536) - 32768  # noqa: E731  int16 wrap, as the engine
        us = self.b0 + self.w0[s_feats].sum(0)
        them = self.b0 + self.w0[n_feats].sum(0)
        if self.w0_pp3 is not None:
            s_pp3, n_pp3 = pp3_features(fen)
            if self.shape.arch == 5:
                s_psk, n_psk = psk_features(fen)
                s_pp3 = s_pp3 + s_psk
                n_pp3 = n_pp3 + n_psk
            if s_pp3:
                us = us + self.w0_pp3[s_pp3].sum(0)
            if n_pp3:
                them = them + self.w0_pp3[n_pp3].sum(0)
        return wrap(us), wrap(them), n, s_feats, n_feats

    def _bucket(self, fen: str, pieces: int) -> int:
        if self.shape.out_buckets <= 1:
            return 0
        mat_b = (min(max(pieces, 2), 32) - 2) // 4
        if self.shape.out_buckets == 8:
            return mat_b
        pcs, _ = parse_fen(fen)
        has_q = 1 if any(pt == 4 for _, pt, _ in pcs) else 0
        n_pawns = sum(1 for _, pt, _ in pcs if pt == 0)
        pawns_hi = 1 if n_pawns >= 10 else 0
        return mat_b * 4 + has_q * 2 + pawns_hi

    def eval_int(self, fen: str) -> int:
        us, them, n, s_feats, n_feats = self._accs(fen)
        b = self._bucket(fen, n)
        qa, qb, ft = self.qa, self.qb, self.shape.ft
        if self.shape.arch == 0:
            x = np.clip(np.concatenate([us, them]), 0, qa)
            total = int((x * x * self.w1[b]).sum())
            total = trunc_div(total, qa) + int(self.b1[b])
            return trunc_div(total * self.scale, qa * qb)
        half = ft // 2
        act = np.concatenate(
            [
                (np.clip(a[:half], 0, qa) * np.clip(a[half:], 0, qa) + (1 << (self.shift - 1))) >> self.shift
                for a in (us, them)
            ]
        )
        l1 = (self.l1w[b] * act).sum(1)  # exact int64
        if self.shape.arch in (2, 3, 4, 5):
            raw_l1 = l1.astype(f32) * self.dequant + self.l1b[b]
            core = np.clip(raw_l1[:15], f32(0), f32(1))
            h1 = np.concatenate([core * core, core])
            skip = f32(raw_l1[15])
            l2_in = L2_V3_IN
        else:
            h1 = np.clip(l1.astype(f32) * self.dequant + self.l1b[b], f32(0), f32(1))
            h1 = h1 * h1
            skip = f32(0.0)
            l2_in = L2
        h2 = self.l2b[b].copy()
        for j in range(l2_in):
            h2 = h2 + self.l2w_t[b][j] * h1[j]
        h2 = np.clip(h2, f32(0), f32(1))
        h2 = h2 * h2
        out = f32(f32(self.l3b[b]) + skip)
        for k in range(L3):
            out = f32(out + f32(self.l3w[b][k] * h2[k]))
        if self.psqt is not None:
            p_diff = int(self.psqt[s_feats, b].sum() - self.psqt[n_feats, b].sum())
            if self.psqt_pp3 is not None:
                s_pp3, n_pp3 = pp3_features(fen)
                if self.shape.arch == 5:
                    s_psk, n_psk = psk_features(fen)
                    s_pp3 = s_pp3 + s_psk
                    n_pp3 = n_pp3 + n_psk
                p_diff += int(self.psqt_pp3[s_pp3, b].sum() if s_pp3 else 0) - int(
                    self.psqt_pp3[n_pp3, b].sum() if n_pp3 else 0
                )
            out = f32(out + f32(f32(p_diff) * f32(1.0 / PSQT_SCALE)))
        return int(f32(out * f32(self.scale)))

    def eval_float(self, fen: str) -> float:
        us, them, n, s_feats, n_feats = self._accs(fen)
        b = self._bucket(fen, n)
        qa, qb, ft = self.qa, self.qb, self.shape.ft
        if self.shape.arch == 0:
            x = np.clip(np.concatenate([us, them]) / qa, 0.0, 1.0)
            return float(((x * x) @ (self.w1[b] / qb) + self.b1[b] / (qa * qb)) * self.scale)
        half = ft // 2
        act = np.concatenate(
            [np.clip(a[:half] / qa, 0.0, 1.0) * np.clip(a[half:] / qa, 0.0, 1.0) for a in (us, them)]
        )
        raw_l1 = (self.l1w[b] / qb) @ act + self.l1b[b].astype(np.float64)
        if self.shape.arch in (2, 3, 4, 5):
            core = np.clip(raw_l1[:15], 0.0, 1.0)
            h1 = np.concatenate([core * core, core])
            skip = float(raw_l1[15])
        else:
            h1 = np.clip(raw_l1, 0.0, 1.0) ** 2
            skip = 0.0
        l2w = self.l2w_t[b].T.astype(np.float64)
        h2 = np.clip(l2w @ h1 + self.l2b[b], 0.0, 1.0) ** 2
        out = float(self.l3w[b].astype(np.float64) @ h2 + self.l3b[b]) + skip
        if self.psqt is not None:
            p_diff = float(self.psqt[s_feats, b].sum() - self.psqt[n_feats, b].sum())
            if self.psqt_pp3 is not None:
                s_pp3, n_pp3 = pp3_features(fen)
                if self.shape.arch == 5:
                    s_psk, n_psk = psk_features(fen)
                    s_pp3 = s_pp3 + s_psk
                    n_pp3 = n_pp3 + n_psk
                p_diff += float(self.psqt_pp3[s_pp3, b].sum() if s_pp3 else 0) - float(
                    self.psqt_pp3[n_pp3, b].sum() if n_pp3 else 0
                )
            out += p_diff / PSQT_SCALE
        return float(out * self.scale)


def load_fens(path: Path, limit: int) -> list[str]:
    fens: list[str] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                fen = str(json.loads(line).get("fen", "")).strip()
            else:
                parts = line.split()
                fen = " ".join(parts[:4] + ["0", "1"]) if len(parts) >= 4 else ""
            if fen:
                fens.append(fen)
            if len(fens) >= limit:
                break
    if not fens:
        raise SystemExit(f"no FENs in {path}")
    return fens


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--net", type=Path, required=True)
    parser.add_argument("--engine", type=Path, default=ROOT / "build" / "nsce")
    parser.add_argument("--fens", type=Path, default=ROOT / "train/data/lichess_evals_1m.jsonl")
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--max-abs-cp", type=float, default=8.0)
    parser.add_argument("--json", type=Path, help="write the summary here")
    args = parser.parse_args()

    from uci_common import UciEngine

    net = Per2Net(args.net)
    fens = load_fens(args.fens, args.n * 2)
    options = {
        "UseNNUE": "true",
        "EvalFile": str(args.net.resolve()),
        "UseExtras": "false",
        "Hash": "16",
        "Threads": "1",
    }

    def boot() -> UciEngine:
        eng = UciEngine([str(args.engine)], "nsce", cwd=ROOT)
        eng.apply_options(options)
        return eng

    engine = boot()
    n_ok = n_skip = n_int_mismatch = 0
    max_int = 0
    float_errs: list[float] = []
    try:
        for fen in fens:
            if n_ok >= args.n:
                break
            try:
                details = engine.evaluate_details(fen)
            except RuntimeError:
                n_skip += 1
                engine.close()
                engine = boot()
                continue
            cpp = int(details["nnue"])
            q = net.eval_int(fen)
            err = abs(q - cpp)
            if err:
                n_int_mismatch += 1
                if n_int_mismatch <= 5:
                    print(f"int mismatch fen={fen!r} python={q} engine={cpp}", file=sys.stderr)
            max_int = max(max_int, err)
            float_errs.append(abs(net.eval_float(fen) - cpp))
            n_ok += 1
    finally:
        engine.close()

    errs = np.array(float_errs) if float_errs else np.zeros(1)
    summary = {
        "net": str(args.net),
        "engine": str(args.engine),
        "arch": {0: "simple", 1: "layered", 2: "layered_v3", 3: "layered_v4", 4: "layered_v5", 5: "layered_v6"}[net.shape.arch],
        "ft": net.shape.ft,
        "in_buckets": net.shape.in_buckets,
        "n": n_ok,
        "skipped": n_skip,
        "int_mismatches": n_int_mismatch,
        "max_abs_int_minus_cpp": max_int,
        "float_minus_cpp_mean": round(float(errs.mean()), 4),
        "float_minus_cpp_p99": round(float(np.percentile(errs, 99)), 4),
        "float_minus_cpp_max": round(float(errs.max()), 4),
        "gate_cp": args.max_abs_cp,
    }
    ok = n_ok >= args.n and n_int_mismatch == 0 and summary["float_minus_cpp_max"] <= args.max_abs_cp
    summary["pass"] = ok
    print(json.dumps(summary))
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2) + "\n")
    if n_ok < args.n:
        print(f"FAIL: only {n_ok} valid FENs, need {args.n}")
    elif n_int_mismatch:
        print("FAIL: the Python copy of the engine arithmetic disagrees with C++")
    elif not ok:
        print("FAIL: float reference vs C++ exceeds the gate")
    else:
        print("PASS")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
