#!/usr/bin/env python3
"""Item 16 with trained first-layer weights: an NSCEPER2 net whose FT comes
from the trained PER1 net and whose head is random.

The layered head's speed depends on how many pairwise outputs are nonzero, and
that is set by the FT weights and biases. No king-bucketed net is trained yet,
so this copies the trained PER1 FT (768 x 1024, QA 255, same feature order as
NSCEPER2 within a bucket) into every bucket. For FT > 1024 it repeats neurons
from the start. Mirrored perspectives then see a mirrored board through the
same weights, which is still a position the trained FT has learned to encode.
L1/L2/L3 stay random: their cost does not depend on their values.

  .venv/bin/python experiments/20261210_per2_kb_engine/transplant_per1.py \
      --arch layered --ft 1536 --layout kb4 -o build-per2/nets/trained_ft/layered.bin
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

import pack_nsceper2 as pack  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per1", type=Path, default=ROOT / "nets/nsceper1_simple1024_test80.bin")
    ap.add_argument("--arch", choices=sorted(pack.ARCHS), default="layered")
    ap.add_argument("--ft", type=int, default=1536)
    ap.add_argument("--layout", choices=sorted(pack.LAYOUTS), default="kb4")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("-o", "--output", type=Path, required=True)
    args = ap.parse_args()

    data = args.per1.read_bytes()
    if data[:8] != b"NSCEPER1":
        raise SystemExit(f"{args.per1} is not NSCEPER1")
    hidden, features, _buckets, _l2, _l3, qa, _qb, _scale = struct.unpack_from("<8i", data, 8)
    if features != pack.FEATURES or qa != pack.QA:
        raise SystemExit(f"need a 768-input QA {pack.QA} net, got features={features} qa={qa}")
    off = 8 + 32
    w0 = np.frombuffer(data, "<i2", features * hidden, off).reshape(features, hidden)
    b0 = np.frombuffer(data, "<i2", hidden, off + features * hidden * 2)

    shape = pack.Shape(pack.ARCHS[args.arch], args.ft, pack.LAYOUTS[args.layout])
    shape.check()
    cols = np.arange(args.ft) % hidden
    blobs = pack.random_blobs(shape, args.seed)
    blobs["w0"] = np.tile(w0[:, cols], (shape.in_buckets, 1)).astype("<i2").tobytes()
    blobs["b0"] = b0[cols].astype("<i2").tobytes()
    pack.write_per2(args.output, shape, blobs)
    print(f"wrote {args.output} arch={args.arch} ft={args.ft} layout={args.layout} from {args.per1.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
