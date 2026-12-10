#!/usr/bin/env python3
"""Pack king-bucketed NSCEPER2 nets (engine/src/nnue_per2.cpp).

From a bullet checkpoint of train/bullet_nsce_kb_binpack.rs:
    pack_nsceper2.py --from-quantised train/.../nsce-100/quantised.bin -o nets/x.bin

A random net of a given shape, for speed and size budgets before training
(the weights mean nothing; their scale is set so activations look plausible):
    pack_nsceper2.py --random --arch layered --ft 1536 --layout kb10 -o /tmp/x.bin

quantised.bin is the 56-byte NSCEQB01 header the graph writes (arch, ft,
input buckets, output buckets, layout), then bullet's blocks in engine order,
then bullet's padding to a multiple of 64 bytes. Engine file layout
(little-endian):
    magic[8] = NSCEPER2
    i32 version=1 arch ft in_buckets out_buckets l2 l3 qa qb scale pair_shift
    u8  layout[32]
    i16 w0[in_buckets * 768][ft], i16 b0[ft]
    arch 0 (simple): i16 w1[out][2 * ft], i32 b1[out]
    arch 1 (layered): i8 l1w[out][16][ft], f32 l1b[out][16],
                      f32 l2w[out][32][16], f32 l2b[out][32],
                      f32 l3w[out][32], f32 l3b[out]
"""

from __future__ import annotations

import argparse
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

MAGIC = b"NSCEPER2"
QB_MAGIC_V1 = b"NSCEQB01"
QB_MAGIC_V2 = b"NSCEQB02"
QB_MAGIC = QB_MAGIC_V1
QB_HEADER = 8 + 4 * 4 + 32
VERSION_V1 = 1
VERSION_V2 = 2
VERSION = VERSION_V2
FEATURES = 768
L2 = 16
L3 = 32
QA_V1 = 255
QA_V2 = 127
QA = QA_V2
QB = 64
SCALE = 400
PAIR_SHIFT_V1 = 9
PAIR_SHIFT_V2 = 7
PAIR_SHIFT = PAIR_SHIFT_V2
MAX_FT = 2048
ARCHS = {"simple": 0, "layered": 1}

# Must match layout() in train/bullet_nsce_kb_binpack.rs (a test checks it).
# Rank-major, files a-d; files e-h are mirrored onto them.
LAYOUTS: dict[str, tuple[int, ...]] = {
    "kb1": (0,) * 32,
    "kb4": (0, 0, 1, 1, 2, 2, 2, 2) + (3,) * 24,
    "kb8": (0, 1, 2, 3, 4, 4, 5, 5) + (6,) * 8 + (7,) * 16,
    "kb10": (0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7) + (8,) * 8 + (9,) * 8,
    "kb16": (0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 9, 9, 10, 10, 11, 11)
    + (12, 12, 13, 13) * 2
    + (14, 14, 15, 15) * 2,
}


@dataclass(frozen=True)
class Shape:
    arch: int
    ft: int
    layout: tuple[int, ...]
    out_buckets: int = 8
    w0_bits: int = 8

    @property
    def in_buckets(self) -> int:
        return max(self.layout) + 1

    @property
    def version(self) -> int:
        return VERSION_V2 if self.w0_bits == 8 else VERSION_V1

    @property
    def qa(self) -> int:
        return QA_V2 if self.w0_bits == 8 else QA_V1

    @property
    def pair_shift(self) -> int:
        if self.arch != 1:
            return 0
        return PAIR_SHIFT_V2 if self.w0_bits == 8 else PAIR_SHIFT_V1

    def check(self) -> None:
        if self.arch not in (0, 1):
            raise ValueError(f"arch {self.arch}: 0 simple or 1 layered")
        if self.w0_bits not in (8, 16):
            raise ValueError(f"w0_bits {self.w0_bits}: 8 or 16")
        if self.ft < 64 or self.ft > MAX_FT or self.ft % 64:
            raise ValueError(f"ft {self.ft}: a multiple of 64 up to {MAX_FT}")
        if len(self.layout) != 32 or min(self.layout) < 0:
            raise ValueError("layout needs 32 non-negative entries")
        if sorted(set(self.layout)) != list(range(self.in_buckets)):
            raise ValueError(f"layout {self.layout} skips a bucket")
        if self.out_buckets not in (1, 8):
            raise ValueError(f"out_buckets {self.out_buckets}: 1 or 8")

    def blocks(self) -> list[tuple[str, int]]:
        """(name, bytes) after the header, in file order."""
        ob, ft = self.out_buckets, self.ft
        w0_elem = 1 if self.w0_bits == 8 else 2
        common = [("w0", self.in_buckets * FEATURES * ft * w0_elem), ("b0", ft * 2)]
        if self.arch == 0:
            return common + [("w1", ob * 2 * ft * 2), ("b1", ob * 4)]
        return common + [
            ("l1w", ob * L2 * ft),
            ("l1b", ob * L2 * 4),
            ("l2w", ob * L3 * L2 * 4),
            ("l2b", ob * L3 * 4),
            ("l3w", ob * L3 * 4),
            ("l3b", ob * 4),
        ]

    def header(self) -> bytes:
        l2, l3, shift = (L2, L3, self.pair_shift) if self.arch == 1 else (0, 0, 0)
        fields = (self.version, self.arch, self.ft, self.in_buckets, self.out_buckets, l2, l3, self.qa, QB, SCALE, shift)
        return MAGIC + struct.pack("<11i", *fields) + bytes(self.layout)

    def file_size(self) -> int:
        return len(self.header()) + sum(n for _, n in self.blocks())


def write_per2(path: Path, shape: Shape, blobs: dict[str, bytes]) -> None:
    shape.check()
    for name, n in shape.blocks():
        if len(blobs[name]) != n:
            raise ValueError(f"{name} is {len(blobs[name])} bytes, expected {n}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as out:
        out.write(shape.header())
        for name, _ in shape.blocks():
            out.write(blobs[name])
    if path.stat().st_size != shape.file_size():
        raise RuntimeError(f"{path} is {path.stat().st_size} bytes, expected {shape.file_size()}")


def read_shape(data: bytes) -> Shape:
    """Shape of an NSCEPER2 file."""
    if data[:8] != MAGIC:
        raise ValueError("not an NSCEPER2 file")
    version, arch, ft, in_b, ob, _l2, _l3, qa, qb, scale, shift = struct.unpack_from("<11i", data, 8)
    if version == VERSION_V1:
        w0_bits, exp_qa, exp_shift = 16, QA_V1, PAIR_SHIFT_V1
    elif version == VERSION_V2:
        w0_bits, exp_qa, exp_shift = 8, QA_V2, PAIR_SHIFT_V2
    else:
        raise ValueError(f"unsupported header version={version}")
    if (qa, qb, scale) != (exp_qa, QB, SCALE):
        raise ValueError(f"unsupported header version={version} qa={qa} qb={qb} scale={scale}")
    shape = Shape(arch, ft, tuple(data[52:84]), ob, w0_bits=w0_bits)
    shape.check()
    if shape.in_buckets != in_b:
        raise ValueError(f"header says {in_b} input buckets, layout names {shape.in_buckets}")
    if arch == 1 and shift != exp_shift:
        raise ValueError(f"pair shift {shift}")
    return shape


def split_blocks(shape: Shape, data: bytes, offset: int) -> dict[str, bytes]:
    blobs: dict[str, bytes] = {}
    for name, n in shape.blocks():
        blobs[name] = data[offset : offset + n]
        if len(blobs[name]) != n:
            raise ValueError(f"{name} is truncated: {len(blobs[name])} of {n} bytes")
        offset += n
    return blobs


def pack_from_quantised(data: bytes) -> tuple[Shape, dict[str, bytes]]:
    """Shape and blocks of a quantised.bin written by bullet_nsce_kb_binpack.rs."""
    if data[:8] == QB_MAGIC_V1:
        w0_bits = 16
    elif data[:8] == QB_MAGIC_V2:
        w0_bits = 8
    else:
        raise ValueError("quantised.bin lacks NSCEQB01/NSCEQB02 header: not from bullet_nsce_kb_binpack.rs")
    arch, ft, in_b, ob = struct.unpack_from("<4i", data, 8)
    shape = Shape(arch, ft, tuple(data[24:56]), ob, w0_bits=w0_bits)
    shape.check()
    if shape.in_buckets != in_b:
        raise ValueError(f"header says {in_b} input buckets, layout names {shape.in_buckets}")
    blobs = split_blocks(shape, data, QB_HEADER)
    used = QB_HEADER + sum(n for _, n in shape.blocks())
    tail = data[used:]
    # bullet pads with "bullet" repeated up to the next multiple of 64.
    if len(tail) >= 64 or len(data) % 64 or tail != (b"bullet" * 11)[: len(tail)]:
        raise ValueError(f"{len(tail)} unexpected trailing bytes: the graph and this packer disagree on the shape")
    return shape, blobs


def random_blobs(shape: Shape, seed: int, b0_mean: float = 40.0) -> dict[str, bytes]:
    """Random weights of a shape. A lower b0_mean makes the accumulators, and
    so the layered head's L1 input, sparser (trained nets are sparse)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    ft, ob = shape.ft, shape.out_buckets
    if shape.w0_bits == 8:
        blobs = {
            "w0": np.clip(rng.normal(0, 12, shape.in_buckets * FEATURES * ft), -126, 126).astype("i1").tobytes(),
            "b0": np.clip(rng.normal(b0_mean * 0.5, 30, ft), -252, 252).astype("<i2").tobytes(),
        }
    else:
        blobs = {
            "w0": np.clip(rng.normal(0, 24, shape.in_buckets * FEATURES * ft), -504, 504).astype("<i2").tobytes(),
            "b0": np.clip(rng.normal(b0_mean, 60, ft), -504, 504).astype("<i2").tobytes(),
        }
    if shape.arch == 0:
        blobs["w1"] = rng.integers(-127, 128, ob * 2 * ft).astype("<i2").tobytes()
        blobs["b1"] = rng.integers(-40000, 40000, ob).astype("<i4").tobytes()
    else:
        blobs["l1w"] = np.clip(rng.normal(0, 12, ob * L2 * ft), -127, 127).astype("i1").tobytes()
        blobs["l1b"] = rng.normal(0.2, 0.3, ob * L2).astype("<f4").tobytes()
        blobs["l2w"] = rng.normal(0, 0.4, ob * L3 * L2).astype("<f4").tobytes()
        blobs["l2b"] = rng.normal(0.1, 0.2, ob * L3).astype("<f4").tobytes()
        blobs["l3w"] = rng.normal(0, 0.6, ob * L3).astype("<f4").tobytes()
        blobs["l3b"] = rng.normal(0, 0.1, ob).astype("<f4").tobytes()
    return blobs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-quantised", type=Path, help="bullet quantised.bin")
    src.add_argument("--random", action="store_true", help="random weights of the given shape")
    parser.add_argument("--arch", choices=sorted(ARCHS), default="layered")
    parser.add_argument("--ft", type=int, default=1536)
    parser.add_argument("--layout", choices=sorted(LAYOUTS), default="kb4")
    parser.add_argument("--out-buckets", type=int, default=8)
    parser.add_argument("--w0-bits", type=int, choices=(8, 16), default=8)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--b0-mean", type=float, default=40.0, help="random: mean FT bias (lower = sparser)")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.from_quantised:
        shape, blobs = pack_from_quantised(args.from_quantised.read_bytes())
    else:
        shape = Shape(ARCHS[args.arch], args.ft, LAYOUTS[args.layout], args.out_buckets, w0_bits=args.w0_bits)
        shape.check()
        blobs = random_blobs(shape, args.seed, args.b0_mean)
    write_per2(args.output, shape, blobs)
    arch = "layered" if shape.arch == 1 else "simple"
    print(
        f"wrote {args.output} arch={arch} ft={shape.ft} in_buckets={shape.in_buckets} "
        f"out_buckets={shape.out_buckets} w0_bits={shape.w0_bits} bytes={shape.file_size()}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
