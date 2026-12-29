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
QB_MAGIC_V3 = b"NSCEQB03"
QB_MAGIC_V4 = b"NSCEQB04"
QB_MAGIC_V5 = b"NSCEQB05"
QB_MAGIC_V6 = b"NSCEQB06"
QB_MAGIC = QB_MAGIC_V1
QB_HEADER = 8 + 4 * 4 + 32
QB_HEADER_V4 = QB_HEADER + 4
VERSION_V1 = 1
VERSION_V2 = 2
VERSION_V3 = 3
VERSION_V4 = 4
VERSION_V5 = 5
VERSION_V6 = 6
VERSION = VERSION_V2
FEATURES = 768
PP3_FEATURES = 1536
V6_EXTRA_FEATURES = 1536 + 384 + 144
L2 = 16
L2_V3_IN = 30
L3 = 32
PSQT_SCALE = 128
QA_V1 = 255
QA_V2 = 127
QA = QA_V2
QB = 64
SCALE = 400
PAIR_SHIFT_V1 = 9
PAIR_SHIFT_V2 = 7
PAIR_SHIFT = PAIR_SHIFT_V2
MAX_FT = 2048
ARCHS = {"simple": 0, "layered": 1, "layered_v3": 2, "layered_v4": 3, "layered_v5": 4, "layered_v6": 5}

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
    rank: int = 0
    uv_mul: int = 0

    @property
    def in_buckets(self) -> int:
        return max(self.layout) + 1

    @property
    def version(self) -> int:
        if self.arch == 5:
            return VERSION_V6
        if self.arch == 4:
            return VERSION_V5
        if self.arch == 3:
            return VERSION_V4
        if self.arch == 2:
            return VERSION_V3
        return VERSION_V2 if self.w0_bits == 8 else VERSION_V1

    @property
    def extra_features(self) -> int:
        if self.arch == 5:
            return V6_EXTRA_FEATURES
        if self.arch == 4:
            return PP3_FEATURES
        return 0

    @property
    def qa(self) -> int:
        return QA_V2 if (self.w0_bits == 8 or self.arch >= 2) else QA_V1

    @property
    def pair_shift(self) -> int:
        if self.arch == 0:
            return 0
        return PAIR_SHIFT_V2 if (self.w0_bits == 8 or self.arch >= 2) else PAIR_SHIFT_V1

    @property
    def header_size(self) -> int:
        return 84 + (12 if self.arch == 3 else 0)

    def check(self) -> None:
        if self.arch not in (0, 1, 2, 3, 4, 5):
            raise ValueError(f"arch {self.arch}: 0 simple, 1 layered, 2 layered_v3, 3 layered_v4, 4 layered_v5, or 5 layered_v6")
        if self.w0_bits not in (8, 16):
            raise ValueError(f"w0_bits {self.w0_bits}: 8 or 16")
        if self.arch in (2, 3, 4, 5) and self.w0_bits != 8:
            raise ValueError("layered_v3/v4/v5/v6 require w0_bits=8")
        if self.arch == 3 and not (1 <= self.rank <= 128):
            raise ValueError(f"layered_v4 rank {self.rank}: expected 1..128")
        if self.ft < 64 or self.ft > MAX_FT or self.ft % 64:
            raise ValueError(f"ft {self.ft}: a multiple of 64 up to {MAX_FT}")
        if len(self.layout) != 32 or min(self.layout) < 0:
            raise ValueError("layout needs 32 non-negative entries")
        if sorted(set(self.layout)) != list(range(self.in_buckets)):
            raise ValueError(f"layout {self.layout} skips a bucket")
        if self.out_buckets not in (1, 8, 32):
            raise ValueError(f"out_buckets {self.out_buckets}: 1, 8, or 32")
        if self.arch in (0, 1) and self.out_buckets == 32:
            raise ValueError("out_buckets=32 requires layered_v3/v4/v5/v6")
        if self.arch in (2, 3, 4, 5) and self.out_buckets not in (8, 32):
            raise ValueError("layered_v3/v4/v5/v6 require out_buckets in (8, 32)")

    def blocks(self) -> list[tuple[str, int]]:
        """(name, bytes) after the header, in file order."""
        ob, ft = self.out_buckets, self.ft
        w0_elem = 1 if self.w0_bits == 8 else 2
        if self.arch == 3:
            return [
                ("w0_base", FEATURES * ft),
                ("w0_u", self.in_buckets * FEATURES * self.rank),
                ("w0_v", ft * self.rank),
                ("b0", ft * 2),
                ("psqt_base", FEATURES * ob * 2),
                ("psqt_delta", self.in_buckets * FEATURES * ob * 2),
                ("l1w", ob * L2 * ft),
                ("l1b", ob * L2 * 4),
                ("l2w", ob * L3 * L2_V3_IN * 4),
                ("l2b", ob * L3 * 4),
                ("l3w", ob * L3 * 4),
                ("l3b", ob * 4),
            ]
        if self.arch in (2, 4, 5):
            out: list[tuple[str, int]] = []
            if self.in_buckets > 1:
                out.append(("w0_base", FEATURES * ft))
                out.append(("w0_delta", self.in_buckets * FEATURES * ft))
            else:
                out.append(("w0", FEATURES * ft))
            if self.extra_features:
                out.append(("w0_pp3", self.extra_features * ft))
            out.append(("b0", ft * 2))
            if self.in_buckets > 1:
                out.append(("psqt_base", FEATURES * ob * 2))
                out.append(("psqt_delta", self.in_buckets * FEATURES * ob * 2))
            else:
                out.append(("psqt", FEATURES * ob * 2))
            if self.extra_features:
                out.append(("psqt_pp3", self.extra_features * ob * 2))
            return out + [
                ("l1w", ob * L2 * ft),
                ("l1b", ob * L2 * 4),
                ("l2w", ob * L3 * L2_V3_IN * 4),
                ("l2b", ob * L3 * 4),
                ("l3w", ob * L3 * 4),
                ("l3b", ob * 4),
            ]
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
        l2, l3, shift = (L2, L3, self.pair_shift) if self.arch in (1, 2, 3, 4, 5) else (0, 0, 0)
        fields = (self.version, self.arch, self.ft, self.in_buckets, self.out_buckets, l2, l3, self.qa, QB, SCALE, shift)
        hdr = MAGIC + struct.pack("<11i", *fields) + bytes(self.layout)
        if self.arch == 3:
            hdr += struct.pack("<3i", self.rank, self.uv_mul, 0)
        return hdr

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
    rank = 0
    uv_mul = 0
    if version == VERSION_V1:
        w0_bits, exp_qa, exp_shift = 16, QA_V1, PAIR_SHIFT_V1
    elif version == VERSION_V2:
        w0_bits, exp_qa, exp_shift = 8, QA_V2, PAIR_SHIFT_V2
    elif version in (VERSION_V3, VERSION_V5, VERSION_V6):
        w0_bits, exp_qa, exp_shift = 8, QA_V2, PAIR_SHIFT_V2
    elif version == VERSION_V4:
        w0_bits, exp_qa, exp_shift = 8, QA_V2, PAIR_SHIFT_V2
        rank, uv_mul, reserved = struct.unpack_from("<3i", data, 84)
        if reserved != 0:
            raise ValueError(f"unsupported v4 reserved={reserved}")
    else:
        raise ValueError(f"unsupported header version={version}")
    if (qa, qb, scale) != (exp_qa, QB, SCALE):
        raise ValueError(f"unsupported header version={version} qa={qa} qb={qb} scale={scale}")
    shape = Shape(arch, ft, tuple(data[52:84]), ob, w0_bits=w0_bits, rank=rank, uv_mul=uv_mul)
    shape.check()
    if shape.in_buckets != in_b:
        raise ValueError(f"header says {in_b} input buckets, layout names {shape.in_buckets}")
    if arch in (1, 2, 3, 4, 5) and shift != exp_shift:
        raise ValueError(f"pair shift {shift}")
    return shape


def expand_layout(layout: tuple[int, ...]) -> tuple[int, ...]:
    fold = (0, 1, 2, 3, 3, 2, 1, 0)
    return tuple(layout[(sq // 8) * 4 + fold[sq % 8]] for sq in range(64))


def reconstruct_v4_w0(
    w0_base: bytes, w0_u: bytes, w0_v: bytes, in_buckets: int, ft: int, rank: int, uv_mul: int
):
    """Exact bit-identical match to nnue_per2.cpp v4 low-rank reconstruction."""
    import numpy as np

    base = np.frombuffer(w0_base, "i1").reshape(FEATURES, ft).astype(np.int64)
    u = np.frombuffer(w0_u, "i1").reshape(in_buckets * FEATURES, rank).astype(np.int64)
    v = np.frombuffer(w0_v, "i1").reshape(ft, rank).astype(np.int64)
    dots = u @ v.T  # exact int64 [in_buckets * 768, ft]
    prod = dots * np.int64(uv_mul)
    adj = np.where(prod >= 0, prod + (1 << 19), prod - (1 << 19))
    delta = np.where(adj >= 0, adj >> 20, -((-adj) >> 20)).reshape(in_buckets, FEATURES, ft)
    return np.clip(base[None, :, :] + delta, -127, 127).reshape(in_buckets * FEATURES, ft)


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
    if data[:8] == QB_MAGIC_V4:
        import numpy as np

        arch, ft, in_b, ob = struct.unpack_from("<4i", data, 8)
        layout = tuple(data[24:56])
        (rank,) = struct.unpack_from("<i", data, 56)
        raw_blocks = [
            ("w0_base", FEATURES * ft),
            ("l0u_f32", in_b * FEATURES * rank * 4),
            ("l0v_f32", ft * rank * 4),
            ("b0", ft * 2),
            ("psqt_base", FEATURES * ob * 2),
            ("psqt_delta", in_b * FEATURES * ob * 2),
            ("l1w", ob * L2 * ft),
            ("l1b", ob * L2 * 4),
            ("l2w", ob * L3 * L2_V3_IN * 4),
            ("l2b", ob * L3 * 4),
            ("l3w", ob * L3 * 4),
            ("l3b", ob * 4),
        ]
        off = QB_HEADER_V4
        raw: dict[str, bytes] = {}
        for name, n in raw_blocks:
            raw[name] = data[off : off + n]
            if len(raw[name]) != n:
                raise ValueError(f"{name} is truncated: {len(raw[name])} of {n} bytes")
            off += n
        tail = data[off:]
        if len(tail) >= 64 or len(data) % 64 or tail != (b"bullet" * 11)[: len(tail)]:
            raise ValueError(f"{len(tail)} unexpected trailing bytes in NSCEQB04")

        u = np.frombuffer(raw["l0u_f32"], "<f4").reshape(in_b, FEATURES, rank).astype(np.float64).copy()
        v = np.frombuffer(raw["l0v_f32"], "<f4").reshape(ft, rank).astype(np.float64).copy()
        exp_layout = expand_layout(layout)
        for b in range(in_b):
            for feat in DEAD_W0_FEATURES:
                u[b, feat, :] = 0.0
            for sq in range(64):
                if exp_layout[sq] != b:
                    u[b, 5 * 64 + sq, :] = 0.0
        u_flat = u.reshape(-1, rank)
        for r in range(rank):
            mu = float(np.max(np.abs(u_flat[:, r])))
            mv = float(np.max(np.abs(v[:, r])))
            if mu > 1e-12 and mv > 1e-12:
                s = (mv / mu) ** 0.5
                u_flat[:, r] *= s
                v[:, r] /= s
        u_max = float(np.max(np.abs(u_flat)))
        v_max = float(np.max(np.abs(v)))
        if u_max <= 1e-12 or v_max <= 1e-12:
            u_q = np.zeros_like(u_flat, dtype=np.int8)
            v_q = np.zeros_like(v, dtype=np.int8)
            uv_mul = 0
        else:
            u_scale = u_max / 127.0
            v_scale = v_max / 127.0
            u_q = np.clip(np.rint(u_flat / u_scale), -127, 127).astype(np.int8)
            v_q = np.clip(np.rint(v / v_scale), -127, 127).astype(np.int8)
            uv_mul = int(round(u_scale * v_scale * 127.0 * (1 << 20)))
        shape = Shape(arch, ft, layout, ob, w0_bits=8, rank=rank, uv_mul=uv_mul)
        shape.check()
        if shape.in_buckets != in_b:
            raise ValueError(f"header says {in_b} input buckets, layout names {shape.in_buckets}")
        blobs = {k: v_b for k, v_b in raw.items() if k not in ("l0u_f32", "l0v_f32")}
        blobs["w0_u"] = np.ascontiguousarray(u_q).tobytes()
        blobs["w0_v"] = np.ascontiguousarray(v_q).tobytes()
        return shape, blobs
    if data[:8] == QB_MAGIC_V1:
        w0_bits = 16
    elif data[:8] in (QB_MAGIC_V2, QB_MAGIC_V3, QB_MAGIC_V5, QB_MAGIC_V6):
        w0_bits = 8
    else:
        raise ValueError("quantised.bin lacks NSCEQB01/02/03/04/05/06 header: not from bullet_nsce_kb_binpack.rs")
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
    if shape.arch == 3:
        return {
            "w0_base": np.clip(rng.normal(0, 10, FEATURES * ft), -80, 80).astype("i1").tobytes(),
            "w0_u": np.clip(rng.normal(0, 30, shape.in_buckets * FEATURES * shape.rank), -127, 127).astype("i1").tobytes(),
            "w0_v": np.clip(rng.normal(0, 30, ft * shape.rank), -127, 127).astype("i1").tobytes(),
            "b0": np.clip(rng.normal(b0_mean * 0.5, 30, ft), -252, 252).astype("<i2").tobytes(),
            "psqt_base": np.clip(rng.normal(0, 40, FEATURES * ob), -512, 512).astype("<i2").tobytes(),
            "psqt_delta": np.clip(rng.normal(0, 10, shape.in_buckets * FEATURES * ob), -256, 256).astype("<i2").tobytes(),
            "l1w": np.clip(rng.normal(0, 12, ob * L2 * ft), -127, 127).astype("i1").tobytes(),
            "l1b": rng.normal(0.2, 0.3, ob * L2).astype("<f4").tobytes(),
            "l2w": rng.normal(0, 0.3, ob * L3 * L2_V3_IN).astype("<f4").tobytes(),
            "l2b": rng.normal(0.1, 0.2, ob * L3).astype("<f4").tobytes(),
            "l3w": rng.normal(0, 0.5, ob * L3).astype("<f4").tobytes(),
            "l3b": rng.normal(0, 0.1, ob).astype("<f4").tobytes(),
        }
    if shape.arch in (2, 4, 5):
        blobs: dict[str, bytes] = {}
        if shape.in_buckets > 1:
            blobs["w0_base"] = np.clip(rng.normal(0, 10, FEATURES * ft), -80, 80).astype("i1").tobytes()
            blobs["w0_delta"] = np.clip(rng.normal(0, 4, shape.in_buckets * FEATURES * ft), -40, 40).astype("i1").tobytes()
            blobs["psqt_base"] = np.clip(rng.normal(0, 40, FEATURES * ob), -512, 512).astype("<i2").tobytes()
            blobs["psqt_delta"] = np.clip(rng.normal(0, 10, shape.in_buckets * FEATURES * ob), -256, 256).astype("<i2").tobytes()
        else:
            blobs["w0"] = np.clip(rng.normal(0, 12, FEATURES * ft), -126, 126).astype("i1").tobytes()
            blobs["psqt"] = np.clip(rng.normal(0, 40, FEATURES * ob), -512, 512).astype("<i2").tobytes()
        if shape.extra_features:
            blobs["w0_pp3"] = np.clip(rng.normal(0, 8, shape.extra_features * ft), -80, 80).astype("i1").tobytes()
            blobs["psqt_pp3"] = np.clip(rng.normal(0, 20, shape.extra_features * ob), -256, 256).astype("<i2").tobytes()
        blobs["b0"] = np.clip(rng.normal(b0_mean * 0.5, 30, ft), -252, 252).astype("<i2").tobytes()
        blobs["l1w"] = np.clip(rng.normal(0, 12, ob * L2 * ft), -127, 127).astype("i1").tobytes()
        blobs["l1b"] = rng.normal(0.2, 0.3, ob * L2).astype("<f4").tobytes()
        blobs["l2w"] = rng.normal(0, 0.3, ob * L3 * L2_V3_IN).astype("<f4").tobytes()
        blobs["l2b"] = rng.normal(0.1, 0.2, ob * L3).astype("<f4").tobytes()
        blobs["l3w"] = rng.normal(0, 0.5, ob * L3).astype("<f4").tobytes()
        blobs["l3b"] = rng.normal(0, 0.1, ob).astype("<f4").tobytes()
        return blobs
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


def permute_layered_blobs(
    shape: Shape, blobs: dict[str, bytes], fens_path: Path, max_fens: int = 4000
) -> dict[str, bytes]:
    """Reorder pairwise FT pairs (p, p + ft/2) so frequently active neurons
    cluster into the same 4-input chunks for the sparse L1 kernel. Exact
    identity: integer L1 dot-product summation is commutative."""
    if shape.arch not in (1, 2, 3, 4):
        return blobs
    import numpy as np
    import per2_ref

    ft, half, ob = shape.ft, shape.ft // 2, shape.out_buckets
    w0_dtype = "i1" if shape.w0_bits == 8 else "<i2"
    if shape.arch == 3:
        w0_base = np.frombuffer(blobs["w0_base"], "i1").reshape(FEATURES, ft)
        w0_v = np.frombuffer(blobs["w0_v"], "i1").reshape(ft, shape.rank)
        w0 = reconstruct_v4_w0(blobs["w0_base"], blobs["w0_u"], blobs["w0_v"], shape.in_buckets, ft, shape.rank, shape.uv_mul)
    elif shape.arch in (2, 4, 5) and shape.in_buckets > 1:
        w0_base = np.frombuffer(blobs["w0_base"], "i1").reshape(FEATURES, ft)
        w0_delta = np.frombuffer(blobs["w0_delta"], "i1").reshape(shape.in_buckets, FEATURES, ft)
        w0 = np.clip(w0_base.astype(np.int32)[None, :, :] + w0_delta.astype(np.int32), -127, 127).reshape(
            shape.in_buckets * FEATURES, ft
        )
    else:
        w0 = np.frombuffer(blobs["w0"], w0_dtype).reshape(shape.in_buckets * FEATURES, ft)
    b0 = np.frombuffer(blobs["b0"], "<i2")
    l1w = np.frombuffer(blobs["l1w"], "i1").reshape(ob, L2, ft)
    qa, shift = shape.qa, shape.pair_shift
    rnd = 1 << (shift - 1)

    fens = per2_ref.load_fens(fens_path, max_fens)
    # Track activation matrix (samples x half) for greedy 4-chunk clustering.
    active = np.zeros((2 * len(fens), half), dtype=np.bool_)
    w0_i32 = w0.astype(np.int32)
    b0_i32 = b0.astype(np.int32)
    row = 0
    for fen in fens:
        s_f, n_f, _ = per2_ref.bullet_features(fen, shape.layout)
        for feats in (s_f, n_f):
            acc = ((b0_i32 + w0_i32[feats].sum(0) + 32768) % 65536) - 32768
            a = np.clip(acc[:half], 0, qa)
            b = np.clip(acc[half:], 0, qa)
            active[row] = ((a * b + rnd) >> shift) != 0
            row += 1

    # Measure before-permutation 4-chunk density.
    before_chunks = active.reshape(row, half // 4, 4).any(axis=2).mean() * 100.0

    # Greedy 4-chunk packing: seed each chunk with the most active remaining
    # pair, then add the 3 remaining pairs that maximize overlap (minimize new
    # nonzero chunks) with the chunk's current union mask.
    freq = active.sum(axis=0)
    order_desc = list(np.argsort(-freq, kind="stable"))
    used = np.zeros(half, dtype=np.bool_)
    perm: list[int] = []
    # Pack as uint64 bitsets for fast popcount/overlap.
    pad_rows = ((row + 63) // 64) * 64
    padded = np.zeros((pad_rows, half), dtype=np.bool_)
    padded[:row] = active
    # bits: [half, pad_rows // 64] uint64
    bits = np.ascontiguousarray(np.packbits(padded.T, axis=1, bitorder="little")).view(np.uint64)
    pop = np.array([int(x).bit_count() for x in range(256)], dtype=np.uint8)

    def bitcount_rows(arr_u64: np.ndarray) -> np.ndarray:
        return pop[arr_u64.view(np.uint8)].reshape(arr_u64.shape[0], -1).sum(axis=1)

    remaining = [int(i) for i in order_desc]
    while remaining:
        seed = remaining.pop(0)
        chunk = [seed]
        union = bits[seed].copy()
        for _ in range(3):
            if not remaining:
                break
            rem_arr = np.array(remaining, dtype=np.int32)
            # Maximize Jaccard overlap (inter / union) so co-active neurons
            # share the same 4-input chunk and rare neurons stay grouped too.
            inter = bitcount_rows(bits[rem_arr] & union).astype(np.float64)
            uni = bitcount_rows(bits[rem_arr] | union).astype(np.float64) + 1e-9
            best_idx = int(np.argmax(inter / uni))
            pick = remaining.pop(best_idx)
            chunk.append(pick)
            union |= bits[pick]
        perm.extend(chunk)

    perm_arr = np.array(perm, dtype=np.int32)
    after_chunks = active[:, perm_arr].reshape(row, half // 4, 4).any(axis=2).mean() * 100.0
    print(f"permuted FT pairs ({len(fens)} FENs): 4-chunk nonzero {before_chunks:.1f}% -> {after_chunks:.1f}%")

    full_perm = np.concatenate([perm_arr, perm_arr + half])
    out = dict(blobs)
    if shape.arch == 3:
        out["w0_base"] = np.ascontiguousarray(w0_base[:, full_perm]).tobytes()
        out["w0_v"] = np.ascontiguousarray(w0_v[full_perm, :]).tobytes()
    elif shape.arch in (2, 4, 5) and shape.in_buckets > 1:
        out["w0_base"] = np.ascontiguousarray(w0_base[:, full_perm]).tobytes()
        out["w0_delta"] = np.ascontiguousarray(w0_delta[:, :, full_perm]).tobytes()
    else:
        out["w0"] = np.ascontiguousarray(w0[:, full_perm]).tobytes()
    if shape.extra_features:
        w0_pp3 = np.frombuffer(blobs["w0_pp3"], "i1").reshape(shape.extra_features, ft)
        out["w0_pp3"] = np.ascontiguousarray(w0_pp3[:, full_perm]).tobytes()
    out["b0"] = np.ascontiguousarray(b0[full_perm]).tobytes()
    out["l1w"] = np.ascontiguousarray(l1w[:, :, full_perm]).tobytes()
    return out


# Unreachable feature indices within each 768-feature input bucket:
# - own pawns (plane 0) and enemy pawns (plane 6) on rank 1 (0..7) and rank 8 (56..63)
# - own king (plane 5) on files e-h (horizontally mirrored onto files a-d by per2_mirror)
DEAD_W0_FEATURES: tuple[int, ...] = tuple(
    sorted(
        [p * 64 + sq for p in (0, 6) for sq in (*range(0, 8), *range(56, 64))]
        + [5 * 64 + r * 8 + f for r in range(8) for f in range(4, 8)]
    )
)


def compress_v3_w0(
    shape: Shape, blobs: dict[str, bytes], delta_thr: int = 0, delta_step: int = 1, w0_step: int = 1
) -> dict[str, bytes]:
    """Re-center v3 factorised w0 and optionally threshold/step-quantise w0_delta (and w0_base)."""
    if shape.arch != 2 or (delta_thr <= 0 and delta_step <= 1 and w0_step <= 1):
        return blobs
    import numpy as np

    out = dict(blobs)
    ft = shape.ft
    if shape.in_buckets > 1:
        base = np.frombuffer(blobs["w0_base"], "i1").reshape(FEATURES, ft).astype(np.int16)
        delta = np.frombuffer(blobs["w0_delta"], "i1").reshape(shape.in_buckets, FEATURES, ft).astype(np.int16)
        merged = np.clip(base[None, :, :] + delta, -127, 127)
        mean_w = np.round(merged.mean(axis=0)).astype(np.int16)
        if w0_step > 1:
            mean_w = np.clip(np.round(mean_w / w0_step) * w0_step, -127, 127).astype(np.int16)
        d = merged - mean_w[None, :, :]
        if delta_thr > 0:
            d[np.abs(d) < delta_thr] = 0
        if delta_step > 1:
            d = np.round(d / delta_step) * delta_step
        d = np.clip(d, -127, 127).astype(np.int8)
        nz = float((d != 0).mean()) * 100.0
        print(f"compressed v3 w0_delta: thr={delta_thr} step={delta_step} w0_step={w0_step} -> delta nonzero {nz:.1f}%")
        out["w0_base"] = np.clip(mean_w, -127, 127).astype(np.int8).tobytes()
        out["w0_delta"] = np.ascontiguousarray(d).tobytes()
    elif w0_step > 1:
        w = np.frombuffer(blobs["w0"], "i1").astype(np.int16)
        w = np.clip(np.round(w / w0_step) * w0_step, -127, 127).astype(np.int8)
        out["w0"] = w.tobytes()
    return out


def zero_dead_w0_rows(shape: Shape, blobs: dict[str, bytes]) -> dict[str, bytes]:
    """Zero the 64 mathematically unreachable feature rows per input bucket in w0 (and psqt).

    These rows retain random initialization weights after training and are never
    indexed at inference time; zeroing them is a bit-exact identity that saves
    ~65 KB gzip on a 1536-wide int8 net.
    """
    out = dict(blobs)
    row_bytes = shape.ft * (1 if shape.w0_bits == 8 else 2)
    zeros = bytes(row_bytes)

    def zero_blocks(key: str, buckets: int, rbytes: int, zero_wrong_king: bool = False) -> None:
        if key not in out:
            return
        z = bytes(rbytes)
        buf = bytearray(out[key])
        exp_layout = expand_layout(shape.layout) if zero_wrong_king else ()
        for b in range(buckets):
            base = b * FEATURES
            for feat in DEAD_W0_FEATURES:
                off = (base + feat) * rbytes
                buf[off : off + rbytes] = z
            if zero_wrong_king:
                for sq in range(64):
                    if exp_layout[sq] != b:
                        off = (base + 5 * 64 + sq) * rbytes
                        buf[off : off + rbytes] = z
        out[key] = bytes(buf)

    if shape.arch == 3:
        zero_blocks("w0_base", 1, row_bytes)
        zero_blocks("w0_u", shape.in_buckets, shape.rank, zero_wrong_king=True)
        zero_blocks("psqt_base", 1, shape.out_buckets * 2)
        zero_blocks("psqt_delta", shape.in_buckets, shape.out_buckets * 2, zero_wrong_king=True)
    elif shape.arch == 2 and shape.in_buckets > 1:
        zero_blocks("w0_base", 1, row_bytes)
        zero_blocks("w0_delta", shape.in_buckets, row_bytes, zero_wrong_king=True)
        zero_blocks("psqt_base", 1, shape.out_buckets * 2)
        zero_blocks("psqt_delta", shape.in_buckets, shape.out_buckets * 2, zero_wrong_king=True)
    else:
        zero_blocks("w0", shape.in_buckets, row_bytes)
        if shape.arch == 2:
            zero_blocks("psqt", 1, shape.out_buckets * 2)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-quantised", type=Path, help="bullet quantised.bin")
    src.add_argument("--from-net", type=Path, help="existing NSCEPER2 .bin (for repacking / FT permutation)")
    src.add_argument("--random", action="store_true", help="random weights of the given shape")
    parser.add_argument("--arch", choices=sorted(ARCHS), default="layered")
    parser.add_argument("--ft", type=int, default=1536)
    parser.add_argument("--layout", choices=sorted(LAYOUTS), default="kb4")
    parser.add_argument("--out-buckets", type=int, default=8)
    parser.add_argument("--w0-bits", type=int, choices=(8, 16), default=8)
    parser.add_argument("--rank", type=int, default=32, help="layered_v4 low-rank factor dimension")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--b0-mean", type=float, default=40.0, help="random: mean FT bias (lower = sparser)")
    parser.add_argument("--permute-fens", type=Path, help="cluster layered FT pairs using activations on these FENs")
    parser.add_argument("--permute-n", type=int, default=4000, help="number of FENs for --permute-fens")
    parser.add_argument("--delta-thr", type=int, default=0, help="v3: zero w0_delta entries with |d| < thr")
    parser.add_argument("--delta-step", type=int, default=1, help="v3: quantise w0_delta to multiples of step")
    parser.add_argument("--w0-step", type=int, default=1, help="v3: quantise w0_base (or w0) to multiples of step")
    parser.add_argument("--keep-dead-rows", action="store_true", help="do not zero unreachable w0 feature rows")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.from_quantised:
        shape, blobs = pack_from_quantised(args.from_quantised.read_bytes())
    elif args.from_net:
        raw = args.from_net.read_bytes()
        shape = read_shape(raw)
        blobs = split_blocks(shape, raw, shape.header_size)
    else:
        rank = args.rank if args.arch == "layered_v4" else 0
        uv_mul = 1024 if args.arch == "layered_v4" else 0
        shape = Shape(ARCHS[args.arch], args.ft, LAYOUTS[args.layout], args.out_buckets, w0_bits=args.w0_bits, rank=rank, uv_mul=uv_mul)
        shape.check()
        blobs = random_blobs(shape, args.seed, args.b0_mean)
    blobs = compress_v3_w0(shape, blobs, args.delta_thr, args.delta_step, args.w0_step)
    if args.permute_fens:
        blobs = permute_layered_blobs(shape, blobs, args.permute_fens, max_fens=args.permute_n)
    if not args.keep_dead_rows:
        blobs = zero_dead_w0_rows(shape, blobs)
    write_per2(args.output, shape, blobs)
    arch = {0: "simple", 1: "layered", 2: "layered_v3", 3: "layered_v4", 4: "layered_v5", 5: "layered_v6"}[shape.arch]
    print(
        f"wrote {args.output} arch={arch} ft={shape.ft} in_buckets={shape.in_buckets} "
        f"out_buckets={shape.out_buckets} w0_bits={shape.w0_bits} bytes={shape.file_size()}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
