from __future__ import annotations

import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import pack_nsceper2 as pack  # noqa: E402

try:
    import numpy  # noqa: F401

    HAVE_NUMPY = True
except ImportError:  # the system python; .venv has numpy
    HAVE_NUMPY = False


def rust_layouts() -> dict[str, tuple[int, ...]]:
    """layout() arms of train/bullet_nsce_kb_binpack.rs."""
    src = (ROOT / "train/bullet_nsce_kb_binpack.rs").read_text()
    body = src[src.index("fn layout(") : src.index("fn env_usize(")]
    out: dict[str, tuple[int, ...]] = {}
    for name, value in re.findall(r'"(kb\d+)"\s*=>\s*(\[[^\]]*\])', body):
        fill = re.fullmatch(r"\[\s*(\d+)\s*;\s*32\s*\]", value)
        if fill:
            out[name] = (int(fill.group(1)),) * 32
        else:
            out[name] = tuple(int(x) for x in re.findall(r"\d+", value))
    return out


def fake_blobs(shape: pack.Shape) -> dict[str, bytes]:
    # Distinct bytes per block so a shifted split is caught.
    return {name: bytes([(i * 7 + k) % 251 for k in range(n)]) for i, (name, n) in enumerate(shape.blocks())}


def fake_quantised(shape: pack.Shape, blobs: dict[str, bytes]) -> bytes:
    magic = pack.QB_MAGIC_V2 if shape.w0_bits == 8 else pack.QB_MAGIC_V1
    head = magic + struct.pack("<4i", shape.arch, shape.ft, shape.in_buckets, shape.out_buckets)
    head += bytes(shape.layout)
    body = head + b"".join(blobs[name] for name, _ in shape.blocks())
    pad = (64 - len(body) % 64) % 64
    return body + (b"bullet" * 11)[:pad]


class LayoutTest(unittest.TestCase):
    def test_python_layouts_match_the_bullet_graph(self) -> None:
        self.assertEqual(rust_layouts(), pack.LAYOUTS)

    def test_bucket_counts(self) -> None:
        counts = {name: pack.Shape(1, 64, layout).in_buckets for name, layout in pack.LAYOUTS.items()}
        self.assertEqual(counts, {"kb1": 1, "kb4": 4, "kb8": 8, "kb10": 10, "kb16": 16})


class ShapeTest(unittest.TestCase):
    def test_layered_sizes(self) -> None:
        shape_i16 = pack.Shape(1, 1536, pack.LAYOUTS["kb10"], w0_bits=16)
        self.assertEqual(
            dict(shape_i16.blocks()),
            {
                "w0": 10 * 768 * 1536 * 2,
                "b0": 1536 * 2,
                "l1w": 8 * 16 * 1536,
                "l1b": 8 * 16 * 4,
                "l2w": 8 * 32 * 16 * 4,
                "l2b": 8 * 32 * 4,
                "l3w": 8 * 32 * 4,
                "l3b": 8 * 4,
            },
        )
        self.assertEqual(len(shape_i16.header()), 84)
        shape_i8 = pack.Shape(1, 1536, pack.LAYOUTS["kb10"], w0_bits=8)
        self.assertEqual(dict(shape_i8.blocks())["w0"], 10 * 768 * 1536)
        self.assertEqual(len(shape_i8.header()), 84)

    def test_rejects_bad_shapes(self) -> None:
        for bad in (
            pack.Shape(1, 96, pack.LAYOUTS["kb10"]),
            pack.Shape(1, 4096, pack.LAYOUTS["kb10"]),
            pack.Shape(3, 64, pack.LAYOUTS["kb10"]),
            pack.Shape(1, 64, (0, 2) + (0,) * 30),
            pack.Shape(1, 64, pack.LAYOUTS["kb10"], out_buckets=4),
        ):
            with self.assertRaises(ValueError):
                bad.check()


class PackTest(unittest.TestCase):
    def roundtrip(self, shape: pack.Shape) -> None:
        blobs = fake_blobs(shape)
        got_shape, got = pack.pack_from_quantised(fake_quantised(shape, blobs))
        self.assertEqual(got_shape, shape)
        self.assertEqual(got, blobs)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "net.bin"
            pack.write_per2(out, got_shape, got)
            data = out.read_bytes()
            self.assertEqual(pack.read_shape(data), shape)
            self.assertEqual(len(data), shape.file_size())
            fields = struct.unpack_from("<11i", data, 8)
            l2, l3, shift = (16, 32, shape.pair_shift) if shape.arch in (1, 2) else (0, 0, 0)
            self.assertEqual(
                fields,
                (shape.version, shape.arch, shape.ft, shape.in_buckets, shape.out_buckets, l2, l3, shape.qa, 64, 400, shift),
            )
            self.assertEqual(pack.split_blocks(shape, data, 84), blobs)

    def test_layered_roundtrip(self) -> None:
        self.roundtrip(pack.Shape(1, 128, pack.LAYOUTS["kb10"], w0_bits=16))
        self.roundtrip(pack.Shape(1, 128, pack.LAYOUTS["kb10"], w0_bits=8))

    def test_simple_roundtrip(self) -> None:
        self.roundtrip(pack.Shape(0, 64, pack.LAYOUTS["kb4"], w0_bits=16))
        self.roundtrip(pack.Shape(0, 64, pack.LAYOUTS["kb4"], w0_bits=8))

    def test_rejects_a_shape_mismatch(self) -> None:
        shape = pack.Shape(1, 128, pack.LAYOUTS["kb10"])
        data = bytearray(fake_quantised(shape, fake_blobs(shape)))
        struct.pack_into("<i", data, 12, 192)  # header claims a wider net than the blocks hold
        with self.assertRaises(ValueError):
            pack.pack_from_quantised(bytes(data))

    def test_rejects_trailing_bytes(self) -> None:
        shape = pack.Shape(0, 64, pack.LAYOUTS["kb1"])
        data = fake_quantised(shape, fake_blobs(shape)) + b"x" * 64
        with self.assertRaises(ValueError):
            pack.pack_from_quantised(data)

    def test_rejects_quantised_without_header(self) -> None:
        with self.assertRaises(ValueError):
            pack.pack_from_quantised(b"\0" * 4096)

    def test_zero_dead_w0_rows(self) -> None:
        self.assertEqual(len(pack.DEAD_W0_FEATURES), 64)
        for w0_bits in (8, 16):
            shape = pack.Shape(1, 64, pack.LAYOUTS["kb4"], w0_bits=w0_bits)
            blobs = fake_blobs(shape)
            cleaned = pack.zero_dead_w0_rows(shape, blobs)
            row_bytes = shape.ft * (1 if w0_bits == 8 else 2)
            zeros = bytes(row_bytes)
            dead_set = set(pack.DEAD_W0_FEATURES)
            for b in range(shape.in_buckets):
                for feat in range(pack.FEATURES):
                    off = (b * pack.FEATURES + feat) * row_bytes
                    got_row = cleaned["w0"][off : off + row_bytes]
                    orig_row = blobs["w0"][off : off + row_bytes]
                    if feat in dead_set:
                        self.assertEqual(got_row, zeros)
                    else:
                        self.assertEqual(got_row, orig_row)
            for name, _ in shape.blocks():
                if name != "w0":
                    self.assertEqual(cleaned[name], blobs[name])


@unittest.skipUnless(HAVE_NUMPY, "numpy (use .venv/bin/python)")
class ReferenceTest(unittest.TestCase):
    def test_bullet_features_startpos(self) -> None:
        import per2_ref

        layout = pack.LAYOUTS["kb10"]
        stm, ntm, n = per2_ref.bullet_features("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", layout)
        self.assertEqual(n, 32)
        # White king e1: mirrored (file e > d), e1 folds onto d1, bucket layout[3] = 3.
        # White pawn a2 (sq 8): own pawn = 0 * 64 + 8, mirrored to h2 = 15.
        self.assertIn(768 * 3 + 15, stm)
        # Black's view: its king e8 is e1 from its side, same bucket and mirror;
        # the white pawn a2 is an enemy pawn on a7 (384 + 48), mirrored to h7.
        self.assertIn(768 * 3 + 384 + 55, ntm)
        # Symmetric start: both perspectives see the same feature set.
        self.assertEqual(sorted(stm), sorted(ntm))

    def test_trunc_div(self) -> None:
        import per2_ref

        self.assertEqual(per2_ref.trunc_div(-7, 2), -3)
        self.assertEqual(per2_ref.trunc_div(7, 2), 3)
        self.assertEqual(per2_ref.trunc_div(-8, 2), -4)

    def test_random_net_loads_in_the_reference(self) -> None:
        import per2_ref

        for w0_bits in (16, 8):
            shape = pack.Shape(1, 64, pack.LAYOUTS["kb4"], w0_bits=w0_bits)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / f"r_{w0_bits}.bin"
                pack.write_per2(path, shape, pack.random_blobs(shape, 3))
                net = per2_ref.Per2Net(path)
                fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
                self.assertIsInstance(net.eval_int(fen), int)
                self.assertLess(abs(net.eval_float(fen) - net.eval_int(fen)), 400)


if __name__ == "__main__":
    unittest.main()
