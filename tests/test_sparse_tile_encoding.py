import random
import unittest

from hpsi.sparse_tile_encoding import (
    FORMAT_BITMAP,
    FORMAT_DELTA,
    FORMAT_DENSE,
    FORMAT_RLE,
    SparseTileEncodingError,
    bits_per_weight,
    candidate_sizes,
    decode_tile,
    encode_tile,
    encode_tile_as,
    iter_nonzeros,
    sparse_dot,
)

E = {"enabled": True}


def random_tile(rng, n, density, clustered_block=0):
    codes = [0] * n
    if clustered_block:
        starts = list(range(0, n, clustered_block))
        rng.shuffle(starts)
        target = int(round(n * density))
        placed = 0
        for s in starts:
            for i in range(s, min(s + clustered_block, n)):
                if placed >= target:
                    break
                codes[i] = rng.choice([c for c in range(-128, 128) if c])
                placed += 1
            if placed >= target:
                break
    else:
        for i in range(n):
            if rng.random() < density:
                codes[i] = rng.choice([c for c in range(-128, 128) if c])
    return codes


class TestSparseTileEncoding(unittest.TestCase):
    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(SparseTileEncodingError):
                encode_tile([1, 0, 2], enabled=bad)
            with self.assertRaises(SparseTileEncodingError):
                decode_tile(b"\x00\x01\x01\x05", enabled=bad)
        with self.assertRaises(SparseTileEncodingError):
            encode_tile([1, 0, 2])  # default off

    def test_roundtrip_all_formats_and_patterns(self):
        rng = random.Random(55)
        tiles = [
            [0] * 64,
            [7] * 64,
            [0, 0, -128, 0, 127],
            [5],
            [0],
            random_tile(rng, 4096, 0.5),
            random_tile(rng, 4096, 0.1),
            random_tile(rng, 4096, 0.01),
            random_tile(rng, 4096, 0.1, clustered_block=32),
            random_tile(rng, 1000, 0.3),  # n not multiple of 8
        ]
        for codes in tiles:
            for fmt in (FORMAT_DENSE, FORMAT_BITMAP, FORMAT_DELTA, FORMAT_RLE):
                blob = encode_tile_as(codes, fmt, **E)
                self.assertEqual(decode_tile(blob, **E), codes)
            blob = encode_tile(codes, **E)
            self.assertEqual(decode_tile(blob, **E), codes)
            self.assertEqual(
                list(iter_nonzeros(blob, **E)),
                [(i, c) for i, c in enumerate(codes) if c],
            )

    def test_chooser_picks_minimum_and_never_worse_than_dense_header(self):
        rng = random.Random(7)
        for density in (1.0, 0.9, 0.5, 0.25, 0.1, 0.05, 0.01, 0.0):
            codes = random_tile(rng, 4096, density)
            blob = encode_tile(codes, **E)
            sizes = candidate_sizes(codes, **E)
            self.assertEqual(len(blob), min(sizes.values()))
            # header for n=4096 is 1 + 2 + <=2 varint bytes
            self.assertLessEqual(len(blob), 4096 + 5)
        dense = encode_tile(random_tile(rng, 4096, 1.0), **E)
        self.assertEqual(dense[0], FORMAT_DENSE)

    def test_format_winners_by_regime(self):
        rng = random.Random(11)
        scattered = random_tile(rng, 4096, 0.01)
        self.assertIn(encode_tile(scattered, **E)[0], (FORMAT_DELTA, FORMAT_RLE))
        clustered = random_tile(rng, 4096, 0.1, clustered_block=32)
        self.assertEqual(encode_tile(clustered, **E)[0], FORMAT_RLE)
        sizes = candidate_sizes(clustered, **E)
        self.assertLess(sizes["rle"], sizes["bitmap"])
        self.assertLess(sizes["rle"], sizes["delta"])

    def test_sparse_dot_matches_dense(self):
        rng = random.Random(3)
        codes = random_tile(rng, 512, 0.1, clustered_block=16)
        x = [rng.uniform(-2, 2) for _ in range(512)]
        expected = sum(c * v for c, v in zip(codes, x))
        for fmt in (FORMAT_DENSE, FORMAT_BITMAP, FORMAT_DELTA, FORMAT_RLE):
            blob = encode_tile_as(codes, fmt, **E)
            self.assertAlmostEqual(sparse_dot(blob, x, **E), expected, places=9)

    def test_input_validation(self):
        bad_tiles = [[], [128], [-129], [True], [1.5], ["a"], "abc", b"\x01\x02", None]
        for bad in bad_tiles:
            with self.assertRaises(SparseTileEncodingError):
                encode_tile(bad, **E)
        with self.assertRaises(SparseTileEncodingError):
            encode_tile_as([1, 2], 99, **E)
        blob = encode_tile([1, 0, 2], **E)
        for bad_x in ([1.0, 2.0], [1.0, float("nan"), 2.0],
                      [1.0, float("inf"), 2.0], [1.0, True, 2.0], "abc"):
            with self.assertRaises(SparseTileEncodingError):
                sparse_dot(blob, bad_x, **E)

    def test_corruption_fail_closed(self):
        rng = random.Random(5)
        codes = random_tile(rng, 256, 0.1)
        for fmt in (FORMAT_DENSE, FORMAT_BITMAP, FORMAT_DELTA, FORMAT_RLE):
            blob = encode_tile_as(codes, fmt, **E)
            with self.assertRaises(SparseTileEncodingError):
                decode_tile(blob[:-1], **E)  # truncated
            with self.assertRaises(SparseTileEncodingError):
                decode_tile(blob + b"\x00", **E)  # trailing
            with self.assertRaises(SparseTileEncodingError):
                decode_tile(bytes([99]) + blob[1:], **E)  # bad format
        # nnz header lying about payload
        blob = bytearray(encode_tile_as([0, 5, 0, 6], FORMAT_DELTA, **E))
        blob[2] = 3  # nnz 2 -> 3
        with self.assertRaises(SparseTileEncodingError):
            decode_tile(bytes(blob), **E)
        # zero value smuggled into delta payload
        blob = bytearray(encode_tile_as([0, 5, 0, 6], FORMAT_DELTA, **E))
        blob[-1] = 0
        with self.assertRaises(SparseTileEncodingError):
            decode_tile(bytes(blob), **E)
        # non-canonical varint in header (n=4 as 0x84 0x00)
        with self.assertRaises(SparseTileEncodingError):
            decode_tile(b"\x00\x84\x00\x00\x01\x02\x03\x04", **E)
        # bitmap padding bit set (n=5, bit 7 set)
        blob = bytearray(encode_tile_as([1, 0, 0, 0, 2], FORMAT_BITMAP, **E))
        blob[3] |= 0x80
        with self.assertRaises(SparseTileEncodingError):
            decode_tile(bytes(blob), **E)
        # rle adjacent runs that should have merged: gap 0 on 2nd run
        crafted = bytes([FORMAT_RLE, 4, 2, 0, 1, 7, 0, 1, 8])
        with self.assertRaises(SparseTileEncodingError):
            decode_tile(crafted, **E)
        # delta index out of range
        crafted = bytes([FORMAT_DELTA, 4, 1, 9, 7])
        with self.assertRaises(SparseTileEncodingError):
            decode_tile(crafted, **E)

    def test_empty_and_singleton(self):
        for codes in ([0] * 100, [0], [-1], [127] + [0] * 999):
            blob = encode_tile(codes, **E)
            self.assertEqual(decode_tile(blob, **E), codes)
        blob = encode_tile([0] * 4096, **E)
        self.assertLess(len(blob), 16)  # all-zero tile is ~header only

    def test_bits_per_weight_and_determinism(self):
        rng = random.Random(9)
        codes = random_tile(rng, 4096, 0.1)
        a, b = encode_tile(codes, **E), encode_tile(list(codes), **E)
        self.assertEqual(a, b)
        self.assertAlmostEqual(
            bits_per_weight(a, **E), 8.0 * len(a) / 4096, places=12
        )
        self.assertLess(bits_per_weight(a, **E), 8.0)

    def test_iter_nonzeros_header_error_immediate(self):
        with self.assertRaises(SparseTileEncodingError):
            iter_nonzeros(b"\x63\x01\x01\x05", **E)
        with self.assertRaises(SparseTileEncodingError):
            iter_nonzeros("not bytes", **E)


if __name__ == "__main__":
    unittest.main()
