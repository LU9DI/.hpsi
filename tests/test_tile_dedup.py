import random
import unittest

from hpsi.tile_dedup import (
    TileDedupError,
    decode_container,
    encode_tiles,
)


def planted(seed=7, n_bases=16, repeats=8, tile_len=128, max_mut=3):
    rng = random.Random(seed)
    bases = [bytes(rng.randrange(256) for _ in range(tile_len))
             for _ in range(n_bases)]
    tiles = []
    for base in bases:
        for _ in range(repeats):
            tile = bytearray(base)
            for _ in range(rng.randrange(max_mut + 1)):
                tile[rng.randrange(tile_len)] = rng.randrange(256)
            tiles.append(bytes(tile))
    rng.shuffle(tiles)
    return tiles


class TileDedupTests(unittest.TestCase):
    def test_opt_in_strict(self):
        tiles = [b"abcd" * 16, b"abcd" * 16]
        for bad in (False, None, 1, "yes"):
            with self.assertRaises(TileDedupError):
                encode_tiles(tiles, enabled=bad)
        container = encode_tiles(tiles, enabled=True)
        with self.assertRaises(TileDedupError):
            decode_container(container.serialize())
        with self.assertRaises(TileDedupError):
            decode_container(container.serialize(), enabled=1)

    def test_exact_duplicates_roundtrip_and_saving(self):
        tiles = [bytes([i]) * 64 for i in range(8)] * 16
        container = encode_tiles(tiles, enabled=True)
        self.assertEqual(container.decode_all(), tuple(tiles))
        stats = container.stats()
        self.assertEqual(stats.n_unique, 8)
        self.assertEqual(stats.residual_entries, 0)
        self.assertLess(stats.ratio, 0.15)

    def test_near_duplicates_use_residual_exactly(self):
        tiles = planted()
        container = encode_tiles(tiles, enabled=True)
        self.assertEqual(container.decode_all(), tuple(tiles))
        stats = container.stats()
        self.assertGreater(stats.residual_refs, 0)
        self.assertLess(stats.encoded_bytes, stats.original_bytes // 2)
        for i in (0, 1, len(tiles) - 1):
            self.assertEqual(container.decode_tile(i), tiles[i])

    def test_serialize_roundtrip_deterministic(self):
        tiles = planted(seed=11)
        first = encode_tiles(tiles, enabled=True).serialize()
        second = encode_tiles(tiles, enabled=True).serialize()
        self.assertEqual(first, second)
        parsed = decode_container(first, enabled=True)
        self.assertEqual(parsed.decode_all(), tuple(tiles))
        self.assertEqual(parsed.serialize(), first)

    def test_random_tiles_refused_by_default(self):
        rng = random.Random(3)
        tiles = [bytes(rng.randrange(256) for _ in range(256))
                 for _ in range(64)]
        with self.assertRaises(TileDedupError):
            encode_tiles(tiles, enabled=True)
        forced = encode_tiles(tiles, enabled=True, only_if_saves=False)
        self.assertEqual(forced.decode_all(), tuple(tiles))
        self.assertEqual(forced.stats().n_unique, 64)
        self.assertGreater(forced.stats().encoded_bytes,
                           forced.stats().original_bytes)

    def test_unrelated_tile_not_forced_into_residual(self):
        base = bytes(256)
        near = bytearray(base); near[10] = 9
        far = bytes([255]) * 256
        tiles = [base, bytes(near), far, base, far]
        container = encode_tiles(tiles, enabled=True, only_if_saves=False)
        self.assertEqual(container.decode_all(), tuple(tiles))
        self.assertEqual(container.stats().n_unique, 2)
        self.assertEqual(container.refs[1].residual, ((10, 9),))

    def test_zero_and_padding_tiles(self):
        rng = random.Random(5)
        tiles = [bytes(128)] * 100 + [
            bytes(rng.randrange(256) for _ in range(128)) for _ in range(20)]
        container = encode_tiles(tiles, enabled=True)
        self.assertEqual(container.decode_all(), tuple(tiles))
        self.assertLess(container.stats().ratio, 0.35)

    def test_small_tiles_overhead_honest(self):
        # 4-byte tiles: a residual entry costs 2 bytes, refs add overhead;
        # only exact duplicates can win, and only_if_saves must say so.
        tiles = [b"aaaa", b"aaab", b"cccc", b"dddd"]
        with self.assertRaises(TileDedupError):
            encode_tiles(tiles, enabled=True)

    def test_invalid_inputs_fail_closed(self):
        bad_inputs = [
            [], b"abcd", "abcd", [b"ab", b"abc"], [b""], [123],
            [b"ab", None],
        ]
        for bad in bad_inputs:
            with self.assertRaises(TileDedupError, msg=repr(bad)):
                encode_tiles(bad, enabled=True, only_if_saves=False)
        with self.assertRaises(TileDedupError):
            encode_tiles([b"ab", b"ab"], enabled=True, only_if_saves=1)

    def test_decode_tile_index_validation(self):
        container = encode_tiles([b"abcd" * 16] * 4, enabled=True)
        for bad in (-1, 4, True, 1.5, "0"):
            with self.assertRaises(TileDedupError):
                container.decode_tile(bad)

    def test_parser_rejects_corruption(self):
        tiles = planted(seed=13, n_bases=4, repeats=4)
        raw = encode_tiles(tiles, enabled=True).serialize()
        variants = [
            raw[:-1],                # truncated
            raw + b"\x00",           # trailing
            b"XXXX" + raw[4:],       # bad magic
            raw[:4] + bytes([99]) + raw[5:],  # bad version
            b"",                     # empty
        ]
        for variant in variants:
            with self.assertRaises(TileDedupError):
                decode_container(variant, enabled=True)
        with self.assertRaises(TileDedupError):
            decode_container("not bytes", enabled=True)

    def test_parser_rejects_noncanonical_residual(self):
        # Hand-build: one 4-byte base, one ref whose residual rewrites a
        # byte with the same value as the base.
        import struct
        header = struct.pack(">4sBBIII", b"HTDD", 1, 1, 4, 1, 1)
        raw = header + b"abcd" + bytes([0, 1, 1, ord("b")])
        with self.assertRaises(TileDedupError):
            decode_container(raw, enabled=True)

    def test_wide_tiles_offset_width(self):
        rng = random.Random(17)
        base = bytes(rng.randrange(256) for _ in range(5000))
        near = bytearray(base); near[4999] ^= 0xFF
        tiles = [base, bytes(near), base]
        container = encode_tiles(tiles, enabled=True)
        self.assertEqual(container.decode_all(), tuple(tiles))
        parsed = decode_container(container.serialize(), enabled=True)
        self.assertEqual(parsed.decode_all(), tuple(tiles))

    def test_bytearray_and_memoryview_inputs(self):
        tiles = [bytearray(b"abcd" * 16), memoryview(b"abcd" * 16)]
        container = encode_tiles(tiles, enabled=True)
        self.assertEqual(container.decode_all(),
                         (b"abcd" * 16, b"abcd" * 16))

    def test_order_dependence_documented_behaviour(self):
        # Greedy: whichever variant comes first becomes the base.
        a = bytes(128)
        b = bytearray(a); b[0] = 1; b = bytes(b)
        first = encode_tiles([a, b, a, b], enabled=True)
        second = encode_tiles([b, a, b, a], enabled=True)
        self.assertEqual(first.unique_tiles, (a,))
        self.assertEqual(second.unique_tiles, (b,))
        self.assertEqual(first.decode_all(), (a, b, a, b))
        self.assertEqual(second.decode_all(), (b, a, b, a))


if __name__ == "__main__":
    unittest.main()
