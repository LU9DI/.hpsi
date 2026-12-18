import hashlib
import random
import struct
import unittest

from hpsi.checkpoint_delta_patch import (
    CheckpointDeltaError, apply_delta, encode_delta, plan_delta)

ON = {"enabled": True}


def codes(n, seed=7):
    rng = random.Random(seed)
    return bytes(rng.randrange(16) for _ in range(n))  # synthetic 4-bit-ish codes


def perturb(base, fraction, seed=11):
    rng = random.Random(seed)
    out = bytearray(base)
    for i in range(len(out)):
        if rng.random() < fraction:
            out[i] = (out[i] + rng.choice((1, 15))) % 16
    return bytes(out)


class TestDeltaPatch(unittest.TestCase):
    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(CheckpointDeltaError):
                encode_delta(b"a" * 300, b"a" * 300, enabled=bad)
            with self.assertRaises(CheckpointDeltaError):
                plan_delta(target_bytes=1000, estimated_changed_fraction=0.01, enabled=bad)

    def test_identical_is_tiny_and_exact(self):
        base = codes(100_000)
        patch = encode_delta(base, base, **ON)
        self.assertEqual(patch.stats.identical_tiles, patch.stats.tiles)
        self.assertLess(patch.stats.ratio_vs_target, 0.01)
        out, _ = apply_delta(base, patch.data, **ON)
        self.assertEqual(out, base)

    def test_sparse_fine_tune_like_exact_and_small(self):
        base = codes(262_144)
        for frac, bound in ((0.01, 0.10), (0.05, 0.35)):
            target = perturb(base, frac)
            patch = encode_delta(base, target, **ON)
            self.assertLess(patch.stats.ratio_vs_target, bound, frac)
            out, stats = apply_delta(base, patch.data, **ON)
            self.assertEqual(out, target)
            self.assertEqual(stats.changed_bytes, patch.stats.changed_bytes)
            self.assertEqual(stats.dense_materialized, 0)
            self.assertEqual(stats.downloaded_bytes, 0)

    def test_uncorrelated_negative_no_gain(self):
        base, target = codes(262_144, 1), codes(262_144, 2)
        patch = encode_delta(base, target, **ON)
        self.assertGreaterEqual(patch.stats.ratio_vs_target, 0.95)
        out, _ = apply_delta(base, patch.data, **ON)
        self.assertEqual(out, target)  # exact, just not smaller

    def test_length_growth_and_shrink(self):
        base = codes(10_000)
        for target in (base + codes(5_000, 3), base[:6_000], b"", codes(300, 4)):
            patch = encode_delta(base, target, tile_size=1024, **ON)
            out, _ = apply_delta(base, patch.data, **ON)
            self.assertEqual(out, target)

    def test_streaming_emit(self):
        base = codes(50_000)
        target = perturb(base, 0.03)
        patch = encode_delta(base, target, tile_size=4096, **ON)
        chunks = []
        out, stats = apply_delta(base, patch.data, emit=chunks.append, **ON)
        self.assertIsNone(out)
        self.assertEqual(b"".join(chunks), target)
        self.assertLessEqual(max(len(c) for c in chunks), 4096)
        self.assertEqual(stats.max_tile_buffer, 4096)

    def test_wrong_base_rejected_before_emit(self):
        base = codes(20_000)
        patch = encode_delta(base, perturb(base, 0.02), **ON)
        emitted = []
        with self.assertRaises(CheckpointDeltaError):
            apply_delta(codes(20_000, 99), patch.data, emit=emitted.append, **ON)
        self.assertEqual(emitted, [])

    def test_corrupt_patch_rejected(self):
        base = codes(20_000)
        target = perturb(base, 0.02)
        good = encode_delta(base, target, **ON).data
        for bad in (good[:-1], good + b"x", b"X" + good[1:],
                    good[:120] + bytes([good[120] ^ 0xFF]) + good[121:]):
            with self.assertRaises(CheckpointDeltaError):
                apply_delta(base, bad, **ON)

    def test_forged_target_hash_rejected(self):
        base = codes(5_000)
        patch = bytearray(encode_delta(base, base, **ON).data)
        patch[29:61] = hashlib.sha256(b"other").digest()  # target_sha field
        with self.assertRaises(CheckpointDeltaError):
            apply_delta(base, bytes(patch), **ON)

    def test_bad_inputs_fail_closed(self):
        with self.assertRaises(CheckpointDeltaError):
            encode_delta("nope", b"x", **ON)
        with self.assertRaises(CheckpointDeltaError):
            encode_delta(b"x" * 300, b"x" * 300, tile_size=10, **ON)
        with self.assertRaises(CheckpointDeltaError):
            encode_delta(b"x" * 300, b"x" * 300, tile_size=True, **ON)
        with self.assertRaises(CheckpointDeltaError):
            apply_delta(b"x" * 300, b"short", **ON)

    def test_plan_recommends_only_when_small(self):
        small = plan_delta(target_bytes=10_000_000, estimated_changed_fraction=0.01, **ON)
        big = plan_delta(target_bytes=10_000_000, estimated_changed_fraction=0.9, **ON)
        self.assertTrue(small["recommended"])
        self.assertFalse(big["recommended"])
        with self.assertRaises(CheckpointDeltaError):
            plan_delta(target_bytes=0, estimated_changed_fraction=0.1, **ON)
        with self.assertRaises(CheckpointDeltaError):
            plan_delta(target_bytes=100, estimated_changed_fraction=1.5, **ON)


if __name__ == "__main__":
    unittest.main()
