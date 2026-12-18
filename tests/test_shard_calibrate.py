"""Shard-a-shard codebook calibration: synthetic only, no download.

Regression target: codec.train_codebook needs a whole dense tensor and
reshapes every subvector before sampling, so calibrating on a real
checkpoint (or a codebook shared across layers) breaks the bounded
residency of the sharded store (#168) / tiled encode (#170).
"""

import unittest

import numpy as np

from hpsi.codec import encode_codebook
from hpsi.shard_calibrate import (
    PrioritySampleCollector,
    calibrate_from_store,
    calibrate_from_tensors,
    collect_from_tensors,
    train_codebook_from_sample,
)


def tensors(count=6, rows=128, cols=64, seed=7):
    rng = np.random.default_rng(seed)
    return [(f"layer{i}.weight",
             rng.normal(0, 0.02, (rows, cols)).astype(np.float32))
            for i in range(count)]


class FakeStore:
    def __init__(self, items):
        self.items = dict(items)
        self.yielded = []

    def iter_tensors(self, names):
        for name in names:  # shard-grouped order is the store's job
            self.yielded.append(name)
            yield name, self.items[name]


class TestPrioritySample(unittest.TestCase):
    def test_bounded_regardless_of_stream_length(self):
        sample, stats = collect_from_tensors(
            tensors(count=40), dim=8, sample_size=512, seed=1)
        self.assertEqual(sample.shape, (512, 8))
        self.assertEqual(stats.subvectors_seen, 40 * 128 * 8)
        self.assertEqual(stats.sample_kept, 512)
        self.assertEqual(stats.sample_bytes, 512 * 8 * 4 + 512 * 8)

    def test_sample_invariant_to_tiling(self):
        items = tensors()
        whole, _ = collect_from_tensors(
            items, dim=8, sample_size=300, seed=3,
            max_tile_bytes=1 << 20)
        tiled, stats = collect_from_tensors(
            items, dim=8, sample_size=300, seed=3, max_tile_bytes=64 * 4)
        self.assertGreater(stats.tiles_seen, len(items))
        self.assertLessEqual(stats.peak_tile_bytes, 64 * 4)
        np.testing.assert_array_equal(
            np.sort(whole, axis=0), np.sort(tiled, axis=0))

    def test_full_coverage_retains_every_subvector(self):
        items = tensors(count=2, rows=16, cols=32)
        sample, stats = collect_from_tensors(
            items, dim=8, sample_size=10_000, seed=5)
        expected = np.concatenate(
            [a.reshape(-1, 8) for _, a in items])
        self.assertEqual(stats.sample_kept, expected.shape[0])
        np.testing.assert_array_equal(
            np.sort(sample, axis=0), np.sort(expected, axis=0))

    def test_deterministic_per_seed(self):
        a, _ = collect_from_tensors(tensors(), dim=8, sample_size=200, seed=9)
        b, _ = collect_from_tensors(tensors(), dim=8, sample_size=200, seed=9)
        np.testing.assert_array_equal(a, b)

    def test_fail_closed(self):
        with self.assertRaises(ValueError):  # cols not divisible by dim
            collect_from_tensors([("w", np.zeros((4, 30), np.float32))], dim=8)
        with self.assertRaises(ValueError):  # non-finite
            bad = np.zeros((4, 32), np.float32)
            bad[0, 0] = np.inf
            collect_from_tensors([("w", bad)], dim=8)
        with self.assertRaises(ValueError):  # tile budget below one row
            collect_from_tensors(tensors(count=1), dim=8, max_tile_bytes=8)
        with self.assertRaises(ValueError):  # empty stream
            collect_from_tensors([], dim=8)
        with self.assertRaises(ValueError):
            PrioritySampleCollector(8, 0)
        with self.assertRaises(ValueError):  # wrong subvector width
            PrioritySampleCollector(8, 10).update(np.zeros((3, 4), np.float32))


class TestTrainFromSample(unittest.TestCase):
    def test_centers_layout_and_encode_compatibility(self):
        result = calibrate_from_tensors(
            tensors(), dim=8, k=64, sample_size=1024, iterations=10, seed=2)
        self.assertEqual(result.codebook16.shape, (64, 8))
        self.assertEqual(result.codebook16.dtype, np.float16)
        self.assertTrue(np.isfinite(result.sample_distortion_mse))
        self.assertGreater(result.sample_distortion_mse, 0.0)
        w = tensors(count=1)[0][1]
        rep = encode_codebook(w, result.codebook16, dim=8)
        self.assertEqual(rep.codes.shape, (128, 8))

    def test_deterministic_and_kmeanspp(self):
        sample, _ = collect_from_tensors(
            tensors(), dim=8, sample_size=1024, seed=4)
        a, mse_a = train_codebook_from_sample(sample, k=32, seed=1)
        b, mse_b = train_codebook_from_sample(sample, k=32, seed=1)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(mse_a, mse_b)
        c, mse_c = train_codebook_from_sample(
            sample, k=32, seed=1, init="kmeans++")
        self.assertEqual(c.shape, (32, 8))
        self.assertTrue(np.isfinite(mse_c))

    def test_more_centers_not_worse_on_sample(self):
        sample, _ = collect_from_tensors(
            tensors(), dim=8, sample_size=2048, seed=6)
        _, mse_small = train_codebook_from_sample(
            sample, k=8, iterations=25, seed=1)
        _, mse_big = train_codebook_from_sample(
            sample, k=128, iterations=25, seed=1)
        self.assertLess(mse_big, mse_small)

    def test_fail_closed(self):
        sample = np.zeros((16, 8), np.float32)
        with self.assertRaises(ValueError):  # k exceeds sample
            train_codebook_from_sample(sample, k=32)
        with self.assertRaises(ValueError):  # k exceeds uint8 codes
            train_codebook_from_sample(np.zeros((512, 8), np.float32), k=257)
        with self.assertRaises(ValueError):
            train_codebook_from_sample(sample, k=4, init="random")
        with self.assertRaises(ValueError):
            train_codebook_from_sample(np.empty((0, 8), np.float32), k=1)


class TestCalibrateFromStore(unittest.TestCase):
    def test_store_path_and_stats(self):
        items = tensors(count=4)
        store = FakeStore(items)
        names = [name for name, _ in items]
        result = calibrate_from_store(
            store, names, dim=8, k=32, sample_size=512, iterations=5, seed=0)
        self.assertEqual(result.stats.order, names)
        self.assertEqual(result.stats.tensors_seen, 4)
        self.assertEqual(result.stats.sample_kept, 512)

    def test_store_fail_closed(self):
        store = FakeStore(tensors(count=2))
        with self.assertRaises(ValueError):  # duplicate names
            calibrate_from_store(store, ["layer0.weight"] * 2)
        with self.assertRaises(ValueError):  # empty names
            calibrate_from_store(store, [])


if __name__ == "__main__":
    unittest.main()
