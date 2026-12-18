"""Shard-a-shard tiled encode: synthetic only, no download.

Regression target: after the sharded store (#168) there was no encode
driver, so encoding a Qwen checkpoint would materialize each tensor
whole (gate/up 18944x3584 ~271 MB float32) with no tile bound and no
guarantee dense tensors are dropped between shards.
"""

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hpsi.codec import encode_additive
from hpsi.qwen_adapter import QwenConfig, layer_tensor_shapes
from hpsi.shard_encode import (
    encode_from_store,
    encode_tensor_tiled,
    plan_tiles,
)
from hpsi.sharded_store import ShardedSafetensorsStore

SMALL = QwenConfig(
    hidden_size=64, intermediate_size=128, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, vocab_size=256,
)


def write_shard(path, tensors):
    header, blobs, offset = {}, [], 0
    for name, arr in tensors.items():
        raw = np.asarray(arr, dtype="<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(arr.shape),
                        "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    head = json.dumps(header).encode()
    Path(path).write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))
    return offset


class TestPlanTiles(unittest.TestCase):
    def test_qwen_gate_shape_bounded(self):
        plan = plan_tiles(18944, 3584)  # gate/up, float32, 4 MiB budget
        self.assertLessEqual(plan.peak_tile_bytes, 4 * 1024 * 1024)
        self.assertEqual(plan.tile_rows, (4 * 1024 * 1024) // (3584 * 4))
        self.assertGreater(plan.tile_count, 1)
        down = plan_tiles(3584, 18944)
        self.assertLessEqual(down.peak_tile_bytes, 4 * 1024 * 1024)

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            plan_tiles(10, 3584, max_tile_bytes=100)  # < one row
        with self.assertRaises((TypeError, ValueError)):
            plan_tiles(0, 8)
        with self.assertRaises((TypeError, ValueError)):
            plan_tiles(8, 8, workers=0)
        self.assertEqual(plan_tiles(3, 8, workers=99).workers, 1)


class TestEncodeTensorTiled(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261217)
        self.w = (rng.standard_normal((130, 64)) * 0.05).astype(np.float32)
        self.codebooks = (rng.standard_normal((2, 16, 2)) * 0.05).astype(
            np.float16)

    def test_tiled_codes_equal_whole_tensor_codes(self):
        whole = encode_additive(self.w, self.codebooks, dim=2)
        results, stats = encode_tensor_tiled(
            self.w,
            lambda tile: encode_additive(tile, self.codebooks, dim=2),
            max_tile_bytes=64 * 4 * 16)  # 16-row tiles
        self.assertEqual(stats.tiles_encoded, 9)  # ceil(130/16)
        self.assertEqual(stats.dense_copy_bytes, 0)
        self.assertLessEqual(stats.peak_tile_bytes, 64 * 4 * 16)
        tiled = np.concatenate([r.codes for r in results], axis=1)
        np.testing.assert_array_equal(tiled, whole.codes)

    def test_workers_preserve_order_and_result(self):
        fn = lambda tile: tile.sum(axis=1)  # noqa: E731
        serial, _ = encode_tensor_tiled(self.w, fn, max_tile_bytes=64 * 4 * 8)
        parallel, _ = encode_tensor_tiled(
            self.w, fn, max_tile_bytes=64 * 4 * 8, workers=4)
        np.testing.assert_array_equal(
            np.concatenate(parallel), np.concatenate(serial))
        np.testing.assert_allclose(
            np.concatenate(serial), self.w.sum(axis=1), rtol=1e-6)

    def test_fail_closed(self):
        bad = self.w.copy()
        bad[0, 0] = np.inf
        with self.assertRaises(ValueError):
            encode_tensor_tiled(bad, lambda t: t)
        with self.assertRaises(ValueError):
            encode_tensor_tiled(np.zeros((2, 2, 2), np.float32), lambda t: t)
        with self.assertRaises(TypeError):
            encode_tensor_tiled(self.w, None)


class TestEncodeFromStore(unittest.TestCase):
    def test_shard_grouped_bounded_encode(self):
        rng = np.random.default_rng(11)
        tensors = {}
        for layer in (0, 1):
            for name, shape in layer_tensor_shapes(SMALL, layer).items():
                tensors[name] = (rng.standard_normal(shape) * 0.05).astype(
                    np.float32)
        names = sorted(tensors)
        with tempfile.TemporaryDirectory() as tmp:
            weight_map, total = {}, 0
            for i in range(3):
                shard = f"model-{i + 1:05d}-of-00003.safetensors"
                part = {n: tensors[n] for j, n in enumerate(names)
                        if j % 3 == i}
                total += write_shard(Path(tmp) / shard, part)
                weight_map.update({n: shard for n in part})
            (Path(tmp) / "model.safetensors.index.json").write_text(json.dumps(
                {"metadata": {"total_size": total},
                 "weight_map": weight_map}))
            with ShardedSafetensorsStore(tmp) as store:
                encoded, stats = encode_from_store(
                    store, names, lambda tile: float(tile.sum()),
                    max_tile_bytes=64 * 4 * 8)
                # Each shard opened once for the whole encode.
                self.assertEqual(store.stats.shards_opened, 3)
                self.assertEqual(store.stats.peak_open_shards, 1)
        self.assertEqual(set(encoded), set(names))
        self.assertEqual(stats.tensors_encoded, len(names))
        self.assertEqual(stats.dense_copy_bytes, 0)
        self.assertLessEqual(stats.peak_tile_bytes, 64 * 4 * 8)
        # Peak dense input is one tensor, never the whole checkpoint.
        self.assertEqual(stats.peak_input_bytes,
                         max(t.nbytes for t in tensors.values()))
        for name in names:
            self.assertAlmostEqual(
                sum(encoded[name]), float(tensors[name].sum()), places=3)

    def test_duplicate_names_fail_before_read(self):
        class Boom:
            def iter_tensors(self, names):
                raise AssertionError("must not read")

        with self.assertRaises(ValueError):
            encode_from_store(Boom(), ["a", "a"], lambda t: t)
        with self.assertRaises(ValueError):
            encode_from_store(Boom(), [], lambda t: t)


if __name__ == "__main__":
    unittest.main()
