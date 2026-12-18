"""Sharded safetensors store: synthetic shards only, no download.

Regression target: the multi-shard Qwen checkpoint layout could not be
read by the library at all (single-file store), and the only shard
reader (benchmarks/feature031.py) opened every mmap up front with no
BF16 and no index validation.
"""

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hpsi.qwen_adapter import QwenConfig, layer_tensor_shapes
from hpsi.sharded_store import ShardedSafetensorsStore

SMALL = QwenConfig(
    hidden_size=64, intermediate_size=128, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, vocab_size=256,
)


def write_shard(path, tensors, dtype="F32"):
    header, blobs, offset = {}, [], 0
    for name, arr in tensors.items():
        if dtype == "BF16":
            raw = (np.asarray(arr, dtype=np.float32).view(np.uint32) >> 16)
            raw = raw.astype("<u2").tobytes()
        else:
            raw = np.asarray(arr, dtype="<f4").tobytes()
        header[name] = {
            "dtype": dtype, "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    head = json.dumps(header).encode()
    Path(path).write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))
    return offset


def make_checkpoint(tmp, layers=(0, 1), n_shards=3, dtype="F32"):
    """Layer tensors round-robin across shards (worst case interleaving)."""
    rng = np.random.default_rng(11)
    tensors = {}
    for layer in layers:
        for name, shape in layer_tensor_shapes(SMALL, layer).items():
            tensors[name] = (rng.standard_normal(shape) * 0.05).astype(np.float32)
    names = sorted(tensors)
    weight_map, total = {}, 0
    for i in range(n_shards):
        shard = f"model-{i + 1:05d}-of-{n_shards:05d}.safetensors"
        part = {n: tensors[n] for j, n in enumerate(names) if j % n_shards == i}
        total += write_shard(Path(tmp) / shard, part, dtype)
        weight_map.update({n: shard for n in part})
    (Path(tmp) / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weight_map}))
    return tensors


class TestShardedStore(unittest.TestCase):
    def test_lazy_one_shard_open_and_grouped_iter(self):
        with tempfile.TemporaryDirectory() as tmp:
            tensors = make_checkpoint(tmp)
            with ShardedSafetensorsStore(tmp) as store:
                self.assertEqual(store.stats.shards_opened, 0)  # lazy
                self.assertEqual(len(store.shards), 3)
                seen = {}
                for layer in (0, 1):
                    for name, arr in store.iter_layer(SMALL, layer):
                        seen[name] = arr
                self.assertEqual(set(seen), set(tensors))
                for name, arr in seen.items():
                    np.testing.assert_array_equal(arr, tensors[name])
                # Grouped: 3 opens per layer, never 12 tensor switches.
                self.assertEqual(store.stats.shards_opened, 6)
                self.assertEqual(store.stats.peak_open_shards, 1)
                self.assertEqual(store.stats.tensors_read, len(tensors))
                with self.assertRaises(KeyError):
                    store.get("model.layers.9.mlp.gate_proj.weight")

    def test_bf16_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            tensors = make_checkpoint(tmp, layers=(0,), n_shards=2, dtype="BF16")
            with ShardedSafetensorsStore(tmp) as store:
                for name, arr in store.iter_layer(SMALL, 0):
                    expected = (
                        (tensors[name].view(np.uint32) >> 16) << 16
                    ).view(np.float32)
                    np.testing.assert_array_equal(arr, expected)

    def test_single_file_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            tensors = {"a": np.ones((2, 3), dtype=np.float32)}
            write_shard(Path(tmp) / "model.safetensors", tensors)
            with ShardedSafetensorsStore(tmp) as store:
                self.assertEqual(store.names(), ["a"])
                np.testing.assert_array_equal(store.get("a"), tensors["a"])

    def test_index_fail_closed(self):
        cases = [
            {"weight_map": {"a": "../evil.safetensors"}},          # traversal
            {"weight_map": {"a": "sub/model.safetensors"}},        # subdir
            {"weight_map": {"a": "model.bin"}},                    # not safetensors
            {"weight_map": {}},                                    # empty
            {"weight_map": {"a": "model-00001-of-00001.safetensors"},
             "metadata": {"total_size": 10 ** 12}},                # total_size lie
            {"weight_map": {"a": "missing.safetensors"}},          # missing shard
        ]
        for index in cases:
            with tempfile.TemporaryDirectory() as tmp:
                write_shard(Path(tmp) / "model-00001-of-00001.safetensors",
                            {"a": np.ones(2, dtype=np.float32)})
                (Path(tmp) / "model.safetensors.index.json").write_text(
                    json.dumps(index))
                with self.assertRaises(ValueError, msg=str(index)):
                    ShardedSafetensorsStore(tmp)

    def test_shard_tensor_set_mismatch_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_shard(Path(tmp) / "model-00001-of-00001.safetensors",
                        {"a": np.ones(2, dtype=np.float32),
                         "extra": np.ones(2, dtype=np.float32)})
            (Path(tmp) / "model.safetensors.index.json").write_text(json.dumps(
                {"weight_map": {"a": "model-00001-of-00001.safetensors"}}))
            with ShardedSafetensorsStore(tmp) as store:
                with self.assertRaises(ValueError):
                    store.get("a")

    def test_closed_store_rejects_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_checkpoint(tmp, layers=(0,), n_shards=1)
            store = ShardedSafetensorsStore(tmp)
            name = store.names()[0]
            store.get(name)
            store.close()
            with self.assertRaises(ValueError):
                store.get(name)


if __name__ == "__main__":
    unittest.main()
