"""Synthetic shard-a-shard streaming smoke. No download, no quality claim.

Builds a 28-layer-shaped inventory (reduced geometry) round-robin over
4 shards -- worst-case interleaving -- and streams every layer through
ShardedSafetensorsStore, proving each shard opens once per layer with
peak_open_shards == 1.  The real Qwen2.5-7B run stays separately gated
(cloud/CI only, never the owner's PC).
"""

import json
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from hpsi.qwen_adapter import QwenConfig, layer_tensor_shapes
from hpsi.sharded_store import ShardedSafetensorsStore


def main() -> int:
    cfg = QwenConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=28,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=256,
    )
    rng = np.random.default_rng(20261218)
    tensors = {}
    for layer in range(cfg.num_hidden_layers):
        for name, shape in layer_tensor_shapes(cfg, layer).items():
            tensors[name] = (rng.standard_normal(shape) * 0.05).astype(np.float32)
    names, n_shards = sorted(tensors), 4
    with tempfile.TemporaryDirectory() as tmp:
        weight_map, total = {}, 0
        for i in range(n_shards):
            shard = f"model-{i + 1:05d}-of-{n_shards:05d}.safetensors"
            part = {n: tensors[n] for j, n in enumerate(names)
                    if j % n_shards == i}
            header, blobs, offset = {}, [], 0
            for name, arr in part.items():
                raw = np.asarray(arr, dtype="<f4").tobytes()
                header[name] = {"dtype": "F32", "shape": list(arr.shape),
                                "data_offsets": [offset, offset + len(raw)]}
                blobs.append(raw)
                offset += len(raw)
            head = json.dumps(header).encode()
            Path(tmp, shard).write_bytes(
                struct.pack("<Q", len(head)) + head + b"".join(blobs))
            total += offset
            weight_map.update({n: shard for n in part})
        Path(tmp, "model.safetensors.index.json").write_text(json.dumps(
            {"metadata": {"total_size": total}, "weight_map": weight_map}))
        exact = True
        with ShardedSafetensorsStore(tmp) as store:
            for layer in range(cfg.num_hidden_layers):
                for name, arr in store.iter_layer(cfg, layer):
                    exact &= bool(np.array_equal(arr, tensors[name]))
            stats = store.stats
    result = {
        "experiment": "qwen sharded streaming synthetic smoke",
        "synthetic": True,
        "downloaded_bytes": 0,
        "layers": cfg.num_hidden_layers,
        "tensors": len(tensors),
        "shards": n_shards,
        "shards_opened": stats.shards_opened,
        "expected_grouped_opens": cfg.num_hidden_layers * n_shards,
        "peak_open_shards": stats.peak_open_shards,
        "exact": exact,
        "verdict": "PASSOU" if exact and stats.peak_open_shards == 1
        and stats.shards_opened == cfg.num_hidden_layers * n_shards else "FALHOU",
        "final_go": "BLOCKED",
    }
    print(json.dumps(result, indent=2))
    return 0 if result["verdict"] == "PASSOU" else 1


if __name__ == "__main__":
    raise SystemExit(main())
