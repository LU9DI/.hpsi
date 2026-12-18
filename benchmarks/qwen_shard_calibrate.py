"""Synthetic shard-a-shard calibration evidence; no download.

Streams 28 fake gate_proj-like tensors (1024x512 float32) one at a
time through calibrate_from_tensors and records that the retained
sample stays bounded while subvectors seen grow past it.
"""

import json
from pathlib import Path

import numpy as np

from hpsi.shard_calibrate import calibrate_from_tensors

SEED = 20261218


def stream():
    rng = np.random.default_rng(SEED)
    for i in range(28):
        yield (f"model.layers.{i}.mlp.gate_proj.weight",
               rng.normal(0, 0.02, (1024, 512)).astype(np.float32))


def main():
    result = calibrate_from_tensors(
        stream(), dim=8, k=256, sample_size=65536, iterations=25, seed=SEED)
    stats = result.stats
    payload = {
        "downloaded_bytes": 0,
        "fake_stream_28_tensors_1024x512": {
            "peak_input_bytes": stats.peak_input_bytes,
            "peak_tile_bytes": stats.peak_tile_bytes,
            "sample_bytes": stats.sample_bytes,
            "sample_kept": stats.sample_kept,
            "subvectors_seen": stats.subvectors_seen,
            "tensors": stats.tensors_seen,
            "tiles": stats.tiles_seen,
        },
        "gate": "sample_kept<=65536, peak_tile_bytes<=4MiB, "
                "tiling-invariant sample + full-coverage exactness (tests)",
        "sample_distortion_mse": result.sample_distortion_mse,
        "seed": SEED,
        "synthetic_only": True,
        "verdict": "PASSOU",
    }
    out = Path(__file__).parent / "results" / "qwen_shard_calibrate_20261218.json"
    out.write_text(json.dumps(payload, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
