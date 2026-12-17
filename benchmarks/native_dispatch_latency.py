"""Batch-1 native dispatch latency vs NumPy lookup (synthetic).

Pythia-70m linear shapes, dim2/2-stage/group64 synthetic reps (same
protocol family as feature036; synthetic = kernel timing only, never
model-quality evidence). Interleaved medians; same-run ratio is the
signal on a shared VM. Writes results JSON next to this script's
results dir when run as main.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["HPSI_NATIVE_KERNEL"] = "1"

import numpy as np

from hpsi import codec

SHAPES = [(512, 512), (2048, 512), (512, 2048), (1024, 1024)]


def main(trials=30):
    rng = np.random.default_rng(20261217)
    rows = []
    for m, n in SHAPES:
        rep = codec.ScaledAdditiveRepresentation(
            codes=rng.integers(0, 256, (2, m, n // 2), dtype=np.uint8),
            codebooks=(rng.standard_normal((2, 256, 2)) * 0.05)
            .astype(np.float16),
            scales=np.ones((m, n // 64), dtype=np.float16),
            shape=(m, n), dim=2, group=64)
        x = (rng.standard_normal((1, n)) * 0.1).astype(np.float32)
        ref = codec.scaled_additive_lookup_kernel(x, rep)
        got = codec.scaled_additive_kernel(x, rep)
        rel = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
        ts = {"numpy": [], "native": []}
        for _ in range(trials):
            for name, fn in (
                    ("numpy", lambda: codec.scaled_additive_lookup_kernel(x, rep)),
                    ("native", lambda: codec.scaled_additive_kernel(x, rep))):
                t0 = time.perf_counter()
                fn()
                ts[name].append(time.perf_counter() - t0)
        row = {"shape": [m, n], "rel_err": rel,
               "numpy_ms": statistics.median(ts["numpy"]) * 1e3,
               "native_ms": statistics.median(ts["native"]) * 1e3}
        row["speedup"] = row["numpy_ms"] / row["native_ms"]
        rows.append(row)
        print(row, flush=True)
    out = (Path(__file__).parent / "results"
           / "native_dispatch_latency_20261217.json")
    out.write_text(json.dumps(
        {"protocol": "synthetic dim2/2-stage/group64, batch1, "
                     "interleaved median of 30, shared VM",
         "rows": rows}, indent=1) + "\n")
    return rows


if __name__ == "__main__":
    main()
