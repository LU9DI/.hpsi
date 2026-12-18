"""Native prefill (batch>=8) vs NumPy lookup/slab, Pythia-1B shapes.

Synthetic reps at the exact 1B coded-linear shapes (attn dense
2048x2048, MLP 8192x2048 and 2048x8192), stages=5/dim=8/group=128
(the encode_model configuration), batch 64 and 512 (the 1B bench
prefill length). Kernel timing only -- synthetic reps are never
model-quality evidence. Interleaved medians; same-run ratio is the
signal on a shared runner. ``--quick`` (CI smoke) uses batch 64/512
with 3 trials; default 5 trials. Prints one JSON object; writes
results/native_prefill_latency.json only with ``--write``.
"""
from __future__ import annotations

import argparse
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

SHAPES = [(2048, 2048), (8192, 2048), (2048, 8192)]


def main(trials=5, batches=(64, 512), write=False):
    rng = np.random.default_rng(20261217)
    rows = []
    for m, n in SHAPES:
        rep = codec.ScaledAdditiveRepresentation(
            codes=rng.integers(0, 256, (5, m, n // 8), dtype=np.uint8),
            codebooks=(rng.standard_normal((5, 256, 8)) * 0.05)
            .astype(np.float16),
            scales=np.ones((m, n // 128), dtype=np.float16),
            shape=(m, n), dim=8, group=128)
        for batch in batches:
            x = (rng.standard_normal((batch, n)) * 0.1).astype(np.float32)
            fns = {
                "numpy_lookup": lambda: codec.scaled_additive_lookup_kernel(x, rep),
                "numpy_slab": lambda: codec.scaled_additive_slab_kernel(x, rep),
                "native": lambda: codec.scaled_additive_kernel(x, rep),
            }
            ref = fns["numpy_lookup"]()
            rel = float(np.linalg.norm(fns["native"]() - ref)
                        / np.linalg.norm(ref))
            ts = {k: [] for k in fns}
            for _ in range(trials):
                for name, fn in fns.items():
                    t0 = time.perf_counter()
                    fn()
                    ts[name].append((time.perf_counter() - t0) * 1e3)
            med = {k: statistics.median(v) for k, v in ts.items()}
            row = {"shape": [m, n], "batch": batch, "rel_err": rel,
                   **{f"{k}_ms": med[k] for k in med},
                   "native_vs_lookup": med["numpy_lookup"] / med["native"],
                   "native_vs_slab": med["numpy_slab"] / med["native"]}
            rows.append(row)
            print(row, flush=True)
    result = {"protocol": "synthetic 1B shapes stages5/dim8/group128, "
                          "interleaved median, HPSI_NATIVE_KERNEL=1",
              "trials": trials, "rows": rows}
    if write:
        out = (Path(__file__).parent / "results"
               / "native_prefill_latency.json")
        out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    main(trials=3 if a.quick else 5, write=a.write)
