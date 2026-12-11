"""Feature 004 benchmark: lookup acceleration for the VQ dim 4 kernel.

Same matrix/seeds/splits/protocol as Feature 003 (4096x4096, held-out
batch 64, warmup + 7 trials). The slab kernel (before) and the lookup
kernel (after) run on the identical VQ dim 4 representation, interleaved
with alternating order per round so machine drift hits both. Secondary:
batch sensitivity at batch 1/8/64 (3 trials each, interleaved).
Writes benchmarks/results/feature004.json and .md with measured numbers.
Usage: python3 benchmarks/feature004.py [--size 4096] [--batch 64] [--trials 7]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from feature002 import store_and_reload
from hpsi import codec
from hpsi.writer import TensorInput


def interleaved(kernels: dict, x, trials: int):
    """Warm up each kernel once, then time them round-robin, alternating
    the order each round. Returns (outputs, latency dict per kernel)."""
    outputs = {name: fn(x, None) for name, fn in kernels.items()}
    samples = {name: [] for name in kernels}
    names = list(kernels)
    for r in range(trials):
        order = names if r % 2 == 0 else names[::-1]
        for name in order:
            t0 = time.perf_counter()
            outputs[name] = kernels[name](x, None)
            samples[name].append((time.perf_counter() - t0) * 1000.0)
    latency = {}
    for name, s in samples.items():
        s_sorted = sorted(s)
        latency[name] = {
            "median_ms": statistics.median(s),
            "p95_ms": s_sorted[min(len(s) - 1, int(0.95 * len(s)))],
            "min_ms": s_sorted[0],
            "trials": trials,
            "samples_ms": s,
        }
    return outputs, latency


def kernel_stats(kernel, x):
    stats = codec.KernelStats()
    tracemalloc.start()
    kernel(x, stats)
    tracemalloc.stop()
    return {
        "dense_weight_bytes_materialized": stats.dense_weight_bytes_materialized,
        "max_decoded_slab_bytes": stats.max_decoded_slab_bytes,
        "max_lookup_table_bytes": stats.max_lookup_table_bytes,
        "peak_incremental_bytes": stats.peak_incremental_bytes,
        "groups_processed": stats.groups_processed,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--out-dir", default=str(Path(__file__).parent / "results"))
    args = parser.parse_args()
    m = n = args.size

    w = codec.generate_matrix(m, n)
    splits = codec.input_splits(args.batch, n)
    x = splits["held_out"]

    y_ref = codec.fp16_kernel(x, w.astype(np.float16))

    # VQ dim 4, encoded exactly as in Feature 003
    t0 = time.perf_counter()
    codebook = codec.train_codebook(w, dim=4)
    rep = codec.encode_codebook(w, codebook, dim=4)
    encode_s = time.perf_counter() - t0
    del w, codebook
    with tempfile.TemporaryDirectory() as tmp_name:
        size, payload = store_and_reload(Path(tmp_name), "vq_dim4", [
            TensorInput("codes", rep.codes.shape, "u8", rep.codes.tobytes()),
            TensorInput("codebook", rep.codebook.shape, "f16",
                        rep.codebook.tobytes()),
        ])
    rep = codec.CodebookRepresentation(
        np.frombuffer(payload["codes"], dtype=np.uint8).reshape(rep.codes.shape),
        np.frombuffer(payload["codebook"], dtype=np.float16).reshape(
            rep.codebook.shape),
        (m, n), dim=4)
    del payload

    kernels = {
        "slab": lambda xx, st: codec.codebook_kernel(xx, rep, st),
        "lookup": lambda xx, st: codec.codebook_lookup_kernel(xx, rep, st),
    }
    outputs, latency = interleaved(kernels, x, args.trials)
    results = {}
    for name in kernels:
        results[name] = {
            "latency": latency[name],
            "error_held_out": codec.error_metrics(outputs[name], y_ref),
            **kernel_stats(kernels[name], x),
        }
    max_abs_diff = float(np.abs(outputs["lookup"] - outputs["slab"]).max())
    speedup = latency["slab"]["median_ms"] / latency["lookup"]["median_ms"]

    # Secondary: batch sensitivity, same representation, held-out seed
    batch_sensitivity = {}
    for batch in (1, 8, 64):
        xb = codec.generate_inputs(batch, n, codec.SEED_HELD_OUT)
        _, lat_b = interleaved(kernels, xb, 3)
        batch_sensitivity[str(batch)] = {
            name: {"median_ms": lat_b[name]["median_ms"],
                   "min_ms": lat_b[name]["min_ms"], "trials": 3}
            for name in kernels
        }
        batch_sensitivity[str(batch)]["speedup_median"] = (
            lat_b["slab"]["median_ms"] / lat_b["lookup"]["median_ms"])

    report = {
        "feature": "004-lookup-vq",
        "matrix": {"shape": [m, n], "distribution": "gaussian/sqrt(n)",
                   "seed": codec.SEED_MATRIX},
        "splits": {"batch": args.batch,
                   "seeds": {"calibration": codec.SEED_CALIBRATION,
                             "validation": codec.SEED_VALIDATION,
                             "held_out": codec.SEED_HELD_OUT}},
        "codec_params": {"vq_dim": 4, "codebook_k": codec.CODEBOOK_K,
                         "codebook_seed": codec.SEED_CODEBOOK},
        "artifact_bytes": size,
        "bits_per_weight": size * 8 / (m * n),
        "encode_s": encode_s,
        "environment": {"python": platform.python_version(),
                        "numpy": np.__version__,
                        "platform": platform.platform(),
                        "cpu_count": os.cpu_count()},
        "protocol": "warmup + interleaved trials, alternating order; "
                    "same matrix/splits as Feature 003",
        "results": results,
        "lookup_vs_slab": {
            "max_abs_diff": max_abs_diff,
            "speedup_median": speedup,
            "lookup_faster": bool(speedup > 1.0),
        },
        "batch_sensitivity": batch_sensitivity,
        "notes": [
            "Synthetic Gaussian weights; no real-model quality claim.",
            "Identical VQ dim 4 artifact as Feature 003; only the kernel "
            "changes. Artifact bytes are the actual .hpsi container size.",
            "Lookup table is K x batch partial products rebuilt per group "
            "from runtime inputs; codes transpose cost is inside the "
            "measured kernel.",
            "Latency warm-cache, same process, interleaved; compare "
            "within this run only.",
        ],
    }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "feature004.json").write_text(json.dumps(report, indent=2) + "\n")

    lines = [
        "# Feature 004 benchmark results", "",
        f"Matrix {m}x{n} Gaussian/sqrt(n), seed {codec.SEED_MATRIX}; "
        f"batch {args.batch}; held-out seed {codec.SEED_HELD_OUT}; "
        f"Python {report['environment']['python']}, NumPy {np.__version__}, "
        f"{report['environment']['platform']}, CPUs {os.cpu_count()}.", "",
        f"VQ dim 4 artifact {size} bytes "
        f"({report['bits_per_weight']:.3f} bits/weight), encode "
        f"{encode_s:.2f} s. Slab (before) vs lookup (after), interleaved "
        f"warmup + {args.trials} trials, alternating order.", "",
        "| Kernel | Median ms | p95 ms | Min ms | Held-out rel L2 | Cosine |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("slab", "lookup"):
        e = results[name]
        lines.append(
            f"| {name} | {e['latency']['median_ms']:.2f} | "
            f"{e['latency']['p95_ms']:.2f} | {e['latency']['min_ms']:.2f} | "
            f"{e['error_held_out']['relative_l2']:.4f} | "
            f"{e['error_held_out']['cosine']:.5f} |")
    lines += [
        "",
        f"- Speedup (median slab / median lookup): {speedup:.2f}x; "
        f"lookup faster: {speedup > 1.0}.",
        f"- Lookup vs slab max abs output diff: {max_abs_diff:.3e}.",
    ]
    for name in ("slab", "lookup"):
        e = results[name]
        lines.append(
            f"- {name} kernel: dense W materialized "
            f"{e['dense_weight_bytes_materialized']} bytes; max decoded slab "
            f"{e['max_decoded_slab_bytes']} bytes; max lookup table "
            f"{e['max_lookup_table_bytes']} bytes; peak incremental "
            f"allocation {e['peak_incremental_bytes']} bytes (tracemalloc).")
    lines += ["", "Batch sensitivity (median ms, 3 interleaved trials):", "",
              "| Batch | Slab | Lookup | Speedup |", "|---:|---:|---:|---:|"]
    for batch, e in batch_sensitivity.items():
        lines.append(
            f"| {batch} | {e['slab']['median_ms']:.2f} | "
            f"{e['lookup']['median_ms']:.2f} | {e['speedup_median']:.2f}x |")
    lines += ["", "Synthetic weights only; no speedup/compression claim "
              "beyond these measured numbers."]
    (out / "feature004.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
