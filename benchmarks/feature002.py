"""Feature 002 benchmark: FP16 vs INT4 vs INT2 vs codebook direct compute.

Writes benchmarks/results/feature002.json and .md with measured numbers only.
Usage: python3 benchmarks/feature002.py [--size 4096] [--batch 64] [--trials 7]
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

import numpy as np

from hpsi import codec
from hpsi.reader import HpsiReader
from hpsi.writer import TensorInput, write_container


def timed(fn, trials: int) -> tuple[object, dict]:
    fn()  # warmup
    samples = []
    result = None
    for _ in range(trials):
        t0 = time.perf_counter()
        result = fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return result, {
        "median_ms": statistics.median(samples),
        "p95_ms": samples[min(len(samples) - 1, int(0.95 * len(samples)))],
        "min_ms": samples[0],
        "trials": trials,
    }


def store_and_reload(tmp: Path, name: str, tensors: list[TensorInput]) -> tuple[int, dict[str, bytes]]:
    path = tmp / f"{name}.hpsi"
    write_container(path, tensors)
    size = path.stat().st_size
    payloads: dict[str, bytes] = {}
    with HpsiReader.open(path) as reader:
        for tensor in reader.tensors:
            payloads[tensor.name] = b"".join(
                reader.read_tensor_block(tensor.name, i)
                for i in range(tensor.block_count)
            )
    return size, payloads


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
    results: dict[str, dict] = {}

    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)

        # FP16 reference
        t0 = time.perf_counter()
        w16 = w.astype(np.float16)
        encode_s = time.perf_counter() - t0
        size, payload = store_and_reload(tmp, "fp16", [
            TensorInput("weights", (m, n), "f16", w16.tobytes())])
        w16 = np.frombuffer(payload["weights"], dtype=np.float16).reshape(m, n)
        y_ref, lat = timed(lambda: codec.fp16_kernel(x, w16), args.trials)
        results["fp16"] = {"artifact_bytes": size, "encode_s": encode_s,
                           "latency": lat, "error_held_out": codec.error_metrics(y_ref, y_ref)}
        del w16

        # INT baselines
        for bits in (4, 2):
            t0 = time.perf_counter()
            rep = codec.quantize_int(w, bits)
            encode_s = time.perf_counter() - t0
            size, payload = store_and_reload(tmp, f"int{bits}", [
                TensorInput("packed", rep.packed.shape, "u8", rep.packed.tobytes()),
                TensorInput("scales", rep.scales.shape, "f16", rep.scales.tobytes()),
            ])
            rep = codec.IntRepresentation(
                bits,
                np.frombuffer(payload["packed"], dtype=np.uint8).reshape(rep.packed.shape),
                np.frombuffer(payload["scales"], dtype=np.float16).reshape(rep.scales.shape),
                (m, n))
            y, lat = timed(lambda: codec.int_kernel(x, rep), args.trials)
            results[f"int{bits}"] = {"artifact_bytes": size, "encode_s": encode_s,
                                     "latency": lat,
                                     "error_held_out": codec.error_metrics(y, y_ref)}
            del rep, y

        # Codebook direct compute
        t0 = time.perf_counter()
        codebook = codec.train_codebook(w)
        rep = codec.encode_codebook(w, codebook)
        encode_s = time.perf_counter() - t0
        del w  # kernel path must not need dense W
        size, payload = store_and_reload(tmp, "codebook", [
            TensorInput("codes", rep.codes.shape, "u8", rep.codes.tobytes()),
            TensorInput("codebook", rep.codebook.shape, "f16", rep.codebook.tobytes()),
        ])
        rep = codec.CodebookRepresentation(
            np.frombuffer(payload["codes"], dtype=np.uint8).reshape(rep.codes.shape),
            np.frombuffer(payload["codebook"], dtype=np.float16).reshape(rep.codebook.shape),
            (m, n))
        stats = codec.KernelStats()
        tracemalloc.start()
        y = codec.codebook_kernel(x, rep, stats)
        tracemalloc.stop()
        y, lat = timed(lambda: codec.codebook_kernel(x, rep), args.trials)
        results["codebook"] = {
            "artifact_bytes": size, "encode_s": encode_s, "latency": lat,
            "error_held_out": codec.error_metrics(y, y_ref),
            "dense_weight_bytes_materialized": stats.dense_weight_bytes_materialized,
            "max_decoded_slab_bytes": stats.max_decoded_slab_bytes,
            "peak_incremental_bytes": stats.peak_incremental_bytes,
            "groups_processed": stats.groups_processed,
        }

    for entry in results.values():
        entry["bits_per_weight"] = entry["artifact_bytes"] * 8 / (m * n)
        entry["size_ratio_vs_fp16"] = results["fp16"]["artifact_bytes"] / entry["artifact_bytes"]

    report = {
        "feature": "002-encoded-matrix-operator",
        "matrix": {"shape": [m, n], "distribution": "gaussian/sqrt(n)",
                   "seed": codec.SEED_MATRIX},
        "splits": {"batch": args.batch,
                   "seeds": {"calibration": codec.SEED_CALIBRATION,
                             "validation": codec.SEED_VALIDATION,
                             "held_out": codec.SEED_HELD_OUT}},
        "codec_params": {"int_group": codec.INT_GROUP,
                         "codebook_dim": codec.CODEBOOK_DIM,
                         "codebook_k": codec.CODEBOOK_K,
                         "codebook_seed": codec.SEED_CODEBOOK},
        "environment": {"python": platform.python_version(),
                        "numpy": np.__version__,
                        "platform": platform.platform(),
                        "cpu_count": os.cpu_count()},
        "results": results,
        "notes": [
            "Synthetic Gaussian weights; no real-model quality claim.",
            "Artifact bytes are actual .hpsi container file sizes.",
            "Latency warm-cache, same process; compare within this run only.",
            "Codebook kernel decodes one m x 8 slab per group; no dense W.",
        ],
    }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "feature002.json").write_text(json.dumps(report, indent=2) + "\n")

    lines = [
        "# Feature 002 benchmark results", "",
        f"Matrix {m}x{n} Gaussian/sqrt(n), seed {codec.SEED_MATRIX}; "
        f"batch {args.batch}; held-out seed {codec.SEED_HELD_OUT}; "
        f"Python {report['environment']['python']}, NumPy {np.__version__}, "
        f"{report['environment']['platform']}, CPUs {os.cpu_count()}.", "",
        "| Representation | Artifact bytes | Bits/weight | vs FP16 size | "
        "Median ms | p95 ms | Held-out rel L2 | Cosine | Encode s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, e in results.items():
        lines.append(
            f"| {name} | {e['artifact_bytes']} | {e['bits_per_weight']:.3f} | "
            f"{e['size_ratio_vs_fp16']:.2f}x | {e['latency']['median_ms']:.2f} | "
            f"{e['latency']['p95_ms']:.2f} | {e['error_held_out']['relative_l2']:.4f} | "
            f"{e['error_held_out']['cosine']:.5f} | {e['encode_s']:.2f} |")
    cb = results["codebook"]
    lines += ["",
              f"Codebook kernel: dense W materialized "
              f"{cb['dense_weight_bytes_materialized']} bytes; max decoded slab "
              f"{cb['max_decoded_slab_bytes']} bytes; peak incremental allocation "
              f"{cb['peak_incremental_bytes']} bytes (tracemalloc).",
              "", "Synthetic weights only; no speedup/compression claim beyond "
              "these measured numbers."]
    (out / "feature002.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
