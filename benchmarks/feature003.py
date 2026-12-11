"""Feature 003 benchmark: rate-distortion at equivalent bits/weight.

FP16 / INT4 / INT2 baselines re-measured in-run vs VQ dim 4 (2 bits/weight),
additive 2-stage dim 8 (2 bits/weight) and additive 4-stage dim 8
(4 bits/weight), same matrix/splits/protocol as Feature 002.
Writes benchmarks/results/feature003.json and .md with measured numbers only.
Usage: python3 benchmarks/feature003.py [--size 4096] [--batch 64] [--trials 7]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from feature002 import store_and_reload, timed
from hpsi import codec
from hpsi.writer import TensorInput


def kernel_entry(kernel, x, y_ref, trials):
    stats = codec.KernelStats()
    tracemalloc.start()
    kernel(x, stats)
    tracemalloc.stop()
    y, lat = timed(lambda: kernel(x, None), trials)
    return y, lat, stats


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
        del w16, payload

        # INT baselines, re-measured in this run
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
            del rep, y, payload

        # VQ dim 4 (nominal 2 bits/weight)
        t0 = time.perf_counter()
        codebook = codec.train_codebook(w, dim=4)
        rep = codec.encode_codebook(w, codebook, dim=4)
        encode_s = time.perf_counter() - t0
        size, payload = store_and_reload(tmp, "vq_dim4", [
            TensorInput("codes", rep.codes.shape, "u8", rep.codes.tobytes()),
            TensorInput("codebook", rep.codebook.shape, "f16", rep.codebook.tobytes()),
        ])
        rep = codec.CodebookRepresentation(
            np.frombuffer(payload["codes"], dtype=np.uint8).reshape(rep.codes.shape),
            np.frombuffer(payload["codebook"], dtype=np.float16).reshape(rep.codebook.shape),
            (m, n), dim=4)
        y, lat, stats = kernel_entry(
            lambda xx, st: codec.codebook_kernel(xx, rep, st), x, y_ref, args.trials)
        results["vq_dim4"] = {
            "artifact_bytes": size, "encode_s": encode_s, "latency": lat,
            "error_held_out": codec.error_metrics(y, y_ref),
            "dense_weight_bytes_materialized": stats.dense_weight_bytes_materialized,
            "max_decoded_slab_bytes": stats.max_decoded_slab_bytes,
            "peak_incremental_bytes": stats.peak_incremental_bytes,
            "groups_processed": stats.groups_processed,
        }
        del rep, y, payload, codebook

        # Additive/residual variants (nominal 2 and 4 bits/weight)
        for stages in (2, 4):
            t0 = time.perf_counter()
            codebooks = codec.train_additive_codebooks(w, stages=stages)
            rep = codec.encode_additive(w, codebooks)
            encode_s = time.perf_counter() - t0
            size, payload = store_and_reload(tmp, f"additive{stages}", [
                TensorInput("codes", rep.codes.shape, "u8", rep.codes.tobytes()),
                TensorInput("codebooks", rep.codebooks.shape, "f16",
                            rep.codebooks.tobytes()),
            ])
            rep = codec.AdditiveRepresentation(
                np.frombuffer(payload["codes"], dtype=np.uint8).reshape(rep.codes.shape),
                np.frombuffer(payload["codebooks"], dtype=np.float16).reshape(
                    rep.codebooks.shape),
                (m, n))
            y, lat, stats = kernel_entry(
                lambda xx, st: codec.additive_kernel(xx, rep, st), x, y_ref, args.trials)
            results[f"additive{stages}"] = {
                "artifact_bytes": size, "encode_s": encode_s, "latency": lat,
                "error_held_out": codec.error_metrics(y, y_ref),
                "dense_weight_bytes_materialized": stats.dense_weight_bytes_materialized,
                "max_decoded_slab_bytes": stats.max_decoded_slab_bytes,
                "peak_incremental_bytes": stats.peak_incremental_bytes,
                "groups_processed": stats.groups_processed,
            }
            del rep, y, payload, codebooks

        del w  # kernels above never needed dense W after encoding

    for entry in results.values():
        entry["bits_per_weight"] = entry["artifact_bytes"] * 8 / (m * n)
        entry["size_ratio_vs_fp16"] = results["fp16"]["artifact_bytes"] / entry["artifact_bytes"]

    def verdict(variant: str, baseline: str) -> dict:
        v, b = results[variant], results[baseline]
        return {
            "variant": variant,
            "baseline": baseline,
            "variant_bits_per_weight": v["bits_per_weight"],
            "baseline_bits_per_weight": b["bits_per_weight"],
            "variant_relative_l2": v["error_held_out"]["relative_l2"],
            "baseline_relative_l2": b["error_held_out"]["relative_l2"],
            "at_or_below_baseline_rate": v["bits_per_weight"] <= b["bits_per_weight"],
            "beats_baseline_error": (
                v["error_held_out"]["relative_l2"] < b["error_held_out"]["relative_l2"]),
        }

    acceptance = {
        "ac001_vq_dim4_vs_int2": verdict("vq_dim4", "int2"),
        "ac001_additive2_vs_int2": verdict("additive2", "int2"),
        "ac002_additive4_vs_int4": verdict("additive4", "int4"),
    }
    acceptance["ac001_pass"] = any(
        acceptance[k]["at_or_below_baseline_rate"]
        and acceptance[k]["beats_baseline_error"]
        for k in ("ac001_vq_dim4_vs_int2", "ac001_additive2_vs_int2"))
    acceptance["ac002_pass"] = (
        acceptance["ac002_additive4_vs_int4"]["at_or_below_baseline_rate"]
        and acceptance["ac002_additive4_vs_int4"]["beats_baseline_error"])

    report = {
        "feature": "003-rate-distortion",
        "matrix": {"shape": [m, n], "distribution": "gaussian/sqrt(n)",
                   "seed": codec.SEED_MATRIX},
        "splits": {"batch": args.batch,
                   "seeds": {"calibration": codec.SEED_CALIBRATION,
                             "validation": codec.SEED_VALIDATION,
                             "held_out": codec.SEED_HELD_OUT}},
        "codec_params": {"int_group": codec.INT_GROUP,
                         "vq_dim": 4,
                         "codebook_k": codec.CODEBOOK_K,
                         "additive_dim": codec.ADDITIVE_DIM,
                         "additive_stages": [2, 4],
                         "additive_refinement_passes": codec.ADDITIVE_REFINEMENT_PASSES,
                         "codebook_seed": codec.SEED_CODEBOOK,
                         "additive_stage_seeds": "codebook_seed + stage"},
        "environment": {"python": platform.python_version(),
                        "numpy": np.__version__,
                        "platform": platform.platform(),
                        "cpu_count": os.cpu_count()},
        "results": results,
        "acceptance": acceptance,
        "notes": [
            "Synthetic Gaussian weights; no real-model quality claim.",
            "Artifact bytes are actual .hpsi container file sizes; "
            "bits/weight is effective, including codebooks and overhead.",
            "INT baselines re-measured in this run; acceptance judged "
            "against them, not Feature 002 numbers.",
            "Latency warm-cache, same process; compare within this run only.",
            "Codebook kernels decode one m x dim slab per group; no dense W.",
        ],
    }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "feature003.json").write_text(json.dumps(report, indent=2) + "\n")

    lines = [
        "# Feature 003 benchmark results", "",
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
    lines += ["", "## Acceptance (vs same-run INT baselines)", ""]
    for key in ("ac001_vq_dim4_vs_int2", "ac001_additive2_vs_int2",
                "ac002_additive4_vs_int4"):
        v = acceptance[key]
        lines.append(
            f"- {v['variant']} vs {v['baseline']}: "
            f"{v['variant_bits_per_weight']:.3f} vs "
            f"{v['baseline_bits_per_weight']:.3f} bits/weight; rel L2 "
            f"{v['variant_relative_l2']:.4f} vs {v['baseline_relative_l2']:.4f}; "
            f"beats baseline error: {v['beats_baseline_error']}.")
    lines.append(f"- AC-001 pass: {acceptance['ac001_pass']}; "
                 f"AC-002 pass: {acceptance['ac002_pass']}.")
    for name in ("vq_dim4", "additive2", "additive4"):
        e = results[name]
        lines.append(
            f"- {name} kernel: dense W materialized "
            f"{e['dense_weight_bytes_materialized']} bytes; max decoded slab "
            f"{e['max_decoded_slab_bytes']} bytes; peak incremental allocation "
            f"{e['peak_incremental_bytes']} bytes (tracemalloc).")
    lines += ["", "Synthetic weights only; no speedup/compression claim beyond "
              "these measured numbers."]
    (out / "feature003.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
