"""Feature 006 benchmark: per-group scales on VQ dim 4.

Same matrix/seeds/splits/protocol as Feature 003/004/005 (4096x4096,
held-out batch 64, warmup + 7 interleaved trials, alternating order).
Four kernels measured in one interleaved run: unscaled VQ dim 4 lookup
(before), scaled group=128 post-hoc, scaled group=128 normalized, and
INT2 (rate context, re-measured in-run). Secondary: post-hoc group-size
sensitivity at group 256/512 (held-out error + artifact bytes, same
codes/codebook). Writes benchmarks/results/feature006.json and .md with
measured numbers only.
Usage: python3 benchmarks/feature006.py [--size 4096] [--batch 64] [--trials 7]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from feature002 import store_and_reload
from feature004 import interleaved, kernel_stats
from hpsi import codec
from hpsi.writer import TensorInput

DIM = 4
GROUP = codec.SCALE_GROUP


def scaled_tensors(rep):
    return [
        TensorInput("codes", rep.codes.shape, "u8", rep.codes.tobytes()),
        TensorInput("codebook", rep.codebook.shape, "f16",
                    rep.codebook.tobytes()),
        TensorInput("scales", rep.scales.shape, "f16", rep.scales.tobytes()),
    ]


def reload_scaled(payload, rep, m, n):
    return codec.ScaledCodebookRepresentation(
        np.frombuffer(payload["codes"], dtype=np.uint8).reshape(rep.codes.shape),
        np.frombuffer(payload["codebook"], dtype=np.float16).reshape(
            rep.codebook.shape),
        np.frombuffer(payload["scales"], dtype=np.float16).reshape(
            rep.scales.shape),
        (m, n), dim=rep.dim, group=rep.group)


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

    encode_s: dict[str, float] = {}
    artifact_bytes: dict[str, int] = {}
    reps: dict[str, object] = {}

    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)

        # Unscaled VQ dim 4, trained/encoded exactly as in Feature 003
        t0 = time.perf_counter()
        codebook = codec.train_codebook(w, dim=DIM)
        rep = codec.encode_codebook(w, codebook, dim=DIM)
        encode_s["vq_dim4"] = time.perf_counter() - t0
        size, payload = store_and_reload(tmp, "vq_dim4", [
            TensorInput("codes", rep.codes.shape, "u8", rep.codes.tobytes()),
            TensorInput("codebook", rep.codebook.shape, "f16",
                        rep.codebook.tobytes()),
        ])
        artifact_bytes["vq_dim4"] = size
        reps["vq_dim4"] = codec.CodebookRepresentation(
            np.frombuffer(payload["codes"], dtype=np.uint8).reshape(rep.codes.shape),
            np.frombuffer(payload["codebook"], dtype=np.float16).reshape(
                rep.codebook.shape),
            (m, n), dim=DIM)
        del payload, codebook

        # Scaled post-hoc: identical codes/codebook, scales fitted after
        t0 = time.perf_counter()
        scaled = codec.fit_group_scales(w, rep, group=GROUP)
        fit_s = time.perf_counter() - t0
        encode_s["vq_dim4_scaled128_posthoc"] = encode_s["vq_dim4"] + fit_s
        size, payload = store_and_reload(
            tmp, "vq_dim4_scaled128_posthoc", scaled_tensors(scaled))
        artifact_bytes["vq_dim4_scaled128_posthoc"] = size
        reps["vq_dim4_scaled128_posthoc"] = reload_scaled(payload, scaled, m, n)
        del payload, scaled

        # Group-size sensitivity (post-hoc, same codes/codebook)
        sensitivity = {}
        for group in (256, 512):
            if n % group:
                continue
            scaled_g = codec.fit_group_scales(w, rep, group=group)
            size_g, payload_g = store_and_reload(
                tmp, f"vq_dim4_scaled{group}", scaled_tensors(scaled_g))
            rep_g = reload_scaled(payload_g, scaled_g, m, n)
            y_g = codec.scaled_codebook_lookup_kernel(x, rep_g)
            sensitivity[str(group)] = {
                "artifact_bytes": size_g,
                "bits_per_weight": size_g * 8 / (m * n),
                "error_held_out": codec.error_metrics(y_g, y_ref),
            }
            del scaled_g, rep_g, payload_g, y_g
        del rep

        # Scaled normalized: train/encode on RMS-normalized groups
        t0 = time.perf_counter()
        w_norm = codec.normalize_groups(w, group=GROUP)
        codebook_n = codec.train_codebook(w_norm, dim=DIM)
        rep_n = codec.encode_codebook(w_norm, codebook_n, dim=DIM)
        del w_norm, codebook_n
        scaled_n = codec.fit_group_scales(w, rep_n, group=GROUP)
        encode_s["vq_dim4_scaled128_normalized"] = time.perf_counter() - t0
        size, payload = store_and_reload(
            tmp, "vq_dim4_scaled128_normalized", scaled_tensors(scaled_n))
        artifact_bytes["vq_dim4_scaled128_normalized"] = size
        reps["vq_dim4_scaled128_normalized"] = reload_scaled(
            payload, scaled_n, m, n)
        del payload, scaled_n, rep_n

        # INT2 baseline, re-measured in this run
        t0 = time.perf_counter()
        rep_i = codec.quantize_int(w, 2)
        encode_s["int2"] = time.perf_counter() - t0
        size, payload = store_and_reload(tmp, "int2", [
            TensorInput("packed", rep_i.packed.shape, "u8",
                        rep_i.packed.tobytes()),
            TensorInput("scales", rep_i.scales.shape, "f16",
                        rep_i.scales.tobytes()),
        ])
        artifact_bytes["int2"] = size
        reps["int2"] = codec.IntRepresentation(
            2,
            np.frombuffer(payload["packed"], dtype=np.uint8).reshape(
                rep_i.packed.shape),
            np.frombuffer(payload["scales"], dtype=np.float16).reshape(
                rep_i.scales.shape),
            (m, n))
        del payload, rep_i
    del w  # kernels below never need dense W after encoding

    kernels = {
        "vq_dim4": lambda xx, st: codec.codebook_lookup_kernel(
            xx, reps["vq_dim4"], st),
        "vq_dim4_scaled128_posthoc": lambda xx, st:
            codec.scaled_codebook_lookup_kernel(
                xx, reps["vq_dim4_scaled128_posthoc"], st),
        "vq_dim4_scaled128_normalized": lambda xx, st:
            codec.scaled_codebook_lookup_kernel(
                xx, reps["vq_dim4_scaled128_normalized"], st),
        "int2": lambda xx, st: codec.int_kernel(xx, reps["int2"]),
    }
    outputs, latency = interleaved(kernels, x, args.trials)

    results = {}
    for name in kernels:
        entry = {
            "artifact_bytes": artifact_bytes[name],
            "bits_per_weight": artifact_bytes[name] * 8 / (m * n),
            "encode_s": encode_s[name],
            "latency": latency[name],
            "error_held_out": codec.error_metrics(outputs[name], y_ref),
        }
        if name != "int2":
            entry.update(kernel_stats(kernels[name], x))
        results[name] = entry

    unscaled = results["vq_dim4"]
    acceptance = {}
    for name in ("vq_dim4_scaled128_posthoc", "vq_dim4_scaled128_normalized"):
        e = results[name]
        acceptance[name] = {
            "relative_l2": e["error_held_out"]["relative_l2"],
            "unscaled_relative_l2": unscaled["error_held_out"]["relative_l2"],
            "error_reduction_pct": 100.0 * (
                1.0 - e["error_held_out"]["relative_l2"]
                / unscaled["error_held_out"]["relative_l2"]),
            "bits_per_weight": e["bits_per_weight"],
            "unscaled_bits_per_weight": unscaled["bits_per_weight"],
            "extra_bits_per_weight": (e["bits_per_weight"]
                                      - unscaled["bits_per_weight"]),
            "int2_relative_l2": results["int2"]["error_held_out"]["relative_l2"],
            "int2_bits_per_weight": results["int2"]["bits_per_weight"],
            "bits_per_weight_minus_int2": (e["bits_per_weight"]
                                           - results["int2"]["bits_per_weight"]),
            "beats_int2_error": (e["error_held_out"]["relative_l2"]
                                 < results["int2"]["error_held_out"]["relative_l2"]),
            "latency_median_ms": e["latency"]["median_ms"],
            "unscaled_latency_median_ms": unscaled["latency"]["median_ms"],
            "latency_ratio_vs_unscaled": (e["latency"]["median_ms"]
                                          / unscaled["latency"]["median_ms"]),
        }
    acceptance["ac001_pass"] = any(
        acceptance[k]["relative_l2"] < acceptance[k]["unscaled_relative_l2"]
        for k in ("vq_dim4_scaled128_posthoc", "vq_dim4_scaled128_normalized"))
    acceptance["ac003_pass"] = all(
        acceptance[k]["latency_ratio_vs_unscaled"] <= 1.25
        for k in ("vq_dim4_scaled128_posthoc", "vq_dim4_scaled128_normalized"))
    acceptance["scale_fit_s_posthoc"] = fit_s

    report = {
        "feature": "006-group-scales-vq",
        "matrix": {"shape": [m, n], "distribution": "gaussian/sqrt(n)",
                   "seed": codec.SEED_MATRIX},
        "splits": {"batch": args.batch,
                   "seeds": {"calibration": codec.SEED_CALIBRATION,
                             "validation": codec.SEED_VALIDATION,
                             "held_out": codec.SEED_HELD_OUT}},
        "codec_params": {"vq_dim": DIM, "codebook_k": codec.CODEBOOK_K,
                         "scale_group": GROUP, "scale_dtype": "float16",
                         "scale_fit": "least squares per (row, group)",
                         "normalized_variant": "train/encode on per-group "
                                               "RMS-normalized matrix, then "
                                               "least-squares scales",
                         "int_group": codec.INT_GROUP,
                         "codebook_seed": codec.SEED_CODEBOOK},
        "environment": {"python": platform.python_version(),
                        "numpy": np.__version__,
                        "platform": platform.platform(),
                        "cpu_count": os.cpu_count()},
        "protocol": "warmup + interleaved trials, alternating order; "
                    "same matrix/splits as Feature 003",
        "results": results,
        "group_sensitivity_posthoc": sensitivity,
        "acceptance": acceptance,
        "notes": [
            "Synthetic Gaussian weights; per-group magnitude variation is "
            "small on i.i.d. data, so this does not measure the value of "
            "scales on real tensors. No real-model quality claim.",
            "Artifact bytes are actual .hpsi container sizes including "
            "codes, codebook and scales; bits/weight is effective.",
            "Scaled kernel applies each scale once per scale group via "
            "grouped accumulation; codes transpose cost is inside the "
            "measured kernel.",
            "Latency warm-cache, same process, interleaved; compare "
            "within this run only.",
        ],
    }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "feature006.json").write_text(json.dumps(report, indent=2) + "\n")

    lines = [
        "# Feature 006 benchmark results", "",
        f"Matrix {m}x{n} Gaussian/sqrt(n), seed {codec.SEED_MATRIX}; "
        f"batch {args.batch}; held-out seed {codec.SEED_HELD_OUT}; "
        f"Python {report['environment']['python']}, NumPy {np.__version__}, "
        f"{report['environment']['platform']}, CPUs {os.cpu_count()}.", "",
        "VQ dim 4 unscaled vs per-group scales (group 128, post-hoc and "
        "normalized) vs INT2, interleaved warmup + "
        f"{args.trials} trials, alternating order.", "",
        "| Representation | Artifact bytes | Bits/weight | Median ms | "
        "p95 ms | Min ms | Held-out rel L2 | Cosine | Encode s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, e in results.items():
        lines.append(
            f"| {name} | {e['artifact_bytes']} | {e['bits_per_weight']:.3f} | "
            f"{e['latency']['median_ms']:.2f} | {e['latency']['p95_ms']:.2f} | "
            f"{e['latency']['min_ms']:.2f} | "
            f"{e['error_held_out']['relative_l2']:.4f} | "
            f"{e['error_held_out']['cosine']:.5f} | {e['encode_s']:.2f} |")
    for name in ("vq_dim4_scaled128_posthoc", "vq_dim4_scaled128_normalized"):
        a = acceptance[name]
        lines += [
            "",
            f"- {name}: rel L2 {a['relative_l2']:.4f} vs unscaled "
            f"{a['unscaled_relative_l2']:.4f} "
            f"({a['error_reduction_pct']:.2f}% lower) for "
            f"+{a['extra_bits_per_weight']:.3f} bits/weight; vs INT2 "
            f"{a['int2_relative_l2']:.4f} at "
            f"{a['bits_per_weight_minus_int2']:+.3f} bits/weight relative "
            f"to INT2; beats INT2 error: {a['beats_int2_error']}; latency "
            f"ratio vs unscaled lookup: "
            f"{a['latency_ratio_vs_unscaled']:.2f}x.",
        ]
    lines.append(f"- AC-001 pass: {acceptance['ac001_pass']}; "
                 f"AC-003 pass (latency ratio <= 1.25x): "
                 f"{acceptance['ac003_pass']}; post-hoc scale fit "
                 f"{fit_s:.2f} s.")
    for name in ("vq_dim4", "vq_dim4_scaled128_posthoc",
                 "vq_dim4_scaled128_normalized"):
        e = results[name]
        lines.append(
            f"- {name} kernel: dense W materialized "
            f"{e['dense_weight_bytes_materialized']} bytes; max decoded "
            f"slab {e['max_decoded_slab_bytes']} bytes; max lookup table "
            f"{e['max_lookup_table_bytes']} bytes; peak incremental "
            f"allocation {e['peak_incremental_bytes']} bytes (tracemalloc).")
    if sensitivity:
        lines += ["", "Post-hoc group-size sensitivity (same codes/codebook):",
                  "", "| Group | Artifact bytes | Bits/weight | Held-out rel L2 |",
                  "|---:|---:|---:|---:|"]
        for group, e in sensitivity.items():
            lines.append(
                f"| {group} | {e['artifact_bytes']} | "
                f"{e['bits_per_weight']:.3f} | "
                f"{e['error_held_out']['relative_l2']:.4f} |")
    lines += ["", "Synthetic weights only; no speedup/compression claim "
              "beyond these measured numbers. Scales' value on real "
              "tensors is unmeasured."]
    (out / "feature006.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
