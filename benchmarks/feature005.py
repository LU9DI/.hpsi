"""Feature 005 benchmark: lookup acceleration for the additive kernel.

Same matrix/seeds/splits/protocol as Feature 003/004 (4096x4096,
held-out batch 64, warmup + 7 trials). For each additive variant
(2 and 4 stages, dim 8, K=256, encoded exactly as in Feature 003) the
slab kernel (before) and the lookup kernel (after) run on the identical
representation, interleaved with alternating order per round so machine
drift hits both. Secondary: batch sensitivity at batch 1/8/64
(3 trials each, interleaved).
Writes benchmarks/results/feature005.json and .md with measured numbers.
Usage: python3 benchmarks/feature005.py [--size 4096] [--batch 64] [--trials 7]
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


def measure_variant(rep, x, y_ref, n, trials):
    kernels = {
        "slab": lambda xx, st: codec.additive_kernel(xx, rep, st),
        "lookup": lambda xx, st: codec.additive_lookup_kernel(xx, rep, st),
    }
    outputs, latency = interleaved(kernels, x, trials)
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

    return {
        "results": results,
        "lookup_vs_slab": {
            "max_abs_diff": max_abs_diff,
            "speedup_median": speedup,
            "lookup_faster": bool(speedup > 1.0),
        },
        "batch_sensitivity": batch_sensitivity,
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

    variants = {}
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        for stages in (2, 4):
            # Additive variant, trained/encoded exactly as in Feature 003
            t0 = time.perf_counter()
            codebooks = codec.train_additive_codebooks(w, stages=stages)
            rep = codec.encode_additive(w, codebooks)
            encode_s = time.perf_counter() - t0
            del codebooks
            size, payload = store_and_reload(tmp, f"additive{stages}", [
                TensorInput("codes", rep.codes.shape, "u8",
                            rep.codes.tobytes()),
                TensorInput("codebooks", rep.codebooks.shape, "f16",
                            rep.codebooks.tobytes()),
            ])
            rep = codec.AdditiveRepresentation(
                np.frombuffer(payload["codes"], dtype=np.uint8).reshape(
                    rep.codes.shape),
                np.frombuffer(payload["codebooks"], dtype=np.float16).reshape(
                    rep.codebooks.shape),
                (m, n))
            del payload
            variant = measure_variant(rep, x, y_ref, n, args.trials)
            variant.update({
                "stages": stages,
                "artifact_bytes": size,
                "bits_per_weight": size * 8 / (m * n),
                "encode_s": encode_s,
            })
            variants[f"additive{stages}"] = variant
            del rep
    del w

    report = {
        "feature": "005-additive-lookup",
        "matrix": {"shape": [m, n], "distribution": "gaussian/sqrt(n)",
                   "seed": codec.SEED_MATRIX},
        "splits": {"batch": args.batch,
                   "seeds": {"calibration": codec.SEED_CALIBRATION,
                             "validation": codec.SEED_VALIDATION,
                             "held_out": codec.SEED_HELD_OUT}},
        "codec_params": {"additive_dim": codec.ADDITIVE_DIM,
                         "additive_stages": [2, 4],
                         "additive_refinement_passes":
                             codec.ADDITIVE_REFINEMENT_PASSES,
                         "codebook_k": codec.CODEBOOK_K,
                         "codebook_seed": codec.SEED_CODEBOOK,
                         "additive_stage_seeds": "codebook_seed + stage"},
        "environment": {"python": platform.python_version(),
                        "numpy": np.__version__,
                        "platform": platform.platform(),
                        "cpu_count": os.cpu_count()},
        "protocol": "warmup + interleaved trials, alternating order; "
                    "same matrix/splits as Feature 003",
        "variants": variants,
        "notes": [
            "Synthetic Gaussian weights; no real-model quality claim.",
            "Identical additive artifacts as Feature 003; only the kernel "
            "changes. Artifact bytes are the actual .hpsi container size.",
            "Lookup table is K x batch partial products per stage, rebuilt "
            "per group from runtime inputs; codes transpose cost is inside "
            "the measured kernel.",
            "Latency warm-cache, same process, interleaved; compare "
            "within this run only.",
        ],
    }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "feature005.json").write_text(json.dumps(report, indent=2) + "\n")

    lines = [
        "# Feature 005 benchmark results", "",
        f"Matrix {m}x{n} Gaussian/sqrt(n), seed {codec.SEED_MATRIX}; "
        f"batch {args.batch}; held-out seed {codec.SEED_HELD_OUT}; "
        f"Python {report['environment']['python']}, NumPy {np.__version__}, "
        f"{report['environment']['platform']}, CPUs {os.cpu_count()}.", "",
        "Additive dim 8 slab (before) vs lookup (after) per variant, "
        f"interleaved warmup + {args.trials} trials, alternating order.", "",
        "| Variant | Kernel | Artifact bytes | Bits/weight | Median ms | "
        "p95 ms | Min ms | Held-out rel L2 | Cosine | Encode s |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for vname, variant in variants.items():
        for name in ("slab", "lookup"):
            e = variant["results"][name]
            lines.append(
                f"| {vname} | {name} | {variant['artifact_bytes']} | "
                f"{variant['bits_per_weight']:.3f} | "
                f"{e['latency']['median_ms']:.2f} | "
                f"{e['latency']['p95_ms']:.2f} | "
                f"{e['latency']['min_ms']:.2f} | "
                f"{e['error_held_out']['relative_l2']:.4f} | "
                f"{e['error_held_out']['cosine']:.5f} | "
                f"{variant['encode_s']:.2f} |")
    for vname, variant in variants.items():
        verdict = variant["lookup_vs_slab"]
        lines += [
            "",
            f"- {vname} speedup (median slab / median lookup): "
            f"{verdict['speedup_median']:.2f}x; lookup faster: "
            f"{verdict['lookup_faster']}.",
            f"- {vname} lookup vs slab max abs output diff: "
            f"{verdict['max_abs_diff']:.3e}.",
        ]
        for name in ("slab", "lookup"):
            e = variant["results"][name]
            lines.append(
                f"- {vname} {name} kernel: dense W materialized "
                f"{e['dense_weight_bytes_materialized']} bytes; max decoded "
                f"slab {e['max_decoded_slab_bytes']} bytes; max lookup table "
                f"{e['max_lookup_table_bytes']} bytes; peak incremental "
                f"allocation {e['peak_incremental_bytes']} bytes "
                f"(tracemalloc).")
        lines += ["", f"{vname} batch sensitivity (median ms, 3 interleaved "
                  "trials):", "",
                  "| Batch | Slab | Lookup | Speedup |",
                  "|---:|---:|---:|---:|"]
        for batch, e in variant["batch_sensitivity"].items():
            lines.append(
                f"| {batch} | {e['slab']['median_ms']:.2f} | "
                f"{e['lookup']['median_ms']:.2f} | "
                f"{e['speedup_median']:.2f}x |")
    lines += ["", "Synthetic weights only; no speedup/compression claim "
              "beyond these measured numbers."]
    (out / "feature005.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
