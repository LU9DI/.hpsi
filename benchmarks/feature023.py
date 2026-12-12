"""Feature 023 benchmark: code-usage entropy diagnostic.

Measures, on greedy k-means++-init training (019) plus beam
encoding (011) at 2 and 4 stages,
how much of the fixed log2(K) bits/code rate the empirical code
distribution wastes per stage, and how many centers are dead. The
entropy floor reported is for independent per-stage entropy coding:
it ignores cross-stage correlation, codebook/index overhead and
random-access cost, so it diagnoses wasted rate without promising
a format (entropy coding would change format and kernel access;
that needs its own spec and a real tensor).

Synthetic protocol check only: Gaussian i.i.d. weights are not a
real tensor, and no real-model claim is made (D-15 G0 fixture
remains unavailable). Reports refuse to overwrite existing
evidence (B-08 helpers); a 4096 run is possible via --size but was
not run for the recorded report (encoder cost).

Usage: python3 benchmarks/feature023.py [--size 512] [--batch 64]
       [--trials 7] [--out-dir DIR] [--force-overwrite]
"""

from __future__ import annotations

import json
import platform
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from feature002 import (
    parse_benchmark_args,
    prepare_out_dir,
    store_and_reload,
    timed,
    write_report_file,
)
from hpsi import codec
from hpsi.writer import TensorInput

SEED = 7
SAMPLE_SIZE = 16384
ITERATIONS = 10
BEAM_WIDTH = 8


def _variant(tmp: Path, name: str, stages: int, w, x, y_ref,
             trials: int) -> dict:
    t0 = time.perf_counter()
    codebooks = codec.train_additive_codebooks(
        w, stages=stages, sample_size=SAMPLE_SIZE,
        iterations=ITERATIONS, init="kmeans++")
    rep = codec.encode_additive_beam(
        w, codebooks, beam_width=BEAM_WIDTH)
    encode_s = time.perf_counter() - t0
    size, _ = store_and_reload(tmp, name, [
        TensorInput("codes", rep.codes.shape, "u8", rep.codes.tobytes()),
        TensorInput("codebooks", rep.codebooks.shape, "f16",
                    rep.codebooks.tobytes()),
    ])
    y, latency = timed(lambda: codec.additive_lookup_kernel(x, rep), trials)
    return {
        "encode_s": encode_s,
        "artifact_bytes": size,
        "bits_per_weight": size * 8 / (w.shape[0] * w.shape[1]),
        "codes_bytes": int(rep.codes.nbytes),
        "codebooks_bytes": int(rep.codebooks.nbytes),
        "weight_mse": float(
            ((codec.decode_additive_reference(rep) - w) ** 2).mean()),
        "error_held_out": codec.error_metrics(y, y_ref),
        "latency": latency,
        "code_usage": codec.code_usage_stats(rep),
    }


def main() -> int:
    args = parse_benchmark_args(size_multiple=8)
    out = prepare_out_dir(args, ("feature023.json", "feature023.md"))
    m = n = args.size

    w = codec.generate_matrix(m, n, seed=SEED)
    x = codec.input_splits(args.batch, n)["held_out"]
    y_ref = x @ w.T

    variants = {}
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        for stages in (2, 4):
            variants[f"additive{stages}"] = _variant(
                tmp, f"additive{stages}", stages, w, x, y_ref,
                args.trials)

    report = {
        "feature": "023 code-usage entropy diagnostic",
        "size": args.size,
        "batch": args.batch,
        "trials": args.trials,
        "config": {
            "matrix_seed": SEED,
            "train_sample_size": SAMPLE_SIZE,
            "train_iterations": ITERATIONS,
            "beam_width": BEAM_WIDTH,
            "init": "kmeans++",
            "pipeline": "greedy train + beam encode (no pair "
                        "refinement, no multi-restart)",
            "dim": codec.ADDITIVE_DIM,
            "k": codec.CODEBOOK_K,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "disclosure": (
            "Synthetic Gaussian i.i.d. weights (seed 7) and held-out "
            "synthetic inputs; synthetic weights are not a real "
            "tensor and this is not a real-model claim (D-15 G0 "
            "fixture unavailable). The entropy floor is for "
            "independent per-stage entropy coding and ignores "
            "cross-stage correlation, codebook/index overhead and "
            "random-access cost; it is a wasted-rate diagnostic, "
            "not a format proposal. Encode seconds are cumulative "
            "encoder time including codebook training, single run "
            "on a shared VM (noisy; read as order of magnitude)."
        ),
        "variants": variants,
    }
    write_report_file(out, "feature023.json",
                      json.dumps(report, indent=2, sort_keys=True) + "\n")
    lines = [
        "# Feature 023 — code-usage entropy diagnostic",
        "",
        f"Size {args.size}x{args.size}, batch {args.batch}, "
        f"beam {BEAM_WIDTH}, greedy train + beam encode, "
        f"train sample {SAMPLE_SIZE} x {ITERATIONS} iterations, "
        f"k-means++ init, seed {SEED}.",
        "",
        report["disclosure"],
        "",
        "| Variant | Stage | Entropy bits/code | Waste bits/code | "
        "Dead centers | Perplexity |",
        "|---|---|---|---|---|---|",
    ]
    for name, v in variants.items():
        for i, s in enumerate(v["code_usage"]["stages"]):
            lines.append(
                f"| {name} | {i} | {s['entropy_bits_per_code']:.4f} | "
                f"{s['waste_bits_per_code']:.4f} | {s['dead_centers']} | "
                f"{s['perplexity']:.1f} |")
    lines += [
        "",
        "| Variant | Encode s | Bits/weight (artifact) | Fixed "
        "bits/weight (codes) | Entropy floor bits/weight | Waste "
        "bits/weight | Weight MSE | Held-out rel. L2 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, v in variants.items():
        u = v["code_usage"]
        lines.append(
            f"| {name} | {v['encode_s']:.2f} | "
            f"{v['bits_per_weight']:.3f} | "
            f"{u['fixed_bits_per_weight']:.3f} | "
            f"{u['entropy_floor_bits_per_weight']:.3f} | "
            f"{u['waste_bits_per_weight']:.3f} | "
            f"{v['weight_mse']:.4e} | "
            f"{v['error_held_out']['relative_l2']:.5f} |")
    write_report_file(out, "feature023.md", "\n".join(lines) + "\n")
    print(f"wrote {out / 'feature023.json'} and {out / 'feature023.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
