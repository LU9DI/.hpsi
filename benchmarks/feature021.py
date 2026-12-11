"""Feature 021 benchmark: mixed init per restart in multi-restart.

Compares, at equal rate and on identical synthetic data, the guarded
multi-restart pipeline (Feature 014: greedy restarts -> beam encode
-> pair refinement on baseline and finalist) with a single init for
every restart (Forgy, or k-means++ from Features 019+020) against
init="mixed" alternating Forgy/k-means++ per restart, at the same
restart count and with half the restarts. 2 and 4 stages.
Encode seconds are
cumulative encoder time from the weight matrix (training included),
so the encoder cost of each pipeline is read next to its error,
never isolated. Kernel latency is the additive lookup kernel (005)
on held-out inputs; the representation, rate and kernel are
identical across variants within a stage count.

Synthetic protocol check only: Gaussian i.i.d. weights are not a
real tensor, and no real-model claim is made (D-15 G0 fixture remains
unavailable). Reports refuse to overwrite existing evidence (B-08
helpers); a 4096 run is possible via --size but was not run for the
recorded report (encoder cost).

Usage: python3 benchmarks/feature021.py [--size 512] [--batch 64]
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
PAIR_PASSES = 1
PAIR_SHORTLIST = 16
RESTARTS = 4


def _variant(tmp: Path, name: str, rep, x, y_ref, w,
             trials: int, encode_s: float) -> dict:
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
    }


def _ladder(tmp: Path, w, x, y_ref, stages: int, trials: int) -> dict:
    prefix = f"additive{stages}"
    variants = {}
    for name, init, restarts in (
            ("multirestart4_forgy", "forgy", RESTARTS),
            ("multirestart4_kmeanspp", "kmeans++", RESTARTS),
            ("multirestart4_mixed", "mixed", RESTARTS),
            ("multirestart2_mixed", "mixed", RESTARTS // 2)):
        t0 = time.perf_counter()
        rep = codec.train_additive_multirestart(
            w, stages=stages, sample_size=SAMPLE_SIZE,
            iterations=ITERATIONS, restarts=restarts,
            beam_width=BEAM_WIDTH, pair_passes=PAIR_PASSES,
            pair_shortlist=PAIR_SHORTLIST, init=init)
        variants[f"{prefix}_{name}"] = _variant(
            tmp, f"{prefix}_{name}", rep, x, y_ref, w, trials,
            time.perf_counter() - t0)
        del rep
    return variants

def main() -> int:
    args = parse_benchmark_args(size_multiple=8)
    out = prepare_out_dir(args, ("feature021.json", "feature021.md"))
    m = n = args.size

    w = codec.generate_matrix(m, n, seed=SEED)
    x = codec.input_splits(args.batch, n)["held_out"]
    y_ref = x @ w.T

    variants = {}
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        variants.update(_ladder(tmp, w, x, y_ref, 2, args.trials))
        variants.update(_ladder(tmp, w, x, y_ref, 4, args.trials))

    report = {
        "feature": "021 mixed init per restart in multi-restart",
        "size": args.size,
        "batch": args.batch,
        "trials": args.trials,
        "config": {
            "matrix_seed": SEED,
            "train_sample_size": SAMPLE_SIZE,
            "train_iterations": ITERATIONS,
            "beam_width": BEAM_WIDTH,
            "pair_passes": PAIR_PASSES,
            "pair_shortlist": PAIR_SHORTLIST,
            "restarts": RESTARTS,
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
            "fixture unavailable). Encode seconds are cumulative "
            "encoder time including codebook training, single run on "
            "a shared VM (noisy; read as order of magnitude). Codes "
            "stored in transposed layout by the representation "
            "(transpose paid at construction, outside kernel timing)."
        ),
        "variants": variants,
    }
    write_report_file(out, "feature021.json",
                      json.dumps(report, indent=2, sort_keys=True) + "\n")
    lines = [
        "# Feature 021 — mixed init per restart in multi-restart training",
        "",
        f"Size {args.size}x{args.size}, batch {args.batch}, "
        f"beam {BEAM_WIDTH}, pair passes {PAIR_PASSES}, "
        f"pair shortlist {PAIR_SHORTLIST}, "
        f"train sample {SAMPLE_SIZE} x {ITERATIONS} iterations, "
        f"restarts {RESTARTS} (half = {RESTARTS // 2}), "
        f"seed {SEED}.",
        "",
        report["disclosure"],
        "",
        "| Variant | Encode s (cumulative) | Bits/weight | Weight MSE | "
        "Held-out rel. L2 | Kernel median ms |",
        "|---|---|---|---|---|---|",
    ]
    for name, v in variants.items():
        lines.append(
            f"| {name} | {v['encode_s']:.2f} | "
            f"{v['bits_per_weight']:.3f} | {v['weight_mse']:.4e} | "
            f"{v['error_held_out']['relative_l2']:.5f} | "
            f"{v['latency']['median_ms']:.3f} |")
    write_report_file(out, "feature021.md", "\n".join(lines) + "\n")
    print(f"wrote {out / 'feature021.json'} and {out / 'feature021.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
