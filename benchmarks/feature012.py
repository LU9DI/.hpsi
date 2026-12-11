"""Feature 012 benchmark: beam-aware joint additive training.

Compares, at equal rate and on identical synthetic data, the additive
encoder pipelines that Features 003/008/011 left uncomposed:
- greedy residual training + greedy encode (003);
- jointly refined centers+codes (008);
- beam-search encode over the greedy codebooks (011);
- joint refinement followed by beam over the joint codebooks
  (008 -> 011, the best composition available before 012);
- beam-joint alternation (012): beam codes -> centroid refit for
  those codes -> beam re-encode, distortion-guarded.

2 stages for the full ladder, 4 stages for greedy/beam/beam-joint.
Encode seconds are cumulative encoder time from the weight matrix
(training included), so the encoder cost of each pipeline is read
next to its error, never isolated. Kernel latency is the additive
lookup kernel (005) on held-out inputs; the representation, rate and
kernel are identical across variants within a stage count.

Synthetic protocol check only: Gaussian i.i.d. weights are not a
real tensor, and no real-model claim is made (D-15 G0 fixture remains
unavailable). Reports refuse to overwrite existing evidence (B-08
helpers); a 4096 run is possible via --size but was not run for the
recorded report (encoder cost).

Usage: python3 benchmarks/feature012.py [--size 512] [--batch 64]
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
JOINT_PASSES = 3
BEAM_JOINT_PASSES = 2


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


def _ladder(tmp: Path, w, x, y_ref, stages: int, trials: int,
            full: bool) -> dict:
    prefix = f"additive{stages}"
    variants = {}

    t0 = time.perf_counter()
    codebooks = codec.train_additive_codebooks(
        w, stages=stages, sample_size=SAMPLE_SIZE, iterations=ITERATIONS)
    train_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    greedy = codec.encode_additive(w, codebooks)
    greedy_s = train_s + (time.perf_counter() - t0)
    variants[f"{prefix}_greedy"] = _variant(
        tmp, f"{prefix}_greedy", greedy, x, y_ref, w, trials, greedy_s)

    if full:
        t0 = time.perf_counter()
        joint = codec.refine_additive_joint(w, greedy, passes=JOINT_PASSES)
        joint_s = greedy_s + (time.perf_counter() - t0)
        variants[f"{prefix}_joint"] = _variant(
            tmp, f"{prefix}_joint", joint, x, y_ref, w, trials, joint_s)

    t0 = time.perf_counter()
    beam = codec.encode_additive_beam(w, codebooks, beam_width=BEAM_WIDTH)
    beam_s = train_s + (time.perf_counter() - t0)
    variants[f"{prefix}_beam"] = _variant(
        tmp, f"{prefix}_beam", beam, x, y_ref, w, trials, beam_s)

    if full:
        t0 = time.perf_counter()
        joint_beam = codec.encode_additive_beam(
            w, joint.codebooks, beam_width=BEAM_WIDTH)
        joint_beam_s = joint_s + (time.perf_counter() - t0)
        variants[f"{prefix}_joint_then_beam"] = _variant(
            tmp, f"{prefix}_joint_then_beam", joint_beam, x, y_ref, w,
            trials, joint_beam_s)
        del joint, joint_beam

    t0 = time.perf_counter()
    beam_joint = codec.refine_additive_beam_joint(
        w, greedy, passes=BEAM_JOINT_PASSES, beam_width=BEAM_WIDTH)
    beam_joint_s = greedy_s + (time.perf_counter() - t0)
    variants[f"{prefix}_beam_joint"] = _variant(
        tmp, f"{prefix}_beam_joint", beam_joint, x, y_ref, w, trials,
        beam_joint_s)
    return variants


def main() -> int:
    args = parse_benchmark_args(size_multiple=8)
    out = prepare_out_dir(args, ("feature012.json", "feature012.md"))
    m = n = args.size

    w = codec.generate_matrix(m, n, seed=SEED)
    x = codec.input_splits(args.batch, n)["held_out"]
    y_ref = x @ w.T

    variants = {}
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        variants.update(_ladder(tmp, w, x, y_ref, 2, args.trials, full=True))
        variants.update(_ladder(tmp, w, x, y_ref, 4, args.trials, full=False))

    report = {
        "feature": "012 beam-aware joint additive training",
        "size": args.size,
        "batch": args.batch,
        "trials": args.trials,
        "config": {
            "matrix_seed": SEED,
            "train_sample_size": SAMPLE_SIZE,
            "train_iterations": ITERATIONS,
            "beam_width": BEAM_WIDTH,
            "joint_passes": JOINT_PASSES,
            "beam_joint_passes": BEAM_JOINT_PASSES,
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
    write_report_file(out, "feature012.json",
                      json.dumps(report, indent=2, sort_keys=True) + "\n")
    lines = [
        "# Feature 012 — beam-aware joint additive training",
        "",
        f"Size {args.size}x{args.size}, batch {args.batch}, "
        f"beam {BEAM_WIDTH}, joint passes {JOINT_PASSES}, "
        f"beam-joint passes {BEAM_JOINT_PASSES}, train "
        f"sample {SAMPLE_SIZE} x {ITERATIONS} iterations, seed {SEED}.",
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
    write_report_file(out, "feature012.md", "\n".join(lines) + "\n")
    print(f"wrote {out / 'feature012.json'} and {out / 'feature012.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
