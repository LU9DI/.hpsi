"""Feature 018 benchmark: pair-joint (pair <-> center refit), 1-2 stages.

Compares, at equal rate and on identical synthetic data, the encoder
ladder beam+pair (011+013; beam alone at 1 stage, where no pair
exists), the best existing composition beam-joint (012) + pair, that
composition plus joint refinement (008, the older center-refit
alternative), and plus pair-joint refinement (Feature 018, 1 and 2
passes). 1 and 2 stages (triple-joint, Feature 016, covers >= 3).
Encode seconds are cumulative encoder time from the weight matrix
(training included), so the encoder cost of each pipeline is read
next to its error, never isolated. Kernel latency is the additive
lookup kernel (005) on held-out inputs; the representation, rate
and kernel are identical across variants within a stage count.

Synthetic protocol check only: Gaussian i.i.d. weights are not a
real tensor, and no real-model claim is made (D-15 G0 fixture remains
unavailable). Reports refuse to overwrite existing evidence (B-08
helpers); a 4096 run is possible via --size but was not run for the
recorded report (encoder cost).

Usage: python3 benchmarks/feature018.py [--size 512] [--batch 64]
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
BEAM_JOINT_PASSES = 2
PAIR_PASSES = 1
PAIR_SHORTLIST = 16
JOINT008_PASSES = 3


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


def _pair(w, rep):
    if rep.stages < 2:
        return rep
    return codec.refine_additive_pairs(
        w, rep, passes=PAIR_PASSES, shortlist=PAIR_SHORTLIST)


def _ladder(tmp: Path, w, x, y_ref, stages: int, trials: int) -> dict:
    prefix = f"additive{stages}"
    variants = {}

    t0 = time.perf_counter()
    codebooks = codec.train_additive_codebooks(
        w, stages=stages, sample_size=SAMPLE_SIZE, iterations=ITERATIONS)
    beam = codec.encode_additive_beam(w, codebooks, beam_width=BEAM_WIDTH)
    beam_pair = _pair(w, beam)
    beam_pair_s = time.perf_counter() - t0
    variants[f"{prefix}_beam_pair"] = _variant(
        tmp, f"{prefix}_beam_pair", beam_pair, x, y_ref, w, trials,
        beam_pair_s)
    del beam_pair

    t0 = time.perf_counter()
    joint = codec.refine_additive_beam_joint(
        w, beam, passes=BEAM_JOINT_PASSES, beam_width=BEAM_WIDTH)
    best = _pair(w, joint)
    # Cumulative from training, upper bound: beam_pair_s already
    # includes training + beam + pair and the joint branch reuses
    # training + beam, so adding the branch time double-counts one
    # pair pass (same disclosure as Feature 016).
    best_s = beam_pair_s + (time.perf_counter() - t0)
    variants[f"{prefix}_beam_joint_pair"] = _variant(
        tmp, f"{prefix}_beam_joint_pair", best, x, y_ref, w, trials,
        best_s)
    del joint

    t0 = time.perf_counter()
    joint008 = codec.refine_additive_joint(
        w, best, passes=JOINT008_PASSES)
    variants[f"{prefix}_beam_joint_pair_joint008"] = _variant(
        tmp, f"{prefix}_beam_joint_pair_joint008", joint008, x, y_ref,
        w, trials, best_s + time.perf_counter() - t0)
    del joint008

    for passes in (1, 2):
        t0 = time.perf_counter()
        refined = codec.refine_additive_pair_joint(
            w, best, passes=passes, shortlist=PAIR_SHORTLIST)
        variants[f"{prefix}_beam_joint_pair_pair_joint{passes}"] = \
            _variant(
                tmp, f"{prefix}_beam_joint_pair_pair_joint{passes}",
                refined, x, y_ref, w, trials,
                best_s + time.perf_counter() - t0)
        del refined
    return variants


def main() -> int:
    args = parse_benchmark_args(size_multiple=8)
    out = prepare_out_dir(args, ("feature018.json", "feature018.md"))
    m = n = args.size

    w = codec.generate_matrix(m, n, seed=SEED)
    x = codec.input_splits(args.batch, n)["held_out"]
    y_ref = x @ w.T

    variants = {}
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        variants.update(_ladder(tmp, w, x, y_ref, 1, args.trials))
        variants.update(_ladder(tmp, w, x, y_ref, 2, args.trials))

    report = {
        "feature": "017 pair-joint additive refinement",
        "size": args.size,
        "batch": args.batch,
        "trials": args.trials,
        "config": {
            "matrix_seed": SEED,
            "train_sample_size": SAMPLE_SIZE,
            "train_iterations": ITERATIONS,
            "beam_width": BEAM_WIDTH,
            "beam_joint_passes": BEAM_JOINT_PASSES,
            "pair_passes": PAIR_PASSES,
            "pair_shortlist": PAIR_SHORTLIST,
            "joint008_passes": JOINT008_PASSES,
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
            "a shared VM (noisy; read as order of magnitude); the "
            "beam-joint branch time double-counts one pair pass "
            "(upper bound, see script). Codes stored in transposed "
            "layout by the representation (transpose paid at "
            "construction, outside kernel timing)."
        ),
        "variants": variants,
    }
    write_report_file(out, "feature018.json",
                      json.dumps(report, indent=2, sort_keys=True) + "\n")
    lines = [
        "# Feature 018 — pair-joint additive refinement",
        "",
        f"Size {args.size}x{args.size}, batch {args.batch}, "
        f"beam {BEAM_WIDTH}, beam-joint passes {BEAM_JOINT_PASSES}, "
        f"pair passes {PAIR_PASSES}, pair shortlist {PAIR_SHORTLIST}, "
        f"joint008 passes {JOINT008_PASSES}, "
        f"train sample {SAMPLE_SIZE} x {ITERATIONS} iterations, "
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
    write_report_file(out, "feature018.md", "\n".join(lines) + "\n")
    print(f"wrote {out / 'feature018.json'} and {out / 'feature018.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
