"""Feature 026 benchmark: adjacent-stage joint code entropy.

Extends the Feature 023 marginal diagnostic with the item its
converge left open: how much cross-stage correlation exists between
adjacent additive code streams, i.e. how much extra rate joint
entropy coding could in principle recover beyond the independent
per-stage floor. Plug-in MI is biased upward when samples are
scarce against the K^2 joint bins, so the report carries the
Miller-Madow correction (codec) and a deterministic shuffle
baseline (permuted next-stage codes: same marginals, no pairing)
as an empirical bias check.

Synthetic protocol check only, at 1024x1024 (4x the codes per
stage of Feature 023, to reduce estimator bias): Gaussian i.i.d.
weights are not a real tensor and no real-model claim is made
(D-15 G0 remains not approved). Diagnostic only: no format, rate
or kernel change, and joint entropy coding would still need its
own spec (context model, random access, overhead).

Usage: python3 benchmarks/feature026.py [--size 1024] [--batch 64]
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


def _plugin_mi(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """Plug-in MI (bits) of two aligned code streams (bias check)."""
    def entropy(counts: np.ndarray) -> float:
        used = counts[counts > 0].astype(np.float64)
        probs = used / used.sum()
        return float(-(probs * np.log2(probs)).sum())

    joint = np.bincount(a * k + b, minlength=k * k).astype(np.float64)
    return (entropy(np.bincount(a, minlength=k).astype(np.float64))
            + entropy(np.bincount(b, minlength=k).astype(np.float64))
            - entropy(joint))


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
    joint = codec.joint_code_usage_stats(rep)
    k = int(rep.codebooks.shape[1])
    rng = np.random.default_rng(SEED)
    for pair in joint["pairs"]:
        s = pair["stages"][0]
        a = rep.codes[s].ravel().astype(np.int64)
        b = rep.codes[s + 1].ravel().astype(np.int64)
        pair["shuffle_mi_bits_per_code"] = _plugin_mi(
            a, rng.permutation(b), k)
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
        "joint_code_usage": joint,
    }


def main() -> int:
    args = parse_benchmark_args(size_multiple=8)
    out = prepare_out_dir(args, ("feature026.json", "feature026.md"))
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
        "feature": "026 adjacent-stage joint code entropy diagnostic",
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
            "shuffle_seed": SEED,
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
            "remains not approved). Plug-in mutual information is "
            "biased upward when samples are scarce against the K^2 "
            "joint bins; Miller-Madow-corrected MI and a shuffled "
            "baseline (same marginals, destroyed pairing) are "
            "reported alongside. The chain floor covers adjacent "
            "dependence only and ignores codebook/index/context "
            "overhead and random-access cost; it is a wasted-rate "
            "diagnostic, not a format proposal. Encode seconds are "
            "single-run shared-VM order of magnitude."
        ),
        "variants": variants,
    }
    write_report_file(out, "feature026.json",
                      json.dumps(report, indent=2, sort_keys=True) + "\n")
    lines = [
        "# Feature 026 — adjacent-stage joint code entropy diagnostic",
        "",
        f"Size {args.size}x{args.size}, batch {args.batch}, "
        f"beam {BEAM_WIDTH}, greedy train + beam encode, "
        f"train sample {SAMPLE_SIZE} x {ITERATIONS} iterations, "
        f"k-means++ init, seed {SEED}.",
        "",
        report["disclosure"],
        "",
        "| Variant | Pair | Samples | Joint bins used/total | "
        "Joint H bits/code | Conditional H bits/code | MI plug-in | "
        "MI Miller-Madow | MI shuffled baseline |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, v in variants.items():
        for p in v["joint_code_usage"]["pairs"]:
            lines.append(
                f"| {name} | {p['stages'][0]}->{p['stages'][1]} | "
                f"{p['samples']} | {p['joint_bins_used']}/"
                f"{p['joint_bins_total']} | "
                f"{p['joint_entropy_bits_per_code']:.4f} | "
                f"{p['conditional_entropy_bits_per_code']:.4f} | "
                f"{p['mutual_information_bits_per_code']:.4f} | "
                f"{p['mutual_information_mm_bits_per_code']:.4f} | "
                f"{p['shuffle_mi_bits_per_code']:.4f} |")
    lines += [
        "",
        "| Variant | Encode s | Bits/weight (artifact) | "
        "Independent floor bits/weight | Chain floor bits/weight | "
        "Chain floor MM bits/weight | Joint gain MM bits/weight | "
        "Weight MSE | Held-out rel. L2 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, v in variants.items():
        j = v["joint_code_usage"]
        lines.append(
            f"| {name} | {v['encode_s']:.2f} | "
            f"{v['bits_per_weight']:.3f} | "
            f"{j['independent_floor_bits_per_weight']:.4f} | "
            f"{j['chain_floor_bits_per_weight']:.4f} | "
            f"{j['chain_floor_mm_bits_per_weight']:.4f} | "
            f"{j['joint_gain_mm_bits_per_weight']:.4f} | "
            f"{v['weight_mse']:.4e} | "
            f"{v['error_held_out']['relative_l2']:.5f} |")
    write_report_file(out, "feature026.md", "\n".join(lines) + "\n")
    print(f"wrote {out / 'feature026.json'} and {out / 'feature026.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
