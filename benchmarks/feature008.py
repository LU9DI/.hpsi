"""Feature 008/009 benchmark: joint additive + activation calibration.

Compares, at equal rate and on identical synthetic data:
- additive 2-stage greedy (Feature 003) vs jointly refined (008);
- VQ dim 4 plain vs moment-weighted (009) under synthetic
  heterogeneous per-column activation scales (sigma=1 lognormal),
  moments estimated on a disjoint calibration split only.

Held-out error is reported on scaled activations (the distribution
calibration saw) -- this is a synthetic protocol check, not a
real-model claim; weight MSE is reported alongside because the
weighted variants trade it away. No results are recorded by default
smoke runs; a full 4096 run writes feature008.json/.md as evidence
and refuses to overwrite existing reports (B-08 helpers).

Usage: python3 benchmarks/feature008.py [--size 4096] [--batch 64]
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

SIGMA = 1.0
CALIBRATION_ROWS = 256


def _variant(tmp: Path, name: str, rep, tensors, kernel, x, y_ref, w,
             trials: int, encode_s: float) -> dict:
    size, _ = store_and_reload(tmp, name, tensors)
    y, latency = timed(lambda: kernel(x, rep), trials)
    decode = (codec.decode_additive_reference
              if isinstance(rep, codec.AdditiveRepresentation)
              else codec.decode_codebook_reference)
    return {
        "encode_s": encode_s,
        "artifact_bytes": size,
        "bits_per_weight": size * 8 / (w.shape[0] * w.shape[1]),
        "weight_mse": float(((decode(rep) - w) ** 2).mean()),
        "error_held_out_scaled": codec.error_metrics(y, y_ref),
        "latency": latency,
    }


def main() -> int:
    args = parse_benchmark_args(size_multiple=8)
    out = prepare_out_dir(args, ("feature008.json", "feature008.md"))
    m = n = args.size

    w = codec.generate_matrix(m, n)
    rng = np.random.default_rng(1)
    scales = np.exp(rng.standard_normal(n) * SIGMA).astype(np.float32)
    x_cal = (rng.standard_normal((CALIBRATION_ROWS, n), dtype=np.float32)
             * scales)
    x_held = (rng.standard_normal((args.batch, n), dtype=np.float32)
              * scales)
    moments = codec.diagonal_moments(x_cal)
    y_ref = x_held @ w.T

    variants = {}
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)

        t0 = time.perf_counter()
        codebooks = codec.train_additive_codebooks(w, stages=2)
        greedy = codec.encode_additive(w, codebooks)
        greedy_s = time.perf_counter() - t0
        variants["additive2_greedy"] = _variant(
            tmp, "additive2_greedy", greedy,
            [TensorInput("codes", greedy.codes.shape, "u8",
                         greedy.codes.tobytes()),
             TensorInput("codebooks", greedy.codebooks.shape, "f16",
                         greedy.codebooks.tobytes())],
            codec.additive_lookup_kernel, x_held, y_ref, w,
            args.trials, greedy_s)

        t0 = time.perf_counter()
        joint = codec.refine_additive_joint(w, greedy, passes=3)
        joint_s = greedy_s + (time.perf_counter() - t0)
        variants["additive2_joint"] = _variant(
            tmp, "additive2_joint", joint,
            [TensorInput("codes", joint.codes.shape, "u8",
                         joint.codes.tobytes()),
             TensorInput("codebooks", joint.codebooks.shape, "f16",
                         joint.codebooks.tobytes())],
            codec.additive_lookup_kernel, x_held, y_ref, w,
            args.trials, joint_s)
        del greedy, joint, codebooks

        t0 = time.perf_counter()
        cb = codec.train_codebook(w, dim=4)
        plain = codec.encode_codebook(w, cb, dim=4)
        plain_s = time.perf_counter() - t0
        variants["vq4_plain"] = _variant(
            tmp, "vq4_plain", plain,
            [TensorInput("codes", plain.codes.shape, "u8",
                         plain.codes.tobytes()),
             TensorInput("codebook", plain.codebook.shape, "f16",
                         plain.codebook.tobytes())],
            codec.codebook_lookup_kernel, x_held, y_ref, w,
            args.trials, plain_s)

        t0 = time.perf_counter()
        cb_w = codec.train_codebook_weighted(w, moments, dim=4)
        weighted = codec.encode_codebook_weighted(w, cb_w, moments, dim=4)
        weighted_s = time.perf_counter() - t0
        variants["vq4_weighted"] = _variant(
            tmp, "vq4_weighted", weighted,
            [TensorInput("codes", weighted.codes.shape, "u8",
                         weighted.codes.tobytes()),
             TensorInput("codebook", weighted.codebook.shape, "f16",
                         weighted.codebook.tobytes())],
            codec.codebook_lookup_kernel, x_held, y_ref, w,
            args.trials, weighted_s)

    report = {
        "feature": "008/009 joint additive + activation calibration",
        "size": args.size,
        "batch": args.batch,
        "trials": args.trials,
        "sigma": SIGMA,
        "calibration_rows": CALIBRATION_ROWS,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "disclosure": (
            "Synthetic Gaussian weights and synthetic lognormal "
            "per-column activation scales; moments from calibration "
            "split only, error on disjoint held-out split. Not a "
            "real-model claim. Codes stored in transposed layout by "
            "the representation (transpose paid at construction, "
            "outside kernel timing)."
        ),
        "variants": variants,
    }
    write_report_file(out, "feature008.json",
                      json.dumps(report, indent=2, sort_keys=True) + "\n")
    lines = [
        "# Feature 008/009 — joint additive + activation calibration",
        "",
        f"Size {args.size}x{args.size}, batch {args.batch}, "
        f"sigma {SIGMA}, calibration rows {CALIBRATION_ROWS}.",
        "",
        report["disclosure"],
        "",
        "| Variant | Encode s | Bits/weight | Weight MSE | "
        "Held-out rel. L2 | Median ms |",
        "|---|---|---|---|---|---|",
    ]
    for name, v in variants.items():
        lines.append(
            f"| {name} | {v['encode_s']:.2f} | "
            f"{v['bits_per_weight']:.3f} | {v['weight_mse']:.4e} | "
            f"{v['error_held_out_scaled']['relative_l2']:.5f} | "
            f"{v['latency']['median_ms']:.3f} |")
    write_report_file(out, "feature008.md", "\n".join(lines) + "\n")
    print(f"wrote {out / 'feature008.json'} and {out / 'feature008.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
