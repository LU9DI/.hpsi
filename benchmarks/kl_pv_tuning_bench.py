"""Synthetic KL/PV-tuning measurement (NOT G0/model evidence).

Pre-registered gate (docs/decisions/2026-12-16-kl-pv-tuning-
preregistration.md, written before this bench was run): same bytes,
codes identical, calibration KL improvement >= 0.01 (the gate from
the compression-beyond-3.5x decision doc), held-out KL improvement
> 0 on fresh inputs from the same distribution, argmax agreement
with the teacher not worse on held-out. Synthetic teacher only:
structured low-rank-plus-noise head, correlated calibration inputs.
A pass here proves the mechanism, not model quality.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hpsi import codec
from hpsi.kl_tuning import mean_kl, tune_codebooks_kl

M, N, STAGES, DIM, K = 512, 256, 2, 8, 256
CAL, HELD = 512, 512


def build(seed: int = 20261216):
    rng = np.random.default_rng(seed)
    # Structured teacher: low-rank signal + noise, fp16-scale entries.
    w = (rng.standard_normal((M, 16)) @ rng.standard_normal((16, N))
         / np.sqrt(16) + 0.35 * rng.standard_normal((M, N)))
    w = (w / np.sqrt(N)).astype(np.float32)
    # Correlated inputs: shared latent factors + per-coordinate noise,
    # per-coordinate scale spread (activation moments matter).
    scale = np.logspace(-0.7, 0.7, N).astype(np.float32)
    proj = rng.standard_normal((24, N))  # shared: same distribution

    def inputs(rows: int, s: int) -> np.ndarray:
        r = np.random.default_rng(s)
        latent = r.standard_normal((rows, 24)) @ proj
        x = latent / np.sqrt(24) + 0.6 * r.standard_normal((rows, N))
        return (x * scale).astype(np.float32)

    x_cal, x_held = inputs(CAL, seed + 1), inputs(HELD, seed + 2)
    moments = codec.diagonal_moments(x_cal)
    codebooks = codec.train_additive_codebooks_weighted(
        w, moments, stages=STAGES, dim=DIM, k=K, sample_size=32768,
        iterations=15, seed=7)
    rep = codec.encode_additive_weighted(w, codebooks, moments, dim=DIM)
    return w, x_cal, x_held, rep


def main() -> int:
    w, x_cal, x_held, rep = build()
    teacher_cal = x_cal @ w.T
    teacher_held = x_held @ w.T
    rms = float(np.sqrt(np.mean(rep.codebooks.astype(np.float64) ** 2)))
    tuned, stats = tune_codebooks_kl(
        rep, x_cal, teacher_cal, steps=150, lr=0.05 * rms,
        temperature=1.0, anchor_weight=1e-4)

    def held(r) -> tuple[float, float]:
        student = codec.additive_lookup_kernel(x_held, r)
        agree = float(np.mean(np.argmax(student, 1)
                              == np.argmax(teacher_held, 1)))
        return mean_kl(teacher_held, student), agree

    kl0, agree0 = held(rep)
    kl1, agree1 = held(tuned)
    result = {
        "synthetic": True, "not_model_evidence": True,
        "shape": [M, N], "stages": STAGES, "dim": DIM, "k": K,
        "cal_rows": CAL, "held_rows": HELD,
        "bytes_before": stats.bytes_before,
        "bytes_after": stats.bytes_after,
        "fp16_bytes": M * N * 2,
        "compression_vs_fp16": round(M * N * 2 / stats.bytes_after, 3),
        "codes_unchanged": stats.codes_unchanged,
        "cal_kl_before": round(stats.initial_kl, 6),
        "cal_kl_after": round(stats.final_kl, 6),
        "cal_kl_improvement": round(stats.initial_kl - stats.final_kl, 6),
        "held_kl_before": round(kl0, 6), "held_kl_after": round(kl1, 6),
        "held_kl_improvement": round(kl0 - kl1, 6),
        "held_argmax_agree_before": round(agree0, 4),
        "held_argmax_agree_after": round(agree1, 4),
    }
    result["gate_pass"] = bool(
        stats.bytes_before == stats.bytes_after and stats.codes_unchanged
        and result["cal_kl_improvement"] >= 0.01
        and result["held_kl_improvement"] > 0 and agree1 >= agree0)
    print(json.dumps(result, indent=2))
    return 0 if result["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
