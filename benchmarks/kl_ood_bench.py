"""KL/PV-tuning under distribution shift (NOT G0/model evidence).

Pre-registered gate (docs/decisions/2026-12-17-kl-ood-rss-
preregistration.md, written before this bench was run): same build
and tuning as PR #139; five deterministic OOD transforms of the
held-out inputs; bytes/codes identical; per shift, tuned KL <=
untuned KL + max(0.02, 10% of untuned) and argmax agreement drop
<= 0.03; pooled KL regression <= 0.01. The claim under test is
non-degradation under shift, not OOD gain.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hpsi import codec
from hpsi.kl_tuning import mean_kl, tune_codebooks_kl
from kl_pv_tuning_bench import build


def ood_transforms(x_held: np.ndarray,
                   x_cal: np.ndarray) -> dict[str, np.ndarray]:
    """Deterministic paired shifts of held-out inputs (pre-registered)."""
    std = x_cal.std(axis=0).astype(np.float64)
    std = np.where(std > 0, std, 1.0)
    n = x_held.shape[1]
    signs = np.where((np.arange(n) // 32) % 2 == 0, 1.0, -1.0)
    ratio = np.clip(std[::-1] / std, 0.25, 4.0)
    perm = np.random.default_rng(20261217).permutation(n)
    tail = np.exp(0.5 * np.random.default_rng(20261218)
                  .standard_normal(x_held.shape))
    x = x_held.astype(np.float64)
    return {
        "mean_shift": (x + 0.75 * std * signs).astype(np.float32),
        "variance_reversal": (x * ratio).astype(np.float32),
        "coordinate_permutation": x_held[:, perm].copy(),
        "heavy_tail": (x * tail).astype(np.float32),
        "scale_2x": (2.0 * x).astype(np.float32),
    }


def evaluate() -> dict:
    w, x_cal, x_held, rep = build()
    rms = float(np.sqrt(np.mean(rep.codebooks.astype(np.float64) ** 2)))
    tuned, stats = tune_codebooks_kl(
        rep, x_cal, x_cal @ w.T, steps=150, lr=0.05 * rms,
        temperature=1.0, anchor_weight=1e-4)
    shifts = {}
    for name, x in ood_transforms(x_held, x_cal).items():
        teacher = x @ w.T
        row = {}
        for label, r in (("before", rep), ("after", tuned)):
            student = codec.additive_lookup_kernel(x, r)
            row[f"kl_{label}"] = round(mean_kl(teacher, student), 6)
            row[f"argmax_{label}"] = round(float(np.mean(
                np.argmax(student, 1) == np.argmax(teacher, 1))), 4)
        row["kl_delta"] = round(row["kl_after"] - row["kl_before"], 6)
        row["gate_pass"] = bool(
            row["kl_after"] <= row["kl_before"]
            + max(0.02, 0.10 * row["kl_before"])
            and row["argmax_after"] >= row["argmax_before"] - 0.03)
        shifts[name] = row
    pooled_before = float(np.mean([s["kl_before"] for s in shifts.values()]))
    pooled_after = float(np.mean([s["kl_after"] for s in shifts.values()]))
    result = {
        "synthetic": True, "not_model_evidence": True,
        "bytes_before": stats.bytes_before,
        "bytes_after": stats.bytes_after,
        "codes_unchanged": stats.codes_unchanged,
        "cal_kl_before": round(stats.initial_kl, 6),
        "cal_kl_after": round(stats.final_kl, 6),
        "shifts": shifts,
        "pooled_kl_before": round(pooled_before, 6),
        "pooled_kl_after": round(pooled_after, 6),
        "pooled_kl_delta": round(pooled_after - pooled_before, 6),
    }
    result["gate_pass"] = bool(
        stats.bytes_before == stats.bytes_after and stats.codes_unchanged
        and all(s["gate_pass"] for s in shifts.values())
        and pooled_after <= pooled_before + 0.01)
    return result


def main() -> int:
    result = evaluate()
    print(json.dumps(result, indent=2, sort_keys=True))
    print("GATE:", "PASS" if result["gate_pass"] else "FAIL")
    return 0 if result["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
