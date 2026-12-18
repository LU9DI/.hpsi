"""Synthetic benchmark for hpsi_mlp_width_prune (labeled synthetic evidence).

Planted structure only: a SwiGLU block whose intermediate-neuron strengths
decay geometrically (shuffled so index order carries no signal), Gaussian
calibration activations, fixed seed.  Nothing here is a real model, and no
number predicts quality/perplexity/latency of any real model.

Pre-declared criteria (constants below, fixed before measuring):
  C1  target 0.05 keeps <= 40% of intermediate neurons, exact error <= 0.05
  C2  target 0.01 keeps <= 65% of intermediate neurons, exact error <= 0.01
  C3  certificate equals independent recomputation (tol 1e-12)
  C4  sliced matrices reproduce the kept-set output (tol 1e-12)
  C5  uniform-strength negative: target 0.05 keeps > 80% (no free lunch)
  C6  shift negative: eval aligned with a pruned neuron is refused by
      assert_eval_error at ceiling 0.05, same-distribution eval passes
  C7  storage ratio at the C1 keep fraction (declared geometry) < 0.45
      with kept-index lists charged to the pruned side
"""

from __future__ import annotations

import json
import math
import random

from hpsi.mlp_width_prune import (
    MlpWidthPruneError,
    assert_eval_error,
    mlp_output,
    plan_mlp_width_prune,
    sliced_matrices,
    storage_bytes,
)

SEED = 20261218
HIDDEN = 32
INTERMEDIATE = 128
TOKENS = 256
DECAY = 14.0

C1_MAX_KEEP_FRACTION = 0.40
C2_MAX_KEEP_FRACTION = 0.65
C5_MIN_KEEP_FRACTION = 0.80
C7_MAX_STORAGE_RATIO = 0.45


def planted_block(decay: float, seed: int = SEED):
    rng = random.Random(seed)
    scale = 1.0 / math.sqrt(HIDDEN)
    gate = [[rng.gauss(0, scale) for _ in range(HIDDEN)] for _ in range(INTERMEDIATE)]
    up = [[rng.gauss(0, scale) for _ in range(HIDDEN)] for _ in range(INTERMEDIATE)]
    strength = [math.exp(-j / decay) for j in range(INTERMEDIATE)]
    order = list(range(INTERMEDIATE))
    rng.shuffle(order)
    shuffled = [0.0] * INTERMEDIATE
    for pos, j in enumerate(order):
        shuffled[j] = strength[pos]
    down = [
        [rng.gauss(0, scale) * shuffled[j] for j in range(INTERMEDIATE)]
        for _ in range(HIDDEN)
    ]
    acts = [[rng.gauss(0, 1) for _ in range(HIDDEN)] for _ in range(TOKENS)]
    return gate, up, down, acts


def rel_error(full, approx) -> float:
    num = sum((a - b) ** 2 for rf, ra in zip(full, approx) for a, b in zip(rf, ra))
    den = sum(a * a for rf in full for a in rf)
    return math.sqrt(num / den)


def main() -> None:
    gate, up, down, acts = planted_block(DECAY)
    results: dict = {
        "evidence": "synthetic planted structure, fixed seed; not a real model",
        "downloaded_bytes": 0,
        "seed": SEED,
        "hidden": HIDDEN,
        "intermediate": INTERMEDIATE,
        "tokens": TOKENS,
        "decay": DECAY,
        "scenarios": {},
        "criteria": {},
    }

    plans = {}
    for label, target in (("target_0.05", 0.05), ("target_0.01", 0.01)):
        plan = plan_mlp_width_prune(
            gate, up, down, acts, max_rel_error=target, enabled=True
        )
        plans[label] = plan
        full = mlp_output(gate, up, down, acts, enabled=True)
        approx = mlp_output(gate, up, down, acts, keep=plan.keep, enabled=True)
        recomputed = rel_error(full, approx)
        results["scenarios"][label] = {
            "target_max_rel_error": target,
            "keep_count": plan.keep_count,
            "keep_fraction": plan.keep_fraction,
            "exact_rel_frobenius_error": plan.calibration_rel_frobenius_error,
            "recomputed_rel_error": recomputed,
            "max_token_rel_error": plan.calibration_max_token_rel_error,
        }

    plan5 = plans["target_0.05"]
    g_s, u_s, d_s = sliced_matrices(plan5, gate, up, down, enabled=True)
    via_slice = mlp_output(g_s, u_s, d_s, acts, enabled=True)
    via_keep = mlp_output(gate, up, down, acts, keep=plan5.keep, enabled=True)
    slice_max_dev = max(
        abs(a - b) for rs, rk in zip(via_slice, via_keep) for a, b in zip(rs, rk)
    )
    results["scenarios"]["sliced_vs_kept_max_deviation"] = slice_max_dev

    # C5 negative: uniform neuron strengths, no structure to exploit.
    g_u, u_u, d_u, a_u = planted_block(decay=1e9)
    plan_uniform = plan_mlp_width_prune(
        g_u, u_u, d_u, a_u, max_rel_error=0.05, enabled=True
    )
    results["scenarios"]["uniform_negative_target_0.05"] = {
        "keep_count": plan_uniform.keep_count,
        "keep_fraction": plan_uniform.keep_fraction,
        "exact_rel_frobenius_error": plan_uniform.calibration_rel_frobenius_error,
    }

    # C6 negative: eval activations aligned with the strongest pruned
    # neuron's gate row (wakes a neuron the calibration barely used).
    pruned = [j for j in plan5.ranking[plan5.keep_count :]]
    j_star = pruned[0]
    row = gate[j_star]
    norm = math.sqrt(sum(v * v for v in row)) or 1.0
    shift_acts = [[3.0 * v / norm for v in row] for _ in range(16)]
    shift_refused = False
    shift_error = None
    try:
        shift_error = assert_eval_error(
            plan5, gate, up, down, shift_acts, max_rel_error=0.05, enabled=True
        )
    except MlpWidthPruneError:
        shift_refused = True
        full_s = mlp_output(gate, up, down, shift_acts, enabled=True)
        approx_s = mlp_output(gate, up, down, shift_acts, keep=plan5.keep, enabled=True)
        shift_error = rel_error(full_s, approx_s)
    same_dist_error = assert_eval_error(
        plan5, gate, up, down, acts, max_rel_error=0.05, enabled=True
    )
    results["scenarios"]["shift_negative"] = {
        "aligned_pruned_neuron": j_star,
        "shift_rel_error": shift_error,
        "refused_at_ceiling_0.05": shift_refused,
        "same_distribution_rel_error": same_dist_error,
    }

    # C7 storage arithmetic on caller-declared geometry (illustrative only).
    keep_declared = round(plan5.keep_fraction * 4096)
    acc = storage_bytes(
        1024, 4096, keep_declared, bytes_per_param=2, layers=24, enabled=True
    )
    results["scenarios"]["storage_declared_geometry"] = {
        "hidden": 1024,
        "intermediate": 4096,
        "layers": 24,
        "bytes_per_param": 2,
        "keep_count_per_layer": keep_declared,
        "dense_bytes": acc.dense_bytes,
        "pruned_bytes": acc.pruned_bytes,
        "index_bytes_total": acc.index_bytes_total,
        "ratio": acc.ratio,
    }

    s5 = results["scenarios"]["target_0.05"]
    s1 = results["scenarios"]["target_0.01"]
    results["criteria"] = {
        "C1": s5["keep_fraction"] <= C1_MAX_KEEP_FRACTION
        and s5["exact_rel_frobenius_error"] <= 0.05,
        "C2": s1["keep_fraction"] <= C2_MAX_KEEP_FRACTION
        and s1["exact_rel_frobenius_error"] <= 0.01,
        "C3": abs(s5["exact_rel_frobenius_error"] - s5["recomputed_rel_error"]) <= 1e-12
        and abs(s1["exact_rel_frobenius_error"] - s1["recomputed_rel_error"]) <= 1e-12,
        "C4": slice_max_dev <= 1e-12,
        "C5": plan_uniform.keep_fraction > C5_MIN_KEEP_FRACTION,
        "C6": shift_refused and same_dist_error <= 0.05,
        "C7": acc.ratio < C7_MAX_STORAGE_RATIO,
    }
    results["all_criteria_pass"] = all(results["criteria"].values())

    with open("benchmark_mlp_width_prune.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
