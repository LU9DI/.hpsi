"""Synthetic evidence for CLE planner. Predeclared criteria:

C1 exact equivalence: max probe abs diff <= 1e-9 (scaled tol in module).
C2 imbalance (global max/min weight range) improves >= 10x on the
   imbalanced synthetic pair.
C3 per-channel ranges equal after (ratio within 1% of 1).
C4 refusals: gelu/silu, already-balanced, zero-range, extreme scale.
C5 storage: parameter count unchanged, extra folded bytes == 0.
Negative (honest): already-balanced pair is refused (no gain), and
SwiGLU/GELU blocks -- i.e. modern LLM MLPs -- are refused outright.
No quality/PPL/latency/7B claim; downloaded_bytes=0.
"""
import json

from hpsi.cross_layer_equalize import EqualizationRefused, equalize_pair
from tests.test_cross_layer_equalize import imbalanced, lcg_matrix


def main():
    w1, b1, w2 = imbalanced(channels=32, width=48, out=24, spread=100.0)
    plan = equalize_pair(w1, b1, w2, activation="relu")
    worst_ratio_dev = 0.0
    for i in range(32):
        r1 = max(plan.w1[i]) - min(plan.w1[i])
        col = [row[i] for row in plan.w2]
        r2 = max(col) - min(col)
        worst_ratio_dev = max(worst_ratio_dev, abs(r1 / r2 - 1.0))

    refusals = {}
    for name, fn in [
        ("gelu", lambda: equalize_pair(w1, b1, w2, activation="gelu")),
        ("silu_swiglu", lambda: equalize_pair(w1, b1, w2, activation="silu")),
        ("already_balanced", lambda: equalize_pair(
            lcg_matrix(8, 10, seed=42), [0.0] * 8,
            lcg_matrix(6, 8, seed=43), activation="relu")),
        ("extreme_scale", lambda: equalize_pair(
            *imbalanced(channels=6, width=8, out=5, spread=1e9),
            activation="relu")),
    ]:
        try:
            fn()
            refusals[name] = "NOT REFUSED (FAIL)"
        except EqualizationRefused as e:
            refusals[name] = f"refused: {e}"

    result = {
        "synthetic": True,
        "downloaded_bytes": 0,
        "shape": {"channels": 32, "width": 48, "out": 24, "gain_spread": 100.0},
        "C1_max_probe_abs_diff": plan.max_probe_abs_diff,
        "C2_imbalance_before": plan.imbalance_before,
        "C2_imbalance_after": plan.imbalance_after,
        "C2_improvement_x": plan.imbalance_before / plan.imbalance_after,
        "C3_worst_per_channel_range_ratio_dev": worst_ratio_dev,
        "C4_refusals": refusals,
        "C5_parameter_count": plan.parameter_count,
        "C5_extra_storage_bytes_folded": plan.extra_storage_bytes_folded,
        "scale_min": min(plan.scales),
        "scale_max": max(plan.scales),
    }
    print(json.dumps(result, indent=2))
    with open("benchmark_cross_layer_equalize.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
