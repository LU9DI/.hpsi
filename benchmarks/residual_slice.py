"""Synthetic benchmark for the residual-slice planner. Labelled synthetic:
planted spectra in a random basis, fixed seeds, downloaded_bytes=0.
Criteria C1-C7 are declared here before any measurement is taken.
"""

import json
import math
import random

from hpsi.residual_slice import (
    ResidualSliceError,
    assert_eval_energy,
    plan_residual_slice,
    retained_energy_on,
    storage_bytes,
)

# Pre-declared criteria.
C1_DIM_FRACTION_AT_099 = 0.55   # planted rho=0.82 spectrum: dim/hidden <= this
C2_RETAINED_MEETS_TARGET = 0.99
C3_FROBENIUS_IDENTITY_TOL = 1e-9
C4_ISOTROPIC_DIM_FRACTION_MIN = 0.80  # negative: no structure, no gain
C5_SHIFT_RETAINED_MAX = 0.20          # negative: disjoint subspace collapses
C6_STORAGE_RATIO_MAX = 0.75           # declared synthetic geometry below
C7_MAX_DIM_REFUSAL = True             # unreachable target refused, not fudged

HIDDEN, TOKENS, RHO, SEED = 64, 512, 0.82, 20261218


def planted(hidden, tokens, rho, seed):
    rng = random.Random(seed)
    basis = []
    for _ in range(hidden):
        vec = [rng.gauss(0, 1) for _ in range(hidden)]
        for b in basis:
            d = sum(vec[k] * b[k] for k in range(hidden))
            vec = [vec[k] - d * b[k] for k in range(hidden)]
        norm = math.sqrt(sum(v * v for v in vec))
        basis.append([v / norm for v in vec])
    rows = []
    for _ in range(tokens):
        coeffs = [rng.gauss(0, math.sqrt(rho**i)) for i in range(hidden)]
        rows.append([sum(coeffs[i] * basis[i][k] for i in range(hidden)) for k in range(hidden)])
    return rows, basis


def main():
    rows, basis = planted(HIDDEN, TOKENS, RHO, SEED)
    plan99 = plan_residual_slice(rows, 0.99, enabled=True)
    plan999 = plan_residual_slice(rows, 0.999, enabled=True)

    iso_rows, _ = planted(HIDDEN, TOKENS, 1.0, SEED + 1)
    iso = plan_residual_slice(iso_rows, 0.99, enabled=True)

    rng = random.Random(SEED + 2)
    tail = basis[plan99.dim + 2:]
    shift_rows = []
    for _ in range(128):
        coeffs = [rng.gauss(0, 1) for _ in tail]
        shift_rows.append(
            [sum(coeffs[i] * tail[i][k] for i in range(len(tail))) for k in range(HIDDEN)]
        )
    shift_retained = retained_energy_on(plan99, shift_rows, enabled=True)
    try:
        assert_eval_energy(plan99, shift_rows, 0.9, enabled=True)
        shift_refused = False
    except ResidualSliceError:
        shift_refused = True

    try:
        plan_residual_slice(rows, 0.999, max_dim=4, enabled=True)
        max_dim_refused = False
    except ResidualSliceError:
        max_dim_refused = True

    # Declared synthetic geometry (illustrative accounting only, no real model):
    # hidden=1024, 24 layers; per layer residual-touching rows/cols sum to
    # qkv 1536 + o 1024 + gate/up 8192 + down 4096 = 14848 params per unit dim;
    # embedding+lm_head 2*32768 rows; fixed (non-residual) params 50M; 2 B/param.
    geo_hidden = 1024
    geo_dim = round(geo_hidden * plan99.dim / HIDDEN)
    linear_per_dim = 24 * 14848 + 2 * 32768
    storage = storage_bytes(
        hidden=geo_hidden, dim=geo_dim, linear_params_per_dim=linear_per_dim,
        fixed_params=50_000_000, bytes_per_param=2, enabled=True,
    )
    residual_only = storage_bytes(
        hidden=geo_hidden, dim=geo_dim, linear_params_per_dim=linear_per_dim,
        fixed_params=0, bytes_per_param=2, enabled=True,
    )

    checks = {
        "C1_dim_fraction": plan99.dim / HIDDEN <= C1_DIM_FRACTION_AT_099,
        "C2_retained": plan99.retained_energy >= C2_RETAINED_MEETS_TARGET,
        "C3_frobenius_identity": abs(
            plan99.rel_frobenius_error**2 - (1 - plan99.retained_energy)
        ) <= C3_FROBENIUS_IDENTITY_TOL,
        "C4_isotropic_negative": iso.dim / HIDDEN >= C4_ISOTROPIC_DIM_FRACTION_MIN,
        "C5_shift_negative": shift_retained <= C5_SHIFT_RETAINED_MAX and shift_refused,
        "C6_storage_ratio": storage["ratio"] <= C6_STORAGE_RATIO_MAX,
        "C7_max_dim_refusal": max_dim_refused is C7_MAX_DIM_REFUSAL,
    }
    result = {
        "synthetic": True,
        "downloaded_bytes": 0,
        "hidden": HIDDEN, "tokens": TOKENS, "rho": RHO, "seed": SEED,
        "plan_0.99": {
            "dim": plan99.dim, "dim_fraction": plan99.dim / HIDDEN,
            "retained_energy": plan99.retained_energy,
            "rel_frobenius_error": plan99.rel_frobenius_error,
            "max_token_rms_rel_deviation": plan99.max_token_rms_rel_deviation,
        },
        "plan_0.999": {
            "dim": plan999.dim, "dim_fraction": plan999.dim / HIDDEN,
            "retained_energy": plan999.retained_energy,
            "rel_frobenius_error": plan999.rel_frobenius_error,
            "max_token_rms_rel_deviation": plan999.max_token_rms_rel_deviation,
        },
        "isotropic_negative_0.99": {"dim": iso.dim, "dim_fraction": iso.dim / HIDDEN},
        "shift_negative": {"retained_energy": shift_retained, "guard_refused": shift_refused},
        "storage_synthetic_geometry": {
            "geo_hidden": geo_hidden, "geo_dim": geo_dim,
            "linear_params_per_dim": linear_per_dim, "fixed_params": 50_000_000,
            **storage, "residual_touching_only_ratio": residual_only["ratio"],
        },
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    print(json.dumps(result, indent=2))
    with open("benchmark_residual_slice.json", "w") as fh:
        json.dump(result, fh, indent=2)
        fh.write("\n")
    return 0 if result["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
