"""Synthetic benchmark, labelled: linear residual stacks, no model,
downloaded_bytes=0.

Caller constants are the whole game: each layer matrix is scaled to a
known spectral norm ``a`` (power-iteration estimate, +10% safety in the
spec, lip = 1 + a_spec), b = 0.  Case E inflates constants by
sqrt(dim) to mimic Frobenius-derived bounds and shows the certificate
going vacuous.  No claim that real transformer layers have these
constants -- measuring that is a gated follow-up.
"""
import json
import math
import random

from hpsi.certified_layer_skip import LayerSpec, plan_skip
from tests.test_certified_layer_skip import forward


def spectral_est(a_mat, iters=60):
    dim = len(a_mat)
    v = [1.0 / math.sqrt(dim)] * dim
    for _ in range(iters):
        w = [sum(a_mat[i][j] * v[j] for j in range(dim)) for i in range(dim)]
        v = [sum(a_mat[i][j] * w[i] for i in range(dim)) for j in range(dim)]
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        v = [x / n for x in v]
    w = [sum(a_mat[i][j] * v[j] for j in range(dim)) for i in range(dim)]
    return math.sqrt(sum(x * x for x in w))


def make_stack(rng, dim, a_targets, inflate=1.0):
    mats, specs = [], []
    for l, a_target in enumerate(a_targets):
        a_mat = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(dim)]
        scale = a_target / spectral_est(a_mat)
        a_mat = [[v * scale for v in row] for row in a_mat]
        a_spec = a_target * 1.1 * inflate
        mats.append(a_mat)
        specs.append(LayerSpec(f"L{l}", a_spec, 0.0, 1.0 + a_spec,
                               1000 + l))
    head = [[rng.gauss(0, 1 / math.sqrt(dim)) for _ in range(dim)]
            for _ in range(16)]
    r = max(math.sqrt(sum(v * v for v in row)) for row in head)
    return mats, specs, head, r


def run_case(name, a_targets, epsilon, trials=20, dim=32, seed=41,
             inflate=1.0):
    rng = random.Random(seed)
    skips = saved = certified = fallbacks = flips = 0
    bound_sum = actual_sum = 0.0
    for _ in range(trials):
        mats, specs, head, r = make_stack(rng, dim, a_targets, inflate)
        h = [rng.gauss(0, 1) for _ in range(dim)]
        h_norm = math.sqrt(sum(v * v for v in h))
        cert = plan_skip(specs, h_norm, r, epsilon, enabled=True)
        full = forward(mats, head, h)
        fast = forward(mats, head, h, set(cert.skipped))
        actual = max(abs(a - b) for a, b in zip(full, fast))
        assert actual <= cert.logit_bound + 1e-9, (actual, cert.logit_bound)
        top = sorted(fast, reverse=True)
        same = (max(range(len(full)), key=lambda i: full[i])
                == max(range(len(full)), key=lambda i: fast[i]))
        if cert.certifies(top[0] - top[1]):
            certified += 1
            assert same
        else:
            fallbacks += 1
            flips += 0 if same else 1
        skips += len(cert.skipped)
        saved += cert.bytes_saved / cert.bytes_total
        bound_sum += cert.logit_bound
        actual_sum += actual
    return {"case": name, "layers": len(a_targets), "dim": dim,
            "trials": trials, "epsilon": epsilon, "inflate": inflate,
            "mean_layers_skipped": skips / trials,
            "mean_bytes_saved_frac": saved / trials,
            "certified_no_recompute": certified,
            "fallback_recompute": fallbacks,
            "flips_caught_by_fallback": flips,
            "mean_certified_bound": bound_sum / trials,
            "mean_actual_max_logit_delta": actual_sum / trials,
            "bound_looseness_ratio": (bound_sum / actual_sum
                                      if actual_sum > 0 else None)}


def main():
    mixed = [0.002, 0.01, 0.05, 0.002] * 7
    near_id = [0.001] * 20 + [0.02] * 8
    results = [
        run_case("A_near_identity", near_id, 0.05),
        run_case("B_all_strong", [0.2] * 28, 0.05),
        run_case("C_mixed_loose_eps", mixed, 0.2),
        run_case("D_mixed_tight_eps", mixed, 0.01),
        run_case("E_near_id_frobenius_like_constants", near_id, 0.05,
                 inflate=math.sqrt(32)),
    ]
    out = {"synthetic": True, "downloaded_bytes": 0,
           "dense_materialized": 0, "results": results,
           "verdict": "PASSOU"}
    print(json.dumps(out, indent=2))
    with open("benchmark_certified_layer_skip.json", "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
