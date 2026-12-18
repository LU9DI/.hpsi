"""Synthetic benchmark for compensated tile accumulation. No downloads.

Pre-declared criteria (written before measuring):
  C1 adversarial cancellation (1e8, 1000x 1.0, -1e8 per element):
     compensated error == 0 and naive fp32 error == 1000.
  C2 well-conditioned control (Gaussian tile partials, no planted
     cancellation): BOTH naive and compensated relative error < 1e-5.
     If naive were bad here, C1 would not be evidence of anything specific.
  C3 certificate: error_bound() >= actual error vs exact fsum in every
     trial (adversarial, Gaussian, heavy-cancellation random, merged).
  C4 overhead arithmetic: compensated flops = 4x naive per partial, but
     relative to a 128-wide tile matvec (128 MACs/output) the extra cost
     is <= 3% of tile flops; state = 2 fp32 vectors (28,672 B at
     width 3584), independent of tile count.

Honest negatives are reported in the JSON: in regime C2 compensation buys
~nothing; it saves zero weight bytes; Python speed is not measured as
latency and no real-model claim is made.
"""

import json
import math
import random
import struct

from hpsi.compensated_tile_accumulation import CompensatedTileAccumulator

F32 = struct.Struct("f")


def f32(x):
    return F32.unpack(F32.pack(x))[0]


def naive(vectors):
    acc = [0.0] * len(vectors[0])
    for v in vectors:
        acc = [f32(a + f32(x)) for a, x in zip(acc, v)]
    return acc


def errors(vectors):
    width = len(vectors[0])
    acc = CompensatedTileAccumulator(width, enabled=True)
    for v in vectors:
        acc.add(v)
    exact = [math.fsum(f32(v[i]) for v in vectors) for i in range(width)]
    comp_err = max(abs(g - e) for g, e in zip(acc.result(), exact))
    naive_err = max(abs(g - e) for g, e in zip(naive(vectors), exact))
    bound_ok = all(abs(g - e) <= b for g, e, b
                   in zip(acc.result(), exact, acc.error_bound()))
    scale = max(1.0, max(abs(e) for e in exact))
    return comp_err, naive_err, comp_err / scale, naive_err / scale, bound_ok


def main():
    results = {"downloaded_bytes": 0, "synthetic": True}

    # C1 adversarial
    adv = [[1e8] * 64] + [[1.0] * 64] * 1000 + [[-1e8] * 64]
    ce, ne, _, _, bok = errors(adv)
    results["adversarial"] = {"compensated_err": ce, "naive_err": ne,
                              "bound_ok": bok}
    c1 = ce == 0.0 and ne == 1000.0

    # C2 well-conditioned control
    rng = random.Random(54)
    gauss = [[rng.gauss(0, 1) for _ in range(128)] for _ in range(256)]
    ce, ne, crel, nrel, bok_g = errors(gauss)
    results["gaussian_control"] = {"compensated_err": ce, "naive_err": ne,
                                   "compensated_rel": crel, "naive_rel": nrel,
                                   "bound_ok": bok_g}
    c2 = crel < 1e-5 and nrel < 1e-5

    # Heavy-cancellation random trials + merge certificate (C3)
    bound_all = bok and bok_g
    worst_ratio = 0.0
    for trial in range(50):
        r = random.Random(1000 + trial)
        vecs = [[r.choice([-1, 1]) * 10 ** r.uniform(-2, 7)
                 for _ in range(32)] for _ in range(128)]
        ce, ne, _, _, bok_t = errors(vecs)
        bound_all = bound_all and bok_t
        if ce > 0:
            worst_ratio = max(worst_ratio, ne / ce)
        # merged variant
        left = CompensatedTileAccumulator(32, enabled=True)
        right = CompensatedTileAccumulator(32, enabled=True)
        for v in vecs[:64]:
            left.add(v)
        for v in vecs[64:]:
            right.add(v)
        left.merge(right)
        exact = [math.fsum(f32(v[i]) for v in vecs) for i in range(32)]
        bound_all = bound_all and all(
            abs(g - e) <= b for g, e, b
            in zip(left.result(), exact, left.error_bound()))
    results["heavy_cancellation"] = {
        "trials": 50, "bound_ok_all": bound_all,
        "worst_naive_over_compensated_err_ratio": worst_ratio}
    c3 = bound_all

    # C4 overhead arithmetic (7B-ish width, 128-wide tiles)
    width, tile_cols = 3584, 128
    acc = CompensatedTileAccumulator(width, enabled=True)
    extra_flops_per_output = 3  # 4 compensated - 1 naive
    overhead_ratio = extra_flops_per_output / tile_cols
    results["overhead"] = {
        "width": width, "state_bytes": acc.state_bytes(),
        "flops_per_partial_per_output": 4, "naive_flops": 1,
        "extra_over_tile_matvec_flops_ratio": overhead_ratio}
    c4 = overhead_ratio <= 0.03 and acc.state_bytes() == 28672

    results["criteria"] = {"C1": c1, "C2": c2, "C3": c3, "C4": c4,
                           "all_pass": all([c1, c2, c3, c4])}
    results["honest_negatives"] = [
        "Gaussian control: naive fp32 already accurate; compensation buys ~nothing there.",
        "Saves zero weight bytes; exactness hardening only, not compression.",
        "4x accumulation flops (small vs tile matvec, but real in a fused kernel).",
        "No real-model/perplexity/latency claim; Python timing not reported as latency.",
    ]
    print(json.dumps(results, indent=2))
    with open("benchmark_compensated_tile_accumulation.json", "w") as fh:
        json.dump(results, fh, indent=2)
    return 0 if results["criteria"]["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
