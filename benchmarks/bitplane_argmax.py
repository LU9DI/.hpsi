"""Synthetic labeled benchmark, downloaded_bytes=0. No real model."""
import json
import random

from hpsi.bitplane_argmax import BitplaneMatrix, byte_plan


def run_case(name, weights, xs, bits):
    m = BitplaneMatrix.encode(weights, bits=bits, enabled=True)
    planes, early, exact_vs_quant, flips_vs_fp = [], 0, 0, 0
    for x in xs:
        res = m.argmax(x)
        planes.append(res.planes_read)
        early += res.certified_early
        logits = m.matvec(x)
        want = max(range(len(weights)), key=lambda i: (logits[i], -i))
        exact_vs_quant += res.token_id == want
        fp = [sum(w * v for w, v in zip(row, x)) for row in weights]
        fp_best = max(range(len(weights)), key=lambda i: (fp[i], -i))
        flips_vs_fp += res.token_id != fp_best
    return {
        "case": name, "bits": bits, "rows": len(weights), "dim": len(weights[0]),
        "trials": len(xs), "mean_planes_read": sum(planes) / len(planes),
        "min_planes_read": min(planes), "max_planes_read": max(planes),
        "certified_early_trials": early,
        "exact_vs_quantized_oracle": f"{exact_vs_quant}/{len(xs)}",
        "argmax_flips_vs_fp_oracle": flips_vs_fp,
        "max_abs_error": m.max_abs_error, "bit_identical": m.bit_identical,
        "stored_bytes_model": m.stored_bytes_model(),
        "dense_bytes_fp16_model": len(weights) * len(weights[0]) * 2,
    }


def main():
    rng = random.Random(40)
    rows, dim, trials = 1024, 128, 30
    xs = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(trials)]

    # A: structured -- one strongly aligned leader per trial is impossible
    # with a fixed matrix, so use a dominant-norm row + small bulk; x has
    # a positive mean component (like a residual stream bias direction).
    bulk = [[rng.gauss(0, 0.01) for _ in range(dim)] for _ in range(rows)]
    bulk[7] = [0.08] * dim
    xs_biased = [[v + 0.5 for v in x] for x in xs]

    # B: negative -- isotropic rows, unbiased x: margins are tiny.
    iso = [[rng.gauss(0, 0.05) for _ in range(dim)] for _ in range(rows)]

    results = [
        run_case("A_structured_leader", bulk, xs_biased, 8),
        run_case("A_structured_leader", bulk, xs_biased, 4),
        run_case("B_isotropic_negative", iso, xs, 8),
        run_case("B_isotropic_negative", iso, xs, 4),
    ]
    out = {
        "synthetic": True, "downloaded_bytes": 0, "dense_materialized": 0,
        "results": results,
        "formula_assumed_geometry_only": {
            "note": "151936x3584 lm_head geometry assumed; no claim real margins certify early",
            "bits4_read2planes": byte_plan(151936, 3584, 4, 2),
            "bits8_read3planes": byte_plan(151936, 3584, 8, 3),
        },
        "verdict": "PASSOU" if all(
            r["exact_vs_quantized_oracle"].split("/")[0] == str(r["trials"])
            for r in results) else "FALHOU",
    }
    print(json.dumps(out, indent=2))
    with open("benchmark_bitplane_argmax.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
