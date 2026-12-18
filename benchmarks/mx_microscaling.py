"""Synthetic benchmark: MX microscaling vs int-group baseline.

Invented weights only, downloaded_bytes=0. Error = relative MSE of
matvec output vs float reference on held-out invented activations.
MXFP4 = 4.25 bpw; int4 group32 fp16-scale = 4.5 bpw (more bytes,
stated); int3 group32 = 3.5 bpw (fewer bytes).
"""
import json
import random

from hpsi.mx_microscaling import MXEncoder

ROWS, COLS, NACT = 64, 256, 256


def rel_mse(enc, entry, matvec, weights, acts):
    num = den = 0.0
    for x in acts:
        got = matvec(entry, x)
        for r in range(ROWS):
            ref = sum(a * b for a, b in zip(weights[r], x))
            num += (got[r] - ref) ** 2
            den += ref ** 2
    return num / den


def scenario(name, gen, seed):
    rng = random.Random(seed)
    w = [[gen(rng) for _ in range(COLS)] for _ in range(ROWS)]
    acts = [[rng.gauss(0, 1) for _ in range(COLS)] for _ in range(NACT)]
    e = MXEncoder(enabled=True, fmt="e2m1", block=32)
    mx = e.encode(w)
    i4 = e.encode_int_group(w, bits=4)
    i3 = e.encode_int_group(w, bits=3)
    e6 = MXEncoder(enabled=True, fmt="e3m2", block=32)
    mx6 = e6.encode(w)
    return {
        "scenario": name,
        "mxfp4_4.25bpw_relMSE": rel_mse(e, mx, e.matvec, w, acts),
        "int4g32_4.5bpw_relMSE": rel_mse(e, i4, e.matvec_int_group, w, acts),
        "int3g32_3.5bpw_relMSE": rel_mse(e, i3, e.matvec_int_group, w, acts),
        "mxfp6_e3m2_6.25bpw_relMSE": rel_mse(e6, mx6, e6.matvec, w, acts),
        "bytes": {"mxfp4": mx.stored_bytes, "int4g32": i4.stored_bytes,
                  "int3g32": i3.stored_bytes, "mxfp6": mx6.stored_bytes},
    }


def main():
    out = {
        "synthetic": True, "downloaded_bytes": 0,
        "shape": [ROWS, COLS], "held_out_activations": NACT,
        "note": "invented weights; not quality/perplexity/latency evidence",
        "scenarios": [
            scenario("A_gaussian_sigma0.05",
                     lambda r: r.gauss(0, 0.05), 101),
            scenario("B_uniform_pm0.1",
                     lambda r: r.uniform(-0.1, 0.1), 202),
            scenario("C_block_outlier_1in32_x50",
                     lambda r: r.gauss(0, 0.05) * (50 if r.random() < 1/32
                                                    else 1), 303),
            scenario("D_heavy_tail_laplace",
                     lambda r: r.expovariate(20) * (1 if r.random() < .5
                                                     else -1), 404),
        ],
        "geometry_3584x3584_formula_only": {
            "mxfp4_bytes": 3584 * 3584 * 4 // 8 + 3584 * 112,
            "int4g32_fp16scale_bytes": 3584 * 3584 * 4 // 8 + 2 * 3584 * 112,
            "fp16_bytes": 3584 * 3584 * 2,
        },
    }
    a = out["scenarios"][0]
    out["verdict"] = "PASS" if a["mxfp4_4.25bpw_relMSE"] < \
        a["int3g32_3.5bpw_relMSE"] else "CHECK"
    with open("benchmark_mx_microscaling.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
