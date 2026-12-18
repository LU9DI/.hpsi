"""Synthetic, labeled evidence for the LUT matvec slice.

Invented Gaussian matrices only; downloaded_bytes=0; no real model,
no quality/latency claim.  Python wall-clock is reported only to show
this reference implementation is not a kernel -- the exact operation
counts are the evidence.
"""
import json
import random
import time

from hpsi.lut_matvec import LutMatvec


def oracle(enc, x):
    g, offset = enc.group_size, ((1 << enc.bits) - 1) / 2.0
    out = []
    for r in range(enc.rows):
        total = 0.0
        for c in range(enc.cols):
            gi, p = c // g, c % g
            code = sum(((enc.masks[r][gi][k] >> p) & 1) << k
                       for k in range(enc.bits))
            total += enc.scales[r][c // enc.scale_group] * (code - offset) * x[c]
        out.append(total)
    return out


def case(name, rows, cols, bits, group, seed):
    rng = random.Random(seed)
    m = [[rng.gauss(0, 0.05) for _ in range(cols)] for _ in range(rows)]
    x = [rng.gauss(0, 1) for _ in range(cols)]
    lut = LutMatvec(enabled=True, bits=bits, group_size=group)
    enc = lut.encode(m)
    t0 = time.perf_counter()
    got = lut.matvec(enc, x)
    lut_s = time.perf_counter() - t0
    want = oracle(enc, x)
    max_diff = max(abs(a - b) for a, b in zip(got, want))
    exact = [sum(m[r][c] * x[c] for c in range(cols)) for r in range(rows)]
    quant_err = max(abs(a - b) for a, b in zip(got, exact))
    return {
        "case": name, "rows": rows, "cols": cols, "bits": bits,
        "group_size": group,
        "max_abs_diff_vs_dequant_oracle": max_diff,
        "max_abs_quantization_error_vs_exact": quant_err,
        "ops": lut.ops_plan(rows, cols),
        "bytes": lut.byte_plan(rows, cols),
        "python_reference_seconds_not_a_latency_claim": round(lut_s, 4),
    }


def main():
    results = [
        case("A_int4_g8_large", 512, 1024, 4, 8, 1),
        case("B_int2_g8_large", 512, 1024, 2, 8, 2),
        case("C_negative_g16_table_explosion", 512, 1024, 4, 16, 3),
        case("D_negative_tiny_matrix", 4, 64, 4, 8, 4),
        case("E_negative_bits_eq_group", 256, 256, 8, 8, 5),
        case("F_negative_int2_quant_error", 128, 256, 2, 8, 6),
    ]
    verdict = all(r["max_abs_diff_vs_dequant_oracle"] < 1e-9
                  for r in results)
    report = {
        "label": "synthetic invented matrices; no real model/weights",
        "downloaded_bytes": 0,
        "verdict_exact_vs_dequant_oracle": "PASSOU" if verdict else "FALHOU",
        "geometry_3584x3584_ops_int4_g8":
            LutMatvec(enabled=True, bits=4, group_size=8).ops_plan(3584, 3584),
        "geometry_3584x3584_bytes_int4_g8":
            LutMatvec(enabled=True, bits=4, group_size=8).byte_plan(3584, 3584),
        "cases": results,
    }
    with open("benchmark_lut_matvec.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
