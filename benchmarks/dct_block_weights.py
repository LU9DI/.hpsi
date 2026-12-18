"""Synthetic benchmark (labelled, downloaded_bytes=0). No real weights.

Pre-declared criteria (written before running):
  C1 smooth AR(1) rho=0.95 rows: DCT keep=4/block=16 relative MSE
     < 0.5 x symmetric 2-bit group-16 baseline at equal stored bytes
     (both: 2 bpw codes + 1 bpw fp16 scale per 16 weights, +header).
  C2 iid Gaussian rows: EXPECTED NEGATIVE -- DCT relative MSE worse
     than the 2-bit baseline (energy spread over all frequencies).
     Recorded as measured; not a pass criterion for the method.
  C3 matvec via kept coefficients == reconstructed-row matvec,
     max abs diff < 1e-9.
  C4 Parseval residual certificate == actual reconstruction error,
     max abs diff < 1e-9.
"""
import json
import math
import random
import struct

from hpsi.dct_block_weights import DctBlockWeights

ROWS, COLS, BLOCK, KEEP = 64, 256, 16, 4


def fp16(v):
    return struct.unpack("<e", struct.pack("<e", v))[0]


def baseline_2bit(w):
    """Symmetric 2-bit levels {-3,-1,1,3}*s, group=16, fp16 scale."""
    err2 = 0.0
    for row in w:
        for b in range(0, COLS, BLOCK):
            seg = row[b:b + BLOCK]
            s = fp16(max(abs(v) for v in seg) / 3.0) or 1.0
            for v in seg:
                q = max(-3, min(3, round(v / s)))
                if q == 0:
                    q = 1 if v >= 0 else -1
                err2 += (v - q * s) ** 2
    return err2


def regime(name, w):
    enc = DctBlockWeights.encode(w, block=BLOCK, keep=KEEP, enabled=True)
    energy = sum(v * v for row in w for v in row)
    dct_err2 = sum(n * n for n in enc.residual_norms)
    base_err2 = baseline_2bit(w)
    rng = random.Random(99)
    x = [rng.gauss(0, 1) for _ in range(COLS)]
    y = enc.matvec(x)
    mv_diff = max(abs(y[r] - sum(a * b for a, b in zip(enc.reconstruct_row(r), x)))
                  for r in range(ROWS))
    cert_diff = max(
        abs(math.sqrt(sum((a - b) ** 2 for a, b in zip(w[r], enc.reconstruct_row(r))))
            - enc.residual_norms[r]) for r in range(ROWS))
    return {
        "regime": name,
        "dct_rel_mse": dct_err2 / energy,
        "baseline_2bit_rel_mse": base_err2 / energy,
        "ratio_dct_over_baseline": dct_err2 / base_err2,
        "stored_bytes": enc.stored_bytes(),
        "bits_per_weight": enc.bits_per_weight(),
        "matvec_vs_reconstructed_max_diff": mv_diff,
        "parseval_certificate_max_diff": cert_diff,
    }


def main():
    rng = random.Random(20261218)
    smooth = []
    for _ in range(ROWS):
        v, row = 0.0, []
        for _ in range(COLS):
            v = 0.95 * v + rng.gauss(0, math.sqrt(1 - 0.95 ** 2))
            row.append(v)
        smooth.append(row)
    iid = [[rng.gauss(0, 1) for _ in range(COLS)] for _ in range(ROWS)]
    # High-frequency alternating rows: worst case for low-pass keeping.
    hf = [[(1.0 if (i + r) % 2 == 0 else -1.0) * (0.5 + rng.random())
           for i in range(COLS)] for r in range(ROWS)]
    results = [regime("smooth_ar1_rho0.95", smooth),
               regime("iid_gaussian", iid),
               regime("high_frequency_alternating", hf)]
    out = {
        "synthetic": True, "downloaded_bytes": 0,
        "rows": ROWS, "cols": COLS, "block": BLOCK, "keep": KEEP,
        "criteria": {
            "C1_smooth_ratio_lt_0.5": results[0]["ratio_dct_over_baseline"] < 0.5,
            "C2_iid_expected_negative_ratio_gt_1": results[1]["ratio_dct_over_baseline"] > 1.0,
            "C3_matvec_exact_lt_1e-9": all(r["matvec_vs_reconstructed_max_diff"] < 1e-9 for r in results),
            "C4_parseval_exact_lt_1e-9": all(r["parseval_certificate_max_diff"] < 1e-9 for r in results),
        },
        "results": results,
    }
    print(json.dumps(out, indent=2))
    with open("benchmark_dct_block_weights.json", "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
