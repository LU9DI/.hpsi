"""Synthetic benchmark (labelled, downloaded_bytes=0). No real weights.

Pre-declared criteria (written before running):
  Baseline of EQUAL stored bytes: symmetric int4, levels -7..7 (same
  15 levels), group=32, one fp16 scale (= peak/7) per group -- the
  same header + 4 bpw codes + 0.5 bpw scales as the PoT coding.
  C1 Laplace (peaked/heavy-tailed) rows: PoT relative MSE < int4
     baseline (levels dense near zero should help).
  C2 Uniform(-1,1) rows: EXPECTED NEGATIVE -- PoT relative MSE worse
     than int4 (levels sparse near the peak, where uniform mass is).
  C3 Gaussian rows: EXPECTED NEGATIVE -- PoT relative MSE worse than
     int4 (recorded as measured; not a pass criterion for the method).
  C4 Shift-add matvec == reconstructed-row matvec, max abs diff
     < 1e-9, and scale_multiplies == rows*cols/group (32x fewer
     multiplies than the dense rows*cols baseline; shifts/adds =
     nonzero codes).  Op counts only -- no latency claim.
  C5 Residual certificate == actual reconstruction error per row,
     max abs diff < 1e-9.
"""
import json
import math
import random
import struct

from hpsi.pot_shift_weights import PotShiftWeights

ROWS, COLS, BITS, GROUP = 64, 256, 4, 32


def fp16(v):
    return struct.unpack("<e", struct.pack("<e", v))[0]


def baseline_int4_err2(w):
    """Symmetric int4 levels -7..7, group=32, fp16 scale. Equal bytes."""
    err2 = 0.0
    for row in w:
        for b in range(0, COLS, GROUP):
            seg = row[b:b + GROUP]
            s = fp16(max(abs(v) for v in seg) / 7.0)
            if s == 0.0:
                continue
            for v in seg:
                q = max(-7, min(7, round(v / s)))
                err2 += (v - q * s) ** 2
    return err2


def regime(name, w):
    enc = PotShiftWeights.encode(w, bits=BITS, group=GROUP, enabled=True)
    energy = sum(v * v for row in w for v in row)
    pot_err2 = sum(n * n for n in enc.residual_norms)
    base_err2 = baseline_int4_err2(w)
    rng = random.Random(99)
    x = [rng.gauss(0, 1) for _ in range(COLS)]
    y = enc.matvec(x)
    mv_diff = max(
        abs(y[r] - sum(a * b for a, b in zip(enc.reconstruct_row(r), x)))
        for r in range(ROWS))
    cert_diff = max(
        abs(math.sqrt(sum((a - b) ** 2
                          for a, b in zip(w[r], enc.reconstruct_row(r))))
            - enc.residual_norms[r])
        for r in range(ROWS))
    return {
        "regime": name,
        "pot_rel_mse": pot_err2 / energy,
        "baseline_int4_rel_mse": base_err2 / energy,
        "ratio_pot_over_int4": (pot_err2 / energy) / (base_err2 / energy),
        "matvec_max_abs_diff": mv_diff,
        "certificate_max_abs_diff": cert_diff,
        "nonzero_codes": enc.nonzero_codes(),
        "total_codes": ROWS * COLS,
    }


def main():
    rng = random.Random(20261218)
    regimes = {
        "laplace": [[rng.choice((-1.0, 1.0)) * rng.expovariate(1.0)
                     for _ in range(COLS)] for _ in range(ROWS)],
        "uniform": [[rng.uniform(-1.0, 1.0) for _ in range(COLS)]
                    for _ in range(ROWS)],
        "gaussian": [[rng.gauss(0, 1) for _ in range(COLS)]
                     for _ in range(ROWS)],
    }
    results = [regime(name, w) for name, w in regimes.items()]
    probe = PotShiftWeights.encode(regimes["gaussian"], bits=BITS,
                                   group=GROUP, enabled=True)
    by_name = {r["regime"]: r for r in results}
    criteria = {
        "C1_laplace_pot_beats_int4": by_name["laplace"]["ratio_pot_over_int4"] < 1.0,
        "C2_uniform_expected_negative": by_name["uniform"]["ratio_pot_over_int4"] > 1.0,
        "C3_gaussian_expected_negative": by_name["gaussian"]["ratio_pot_over_int4"] > 1.0,
        "C4_matvec_exact_and_multiplies": (
            all(r["matvec_max_abs_diff"] < 1e-9 for r in results)
            and probe.op_counts()["scale_multiplies"] == ROWS * COLS // GROUP),
        "C5_certificate_exact": all(
            r["certificate_max_abs_diff"] < 1e-9 for r in results),
    }
    out = {
        "label": "synthetic only; no real weights; no quality/PPL/latency claim",
        "downloaded_bytes": 0,
        "rows": ROWS, "cols": COLS, "bits": BITS, "group": GROUP,
        "stored_bytes": probe.stored_bytes(),
        "bits_per_weight": probe.bits_per_weight(),
        "baseline": "symmetric int4 -7..7, group=32, fp16 scale (equal bytes)",
        "op_counts_gaussian": probe.op_counts(),
        "regimes": results,
        "criteria": criteria,
    }
    print(json.dumps(out, indent=2))
    with open("benchmark_pot_shift_weights.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    main()
