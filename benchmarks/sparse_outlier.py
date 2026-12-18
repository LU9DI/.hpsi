"""Synthetic evidence only. downloaded_bytes=0; no real weights/model."""
import json
import math
import random

from hpsi.sparse_outlier import SparseOutlierCodec, SparseOutlierError

N, G = 65536, 64


def plain_int4_residual(w):
    resid = 0.0
    for st in range(0, len(w), G):
        chunk = w[st:st + G]
        peak = max(abs(v) for v in chunk)
        scale = peak / 7.0 if peak else 1.0
        resid += sum((v - max(-8, min(7, round(v / scale))) * scale) ** 2
                     for v in chunk)
    return math.sqrt(resid)


def run(name, w, s, tol, frac, fallback=False):
    c = SparseOutlierCodec(enabled=True, group_size=G,
                           max_weighted_error=tol,
                           max_outlier_fraction=frac,
                           allow_exact_fallback=fallback)
    try:
        e = c.encode(w, s)
    except SparseOutlierError as exc:
        return {"case": name, "verdict": "FAIL_CLOSED", "error": str(exc)}
    return {"case": name, "mode": e.mode, "outliers": e.outlier_count,
            "outlier_fraction": round(e.outlier_count / len(w), 5),
            "residual_l2": round(e.residual_l2, 4),
            "plain_int4_residual_l2": round(plain_int4_residual(w), 4),
            "max_weighted_error": round(e.max_weighted_error, 6),
            "modelled_bytes": e.modelled_bytes(),
            "fp16_bytes": 2 * len(w),
            "ratio_vs_fp16": round(e.modelled_bytes() / (2 * len(w)), 4)}


def main():
    rng = random.Random(20261218)
    # Case A: bulk gaussian + 0.5% large sensitive outliers (assumed, synthetic)
    w = [rng.gauss(0, 0.05) for _ in range(N)]
    s = [1.0] * N
    for _ in range(N // 200):
        i = rng.randrange(N)
        w[i] = rng.choice([-1, 1]) * rng.uniform(1.0, 2.0)
        s[i] = 10.0
    # Case B (negative): uniform weights, no outliers -> extraction never
    # triggers; still pays header+scales vs plain int4, gain is zero.
    wu = [rng.uniform(-0.05, 0.05) for _ in range(N)]
    # Case C (negative): tolerance unreachable within 2% budget -> fail closed
    wg = [rng.gauss(0, 1) for _ in range(N)]
    # Case D (negative): same with fallback -> exact, worse than fp16
    results = [
        run("A_outliers_0.5pct_sensitive", w, s, tol=0.02, frac=0.02),
        run("B_uniform_no_outliers", wu, [1.0] * N, tol=0.02, frac=0.02),
        run("C_unreachable_tol_no_fallback", wg, [1.0] * N,
            tol=1e-4, frac=0.02),
        run("D_unreachable_tol_exact_fallback", wg, [1.0] * N,
            tol=1e-4, frac=0.02, fallback=True),
    ]
    out = {"evidence": "synthetic_only", "downloaded_bytes": 0,
           "dense_materialized": 0, "n": N, "group_size": G,
           "results": results}
    with open("benchmark_sparse_outlier.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
