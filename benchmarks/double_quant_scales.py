"""Synthetic evidence for night31 double-quantized weight scales.

No model, no download: seeded Gaussian matrix only.
Writes benchmark_double_quant_scales.json next to this file.
"""
import json
import math
import random
from pathlib import Path

from hpsi.double_quant_scales import (
    decode_scales,
    encode_matrix,
    encode_scales,
    scale_byte_plan,
)

ON = {"enabled": True}
rng = random.Random(20261218)
ROWS, COLS, GROUP, BITS = 256, 512, 64, 4
m = [[rng.gauss(0, 0.05) for _ in range(COLS)] for _ in range(ROWS)]
x = [rng.gauss(0, 1) for _ in range(COLS)]
ref = [sum(a * b for a, b in zip(row, x)) for row in m]

q = encode_matrix(m, group_size=GROUP, bits=BITS, **ON)
y, cert = q.matvec(x, **ON)
mse_dq = sum((a - b) ** 2 for a, b in zip(y, ref)) / ROWS

# same codes, exact fp scales (upper bound of what DQ gives up)
qmax = (1 << (BITS - 1)) - 1
exact = []
for r in m:
    for g in range(COLS // GROUP):
        peak = max(abs(v) for v in r[g * GROUP:(g + 1) * GROUP])
        exact.append(peak / qmax if peak > 0 else 1.0)
y_fp = []
for i in range(ROWS):
    acc = 0.0
    for g in range(COLS // GROUP):
        dot = sum(q.codes[i][j] * x[j]
                  for j in range(g * GROUP, (g + 1) * GROUP))
        acc += exact[i * (COLS // GROUP) + g] * dot
    y_fp.append(acc)
mse_fp = sum((a - b) ** 2 for a, b in zip(y_fp, ref)) / ROWS
worst_extra = max(abs(a - b) for a, b in zip(y, y_fp))

# adversarial scales: alternating 1e-4 / 1e2 inside one superblock
adv_rng = random.Random(99)
adv = [10 ** adv_rng.uniform(-4, 2) for _ in range(256)]
adv_book = encode_scales(adv, **ON)
adv_hat = decode_scales(adv_book, **ON)
adv_worst_rel = max(abs(h / s - 1) for s, h in zip(adv, adv_hat))

plan7b = scale_byte_plan(7_000_000_000, group_size=64, bits=4, **ON)
plan7b_int2 = scale_byte_plan(7_000_000_000, group_size=64, bits=2, **ON)

out = {
    "label": "synthetic, seeded Gaussian; no model, no download",
    "downloaded_bytes": 0,
    "dense_materialized": q.dense_materialized,
    "shape": [ROWS, COLS],
    "group_size": GROUP,
    "bits": BITS,
    "mse_fp16_scales": mse_fp,
    "mse_dq_scales": mse_dq,
    "mse_ratio_dq_over_fp": mse_dq / mse_fp if mse_fp else None,
    "cert_bound_extra_error": cert,
    "observed_worst_extra_error": worst_extra,
    "cert_holds": worst_extra <= cert + 1e-12,
    "scale_rel_error_bound": q.book.rel_error_bound(),
    "adversarial_wide_range_scales": {
        "rel_error_bound": adv_book.rel_error_bound(),
        "observed_worst_rel_error": adv_worst_rel,
        "note": "honest negative: wild scale spread inside one "
                "superblock makes the bound useless; sort scales or "
                "shrink superblock before trusting DQ there",
    },
    "formula_7b_int4_group64": plan7b,
    "formula_7b_int2_group64": plan7b_int2,
    "verdict": "PASSOU" if worst_extra <= cert + 1e-12 else "FALHOU",
}
Path(__file__).with_name("benchmark_double_quant_scales.json").write_text(
    json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
