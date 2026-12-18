"""Synthetic benchmark, labelled as such. downloaded_bytes=0.

Pre-declared criterion (before reading results): ternary-mse weight
relMSE < int2-RTN relMSE in the Gaussian scenario, at fewer bpw.
Verdict recorded as-is; the bar is not moved after reading.
"""
import json
import math
import random
import struct

from hpsi.ternary_weights import TernaryWeights

ROWS, COLS, GROUP = 64, 512, 128


def fp16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def scenario(name, rng):
    if name == "gaussian":
        return [[rng.gauss(0, 0.05) for _ in range(COLS)]
                for _ in range(ROWS)]
    if name == "heavy_tail":  # 1% of weights x10 (outlier channels-ish)
        return [[rng.gauss(0, 0.05) * (10 if rng.random() < 0.01 else 1)
                 for _ in range(COLS)] for _ in range(ROWS)]
    if name == "laplace":
        def lap():
            u = rng.random() - 0.5
            return -0.035 * math.copysign(math.log(1 - 2 * abs(u)), u)
        return [[lap() for _ in range(COLS)] for _ in range(ROWS)]
    raise ValueError(name)


def int_rtn(m, bits):
    """Symmetric per-group RTN baseline; returns (decoded, bpw)."""
    qmax = 2 ** (bits - 1) - 1
    dec = []
    for row in m:
        out = []
        for i in range(0, COLS, GROUP):
            seg = row[i:i + GROUP]
            scale = fp16(max(abs(v) for v in seg) / qmax) or 1e-8
            out.extend(max(-qmax - 1, min(qmax, round(v / scale))) * scale
                       for v in seg)
        dec.append(out)
    bpw = bits + 16 / GROUP
    return dec, bpw


def relmse(m, dec):
    num = sum((a - b) ** 2 for ra, rb in zip(m, dec) for a, b in zip(ra, rb))
    den = sum(a * a for ra in m for a in ra)
    return num / den


def out_relmse(m, dec, xs):
    num = den = 0.0
    for x in xs:
        for ra, rb in zip(m, dec):
            ya = sum(a * b for a, b in zip(ra, x))
            yb = sum(a * b for a, b in zip(rb, x))
            num += (ya - yb) ** 2
            den += ya * ya
    return num / den


def main():
    rng = random.Random(20261218)
    xs = [[rng.gauss(0, 1) for _ in range(COLS)] for _ in range(16)]
    results = {"synthetic": True, "downloaded_bytes": 0,
               "rows": ROWS, "cols": COLS, "group": GROUP,
               "criterion": "ternary-mse weight relMSE < int2 relMSE "
                            "(gaussian) at fewer bpw",
               "scenarios": {}}
    for name in ("gaussian", "heavy_tail", "laplace"):
        m = scenario(name, random.Random(hash(name) & 0xFFFF))
        entry = {}
        for mode in ("absmean", "mse"):
            w = TernaryWeights.encode(m, group=GROUP, mode=mode,
                                      enabled=True)
            dec = [w.decode_row(r) for r in range(ROWS)]
            entry[f"ternary_{mode}"] = {
                "bpw": round(w.bits_per_weight(), 4),
                "stored_bytes": w.stored_bytes(),
                "sparsity": round(w.sparsity(), 4),
                "weight_relmse": relmse(m, dec),
                "output_relmse": out_relmse(m, dec, xs)}
        for bits in (2, 4):
            dec, bpw = int_rtn(m, bits)
            entry[f"int{bits}_rtn"] = {
                "bpw": round(bpw, 4), "weight_relmse": relmse(m, dec),
                "output_relmse": out_relmse(m, dec, xs)}
        results["scenarios"][name] = entry
    g = results["scenarios"]["gaussian"]
    results["verdict"] = (
        "PASS" if g["ternary_mse"]["weight_relmse"]
        < g["int2_rtn"]["weight_relmse"]
        and g["ternary_mse"]["bpw"] < g["int2_rtn"]["bpw"] else "FAIL")
    # Qwen2.5-7B geometry, formula only (not encoded/run): 7.61e9 params
    n = 7_610_000_000
    results["qwen25_7b_formula_only"] = {
        "params": n, "fp16_bytes": 2 * n,
        "ternary_bpw_group128": round(8 / 5 + 16 / 128, 4),
        "ternary_bytes_approx": int(n * (8 / 5 + 16 / 128) / 8)}
    with open("benchmark_ternary_weights.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
