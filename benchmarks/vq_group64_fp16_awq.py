"""Evidencia sintetica do pre-registro grupo64+fp16 / AWQ (sem download).

Limiares fixados antes em
docs/decisions/2026-12-18-vq-group64-fp16-awq-preregistration.md.
Escreve results/vq_group64_fp16_awq_20261218.json.
"""
import json
from pathlib import Path

import numpy as np

from hpsi.vq_group_scale import decode, encode

M, N, HELDOUT = 512, 1024, 256
VARIANTS = {
    "base_g128_fp32": dict(group=128, scale_dtype=np.float32),
    "g64_fp16": dict(group=64, scale_dtype=np.float16),
    "g128_fp16": dict(group=128, scale_dtype=np.float16),
    "awq_g128_fp32": dict(group=128, scale_dtype=np.float32, awq=True),
}


def make_case(name, seed):
    rng = np.random.default_rng(seed)
    a = np.exp(rng.normal(0, 1.0, N))  # momentos lognormal sigma=1
    w = rng.normal(0, 0.05, (M, N)).astype(np.float32)
    if name == "colscale":
        w = (w * np.exp(rng.normal(0, 0.7, N))[None, :]).astype(np.float32)
    elif name == "outlier":
        a[rng.choice(N, N // 100, replace=False)] *= 20.0
    elif name == "blockscale":
        bs = np.exp(rng.normal(0, 0.5, (M, N // 128)))
        w = (w.reshape(M, N // 128, 128) * bs[:, :, None]).reshape(M, N)
        w = w.astype(np.float32)
    elif name != "iid":
        raise ValueError(name)
    x = (rng.normal(0, 1, (HELDOUT, N)) * a[None, :]).astype(np.float32)
    return w, a, x


def metrics(w, recon, x):
    y, yh = x @ w.T, x @ recon.T
    return {
        "heldout_rel_mse": float(((y - yh) ** 2).sum() / (y ** 2).sum()),
        "heldout_cosine": float((y * yh).sum()
                                / np.sqrt((y ** 2).sum() * (yh ** 2).sum())),
        "weight_rel_mse": float(((w - recon) ** 2).sum() / (w ** 2).sum()),
    }


cases, ratios = [], {v: [] for v in VARIANTS if v != "base_g128_fp32"}
for i, name in enumerate(["iid", "colscale", "outlier", "blockscale"]):
    w, a, x = make_case(name, seed=20261218 + i)
    entry = {"case": name, "variants": {}}
    for vname, kw in VARIANTS.items():
        enc = encode(w, a, seed=777 + i, **kw)
        entry["variants"][vname] = {**metrics(w, decode(enc, w.shape), x),
                                    "bytes": enc.byte_plan(),
                                    "weighted_rel_mse_calib":
                                        enc.weighted_rel_mse}
    base = entry["variants"]["base_g128_fp32"]["heldout_rel_mse"]
    for vname in ratios:
        r = entry["variants"][vname]["heldout_rel_mse"] / base
        entry["variants"][vname]["heldout_ratio_vs_base"] = r
        ratios[vname].append(r)
    cases.append(entry)
    print(name, {v: round(entry["variants"][v]["heldout_ratio_vs_base"], 4)
                 for v in ratios})

summary = {v: {"mean_ratio": float(np.mean(r)), "max_ratio": float(np.max(r))}
           for v, r in ratios.items()}
verdict = {
    "g64_fp16_pass": bool(summary["g64_fp16"]["mean_ratio"] <= 0.90
                          and summary["g64_fp16"]["max_ratio"] <= 1.02),
    "awq_pass": bool(summary["awq_g128_fp32"]["mean_ratio"] <= 0.90
                     and summary["awq_g128_fp32"]["max_ratio"] <= 1.05),
    "g128_fp16_pass": bool(summary["g128_fp16"]["mean_ratio"] <= 1.01
                           and summary["g128_fp16"]["max_ratio"] <= 1.01),
}
out = {"synthetic": True, "downloaded_bytes": 0, "shape": [M, N],
       "heldout_samples": HELDOUT, "cases": cases, "summary": summary,
       "verdict": verdict,
       "preregistration":
           "docs/decisions/2026-12-18-vq-group64-fp16-awq-preregistration.md"}
path = Path(__file__).parent / "results" / "vq_group64_fp16_awq_20261218.json"
path.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps({"summary": summary, "verdict": verdict}, indent=2))
