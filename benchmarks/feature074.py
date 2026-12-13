"""Feature 074: outlier-channel split KV quantization, synthetic.

Feature073 showed grouped int4 does not rescue the synthetic KV
tensor: 1% outlier channels dominate every group they touch. The
standard alternative is to keep the outlier channels themselves in
FP16 and quantize the rest int4 per-token. This measures that split
(top-k channels by max abs kept exact, k = 1%/2%/4% of dim) and its
true bytes/elem on the identical synthetic tensor. Synthetic only;
does NOT approve G0.
"""
import json
from pathlib import Path

import numpy as np

from feature072 import metrics, quantize_dequant, synth_kv


def outlier_split_dequant(x, bits, keep_fraction):
    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    if not 0.0 <= keep_fraction < 1.0:
        raise ValueError("keep_fraction must be in [0, 1)")
    dim = x.shape[1]
    keep = int(round(dim * keep_fraction))
    if not keep:
        return quantize_dequant(x, bits, axis=1)
    strength = np.max(np.abs(x), axis=0)
    idx = np.argsort(strength)[-keep:]
    mask = np.ones(dim, dtype=bool)
    mask[idx] = False
    y = x.copy()
    # Scale from the quantized channels only: including the kept
    # outliers in the per-token scale would leave the rest coarse.
    y[:, mask] = quantize_dequant(x[:, mask], bits, axis=1)
    return y


def bytes_per_elem(bits, keep_fraction):
    return keep_fraction * 2.0 + (1.0 - keep_fraction) * bits / 8


def main():
    x = synth_kv()
    rows = [dict(scheme="per_token_int4", keep_fraction=0.0,
                 bytes_per_elem=0.5,
                 **metrics(x, quantize_dequant(x, 4, axis=1)))]
    for frac in (0.01, 0.02, 0.04):
        rows.append(dict(
            scheme=f"outlier_split_int4_keep{int(frac * 100)}pct",
            keep_fraction=frac,
            bytes_per_elem=bytes_per_elem(4, frac),
            **metrics(x, outlier_split_dequant(x, 4, frac))))
    row = dict(shape=list(x.shape), results=rows, g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature074.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 074 results (outlier-split KV, synthetic)", "",
          "Outlier channels kept FP16, rest int4 per-token, synthetic "
          "2048x1024 KV with 1% outlier channels. Synthetic only; "
          "does NOT approve G0.", ""]
    for r in rows:
        md.append(f"- {r['scheme']}: rel L2 {r['rel_l2']:.4f}, "
                  f"cosine {r['cosine']:.6f}, "
                  f"{r['bytes_per_elem']:.4f} B/elem")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
