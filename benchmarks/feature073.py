"""Feature 073: grouped-int4 KV quantization error, synthetic.

Feature071 forces int4 KV at 512 MB/ctx4096; Feature072 showed plain
per-token int4 destroys the synthetic KV tensor (rel L2 15.3%).
This measures per-token grouped int4 (FP16 scale per group of
32/64/128 channels), reporting error and true bytes/elem including
scale overhead, on the identical synthetic tensor. Synthetic only;
does NOT approve G0.
"""
import json
from pathlib import Path

import numpy as np

from feature072 import metrics, quantize_dequant, synth_kv


def grouped_quantize_dequant(x, bits, group):
    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    if group <= 0 or x.shape[1] % group:
        raise ValueError("group must divide dim")
    qmax = 2 ** (bits - 1) - 1
    grouped = x.reshape(x.shape[0], x.shape[1] // group, group)
    scale = np.max(np.abs(grouped), axis=2, keepdims=True) / qmax
    scale = np.where(scale == 0, 1.0, scale)
    q = np.clip(np.round(grouped / scale), -qmax, qmax)
    return (q * scale).reshape(x.shape)


def bytes_per_elem(bits, group):
    return bits / 8 + 2.0 / group  # FP16 scale amortized per group


def main():
    x = synth_kv()
    rows = [dict(scheme="per_token_int4", group=None,
                 bytes_per_elem=0.5,
                 **metrics(x, quantize_dequant(x, 4, axis=1)))]
    for group in (128, 64, 32):
        rows.append(dict(scheme=f"grouped_int4_g{group}", group=group,
                         bytes_per_elem=bytes_per_elem(4, group),
                         **metrics(x, grouped_quantize_dequant(x, 4, group))))
    row = dict(shape=list(x.shape), results=rows, g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature073.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 073 results (grouped-int4 KV, synthetic)", "",
          "Grouped int4 vs per-token int4 on synthetic 2048x1024 KV "
          "with 1% outlier channels. Synthetic only; does NOT "
          "approve G0.", ""]
    for r in rows:
        md.append(f"- {r['scheme']}: rel L2 {r['rel_l2']:.4f}, "
                  f"cosine {r['cosine']:.6f}, "
                  f"{r['bytes_per_elem']:.4f} B/elem incl. scales")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
