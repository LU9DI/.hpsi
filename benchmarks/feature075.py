"""Feature 075: Hadamard-rotated KV int4 quantization, synthetic.

Outlier channels dominate per-token int4 scales (features 072-074).
A normalized Walsh-Hadamard rotation per token spreads each outlier
channel's energy over all coordinates before quantization, so no
single coordinate sets a coarse scale; the inverse rotation after
dequantization restores the basis. Storage is unchanged int4
(0.5 B/elem); rotation is compute. Synthetic only; does NOT
approve G0.
"""
import json
from pathlib import Path

import numpy as np

from feature072 import metrics, quantize_dequant, synth_kv
from feature074 import outlier_split_dequant


def fwht(x):
    """Normalized Walsh-Hadamard transform along axis 1 (self-inverse)."""
    dim = x.shape[1]
    if dim & (dim - 1):
        raise ValueError("dim must be a power of two")
    y = x.astype(np.float64).copy()
    h = 1
    while h < dim:
        y = y.reshape(y.shape[0], -1, h * 2)
        a, b = y[:, :, :h].copy(), y[:, :, h:].copy()
        y[:, :, :h] = a + b
        y[:, :, h:] = a - b
        y = y.reshape(x.shape)
        h *= 2
    return y / np.sqrt(dim)


def hadamard_int4_dequant(x, bits=4):
    return fwht(quantize_dequant(fwht(x), bits, axis=1))


def main():
    x = synth_kv()
    rows = [
        dict(scheme="per_token_int4", bytes_per_elem=0.5,
             **metrics(x, quantize_dequant(x, 4, axis=1))),
        dict(scheme="outlier_split_int4_keep2pct", bytes_per_elem=0.53,
             **metrics(x, outlier_split_dequant(x, 4, 0.02))),
        dict(scheme="hadamard_int4", bytes_per_elem=0.5,
             **metrics(x, hadamard_int4_dequant(x, 4))),
        dict(scheme="hadamard_int8", bytes_per_elem=1.0,
             **metrics(x, hadamard_int4_dequant(x, 8))),
        dict(scheme="per_token_int8", bytes_per_elem=1.0,
             **metrics(x, quantize_dequant(x, 8, axis=1))),
    ]
    row = dict(shape=list(x.shape), results=rows, g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature075.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 075 results (Hadamard-rotated KV int4, synthetic)", "",
          "Normalized Hadamard rotation per token, int4 in rotated "
          "space, synthetic 2048x1024 KV with 1% outlier channels. "
          "Synthetic only; does NOT approve G0.", ""]
    for r in rows:
        md.append(f"- {r['scheme']}: rel L2 {r['rel_l2']:.4f}, "
                  f"cosine {r['cosine']:.6f}, "
                  f"{r['bytes_per_elem']:.4f} B/elem")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
