"""Feature 072: G0 KV-quantization error, synthetic KV tensors.

Feature071 showed 512 MB at ctx2048 forces int8 KV (FP16 does not
fit beside the 359 MB tied weights). This measures whether that
forced precision actually preserves the KV tensor: symmetric
per-token int8/int4 quantization of a synthetic one-layer K/V
(2048x1024, Gaussian with 1% outlier channels at 10x scale, the
regime where naive KV quantization degrades), plus per-channel
quantization for comparison. Synthetic only, no real model KV was
measured, and this does NOT approve G0.
"""
import json
from pathlib import Path

import numpy as np

SEED = 20261213
TOKENS, DIM = 2048, 1024


def synth_kv(seed=SEED, tokens=TOKENS, dim=DIM):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((tokens, dim), dtype=np.float64)
    outliers = rng.choice(dim, size=max(1, dim // 100), replace=False)
    x[:, outliers] *= 10.0
    return x


def quantize_dequant(x, bits, axis):
    """Symmetric quantization, scale per slice along `axis` kept dims."""
    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    qmax = 2 ** (bits - 1) - 1
    keep = tuple(i for i in range(x.ndim) if i != axis)
    scale = np.max(np.abs(x), axis=keep, keepdims=True) / qmax
    scale = np.where(scale == 0, 1.0, scale)
    q = np.clip(np.round(x / scale), -qmax, qmax)
    return q * scale


def metrics(x, y):
    rel = float(np.linalg.norm(y - x) / np.linalg.norm(x))
    cos = float(np.sum(x * y) / (np.linalg.norm(x) * np.linalg.norm(y)))
    return dict(rel_l2=rel, cosine=cos)


def main():
    x = synth_kv()
    rows = []
    for bits in (8, 4):
        for name, axis in (("per_token", 1), ("per_channel", 0)):
            rows.append(dict(bits=bits, scheme=name,
                             bytes_per_elem=bits / 8,
                             **metrics(x, quantize_dequant(x, bits, axis))))
    row = dict(shape=[TOKENS, DIM], seed=SEED, outlier_channels=DIM // 100,
               results=rows, g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature072.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 072 results (G0 KV-quantization error, synthetic)", "",
          "Symmetric KV quantization error on synthetic 2048x1024 K/V "
          "with 1% outlier channels. Synthetic only; does NOT approve G0.", ""]
    for r in rows:
        md.append(f"- int{r['bits']} {r['scheme']}: rel L2 "
                  f"{r['rel_l2']:.4f}, cosine {r['cosine']:.6f}")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
