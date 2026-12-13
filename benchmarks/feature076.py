"""Feature 076: true KV bytes/elem including quantization scales.

Features 072-075 quoted payload bytes/elem (int4 0.5, int8 1.0)
without the per-slice scale storage. A per-token FP16 scale over
dim 1024 adds 2/1024 B/elem; per-channel over 2048 tokens adds
2/2048; grouped int4 g128 adds 2/128 -- the grouped scheme's scale
overhead alone is 3% of payload. Outlier-split keeps FP16 channels
on top. This closes the accounting the 512 MB solver (069-071)
depends on. Synthetic/analytic only; does NOT approve G0.
"""
import json
from pathlib import Path


def true_bytes_per_elem(bits, group_size, scale_bytes=2):
    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    return bits / 8 + scale_bytes / group_size


def outlier_split_bytes(bits, keep_fraction, group_size):
    if not 0.0 <= keep_fraction < 1.0:
        raise ValueError("keep_fraction must be in [0, 1)")
    return (keep_fraction * 2.0
            + (1.0 - keep_fraction) * true_bytes_per_elem(bits, group_size))


def main():
    rows = [
        dict(scheme="per_token_int8", bytes_per_elem=true_bytes_per_elem(8, 1024)),
        dict(scheme="per_token_int4", bytes_per_elem=true_bytes_per_elem(4, 1024)),
        dict(scheme="per_channel_int4", bytes_per_elem=true_bytes_per_elem(4, 2048)),
        dict(scheme="grouped_int4_g128", bytes_per_elem=true_bytes_per_elem(4, 128)),
        dict(scheme="grouped_int4_g32", bytes_per_elem=true_bytes_per_elem(4, 32)),
        dict(scheme="outlier_split_int4_keep2pct",
             bytes_per_elem=outlier_split_bytes(4, 0.02, 1024)),
        dict(scheme="hadamard_int4", bytes_per_elem=true_bytes_per_elem(4, 1024)),
    ]
    # KV total at ctx2048, 24 layers x 2 (K+V) x 1024 dim, MB.
    elems = 2048 * 24 * 2 * 1024
    for r in rows:
        r["kv_mb_ctx2048"] = elems * r["bytes_per_elem"] / 1e6
    row = dict(results=rows, g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature076.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 076 results (true KV bytes/elem incl. scales)", "",
          "Payload plus FP16 scale storage per slice. Analytic only; "
          "does NOT approve G0.", ""]
    for r in rows:
        md.append(f"- {r['scheme']}: {r['bytes_per_elem']:.4f} B/elem, "
                  f"KV ctx2048 {r['kv_mb_ctx2048']:.1f} MB")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
