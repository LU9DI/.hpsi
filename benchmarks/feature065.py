"""Feature 065: G0 KV-cache/context evidence, analytic 410m shapes.

062-064 measured encoded weights, encode and decode of the linears
plus embedding/head. None counted the KV cache, which at inference
is resident memory on top of the weights and grows with context:
for 24 layers x 1024 hidden, FP16 K+V is 98,304 bytes/token, so a
2048-token context adds ~201 MB and 8192 adds ~805 MB -- more than
the whole encoded model (359 MB tied, feature064). This slice makes
that term explicit per context length, with FP16 and int8 KV, so
the G0 memory claim cannot silently omit it. Analytic/synthetic
only; it does NOT approve G0 and no KV quantization is implemented
or claimed here.
"""
import json
from pathlib import Path

LAYERS, HIDDEN = 24, 1024
CONTEXTS = (512, 1024, 2048, 4096, 8192)


def kv_bytes(context, *, layers=LAYERS, hidden=HIDDEN, bytes_per_elem=2):
    """Resident KV-cache bytes: K and V, every layer, every token."""
    if context <= 0 or layers <= 0 or hidden <= 0 or bytes_per_elem <= 0:
        raise ValueError("context/layers/hidden/bytes_per_elem must be positive")
    return 2 * layers * context * hidden * bytes_per_elem


def main():
    base = json.loads((Path(__file__).parent / "results" /
                       "feature064.json").read_text())
    weights = base["whole_model_tied_bytes"]
    rows = []
    for ctx in CONTEXTS:
        fp16 = kv_bytes(ctx)
        int8 = kv_bytes(ctx, bytes_per_elem=1)
        rows.append(dict(
            context=ctx,
            kv_fp16_bytes=fp16,
            kv_int8_bytes=int8,
            resident_tied_fp16_kv_bytes=weights + fp16,
            resident_tied_int8_kv_bytes=weights + int8,
            kv_fp16_over_weights=fp16 / weights,
        ))
    row = dict(layers=LAYERS, hidden=HIDDEN,
               kv_fp16_bytes_per_token=kv_bytes(1),
               weights_tied_bytes=weights,
               contexts=rows, g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature065.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 065 results (G0 KV-cache/context, analytic 410m)", "",
          "24 layers x 1024 hidden; KV = K+V resident per token. "
          "Analytic only, no KV quantization implemented; does NOT "
          "approve G0.", "",
          f"- KV FP16: {kv_bytes(1)/1024:.0f} KiB/token; "
          f"encoded weights tied {weights/1e6:.1f} MB"]
    for r in rows:
        md.append(
            f"- ctx {r['context']}: KV FP16 {r['kv_fp16_bytes']/1e6:.1f} MB "
            f"({r['kv_fp16_over_weights']:.2f}x weights), resident "
            f"{r['resident_tied_fp16_kv_bytes']/1e6:.1f} MB; "
            f"int8 KV resident {r['resident_tied_int8_kv_bytes']/1e6:.1f} MB")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
