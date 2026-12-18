"""Synthetic, labelled benchmark. No weights, downloaded_bytes=0.

Scenario: a long local generation (assumed geometry, not a measured
model: 28 layers, KV dim 512/layer = 4 KV heads x 128) checkpointed
periodically. Full checkpoint vs append-only delta write sizes, exact
resume check, corruption detection, and the honest negative: a full
checkpoint is as large as the KV cache itself -- this buys avoiding
prefill recompute / session swap-out, not smaller memory.
"""
import json
import random
import struct

from hpsi.generation_checkpoint import (
    GenerationCheckpointCodec, GenerationCheckpointError, GenerationState,
    byte_plan,
)


def make_state(seq, layers, dim, seed=7):
    rng = random.Random(seed)
    def rows():
        return tuple(tuple(struct.unpack("<f", struct.pack("<f", rng.gauss(0, 1)))[0]
                           for _ in range(dim)) for _ in range(seq))
    return GenerationState(
        token_ids=tuple(rng.randrange(151936) for _ in range(seq)),
        position=seq, layers=tuple((rows(), rows()) for _ in range(layers)),
        rng_state=42)


def extend(state, extra, seed=99):
    rng = random.Random(seed)
    dim = len(state.layers[0][0][0])
    def more():
        return tuple(tuple(struct.unpack("<f", struct.pack("<f", rng.gauss(0, 1)))[0]
                           for _ in range(dim)) for _ in range(extra))
    return GenerationState(
        token_ids=state.token_ids + tuple(rng.randrange(151936) for _ in range(extra)),
        position=state.position + extra,
        layers=tuple((k + more(), v + more()) for k, v in state.layers),
        rng_state=43)


def main():
    # Small real encode/decode (synthetic tensors); big geometry is formula only.
    codec = GenerationCheckpointCodec(enabled=True, dtype="fp16")
    base = make_state(seq=512, layers=4, dim=128)
    new = extend(base, extra=64)
    full = codec.encode(new)
    delta = codec.encode_delta(base, new)
    resumed = codec.apply_delta(codec.decode(codec.encode(base)), delta)
    exact_tokens = resumed.token_ids == new.token_ids
    corrupt = bytearray(full)
    corrupt[len(corrupt) // 2] ^= 0xFF
    try:
        codec.decode(bytes(corrupt))
        corruption_detected = False
    except GenerationCheckpointError:
        corruption_detected = True

    assumed = byte_plan(28, 8192, 512, "fp16")     # assumed geometry, labelled
    assumed_delta = byte_plan(28, 64, 512, "fp16")
    result = {
        "evidence": "synthetic, labelled; no model, no weights",
        "downloaded_bytes": 0,
        "synthetic_shape": {"layers": 4, "dim": 128, "base_seq": 512, "added": 64},
        "full_checkpoint_bytes": len(full),
        "delta_checkpoint_bytes": len(delta),
        "delta_fraction_of_full": len(delta) / len(full),
        "resume_tokens_exact": exact_tokens,
        "corruption_detected": corruption_detected,
        "assumed_geometry_formula_only": {
            "layers": 28, "kv_dim_per_layer": 512, "seq": 8192, "dtype": "fp16",
            "full_payload_bytes": assumed["payload_bytes"],
            "bytes_per_token": assumed["bytes_per_token"],
            "delta_64_tokens_payload_bytes": assumed_delta["payload_bytes"],
        },
        "honest_negative": (
            "full checkpoint ~= KV cache size (assumed geometry: "
            f"{assumed['payload_bytes']} B at 8192 tokens); saves prefill "
            "recompute and enables swap-out, does not shrink resident KV; "
            "fp16 mode is not bit-identical (certificate in header)"),
        "dense_materialized": 0,
        "verdict": "PASSOU" if (exact_tokens and corruption_detected
                                and len(delta) < len(full) // 4) else "FALHOU",
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    with open("benchmark_generation_checkpoint.json", "w") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
