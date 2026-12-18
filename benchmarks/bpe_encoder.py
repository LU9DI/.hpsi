"""Synthetic evidence for the byte-level BPE encoder. No downloads."""

import json
import time

from hpsi.bpe_encoder import BPEEncoder

MERGES = [
    (b"h", b"e"), (b"he", b"l"), (b"hel", b"l"), (b"hell", b"o"),
    (b" ", b"w"), (b" w", b"o"), (b" wo", b"r"), (b" wor", b"l"),
    (b" worl", b"d"), (b"hello", b" world"), (b"hello world", b" "),
]


def main() -> None:
    vocab = {bytes([b]): b for b in range(256)}
    for a, b in MERGES:
        vocab.setdefault(a + b, len(vocab))
    enc = BPEEncoder(vocab, MERGES, {"<|endoftext|>": 100000})

    text = "hello world " * 8192  # 98,304 bytes synthetic
    start = time.perf_counter()
    ids, stats = enc.encode_with_stats(text)
    elapsed = time.perf_counter() - start

    # Exactness check: decode via inverse vocab must reproduce the input.
    inv = {i: p for p, i in vocab.items()}
    assert b"".join(inv[i] for i in ids) == text.encode("utf-8")

    print(json.dumps({
        "evidence": "synthetic",
        "downloaded_bytes": 0,
        "vocab_size": enc.vocab_size,
        "merge_count": enc.merge_count,
        "input_bytes": stats.input_bytes,
        "token_count": stats.token_count,
        "merges_applied": stats.merges_applied,
        "bytes_per_token": stats.bytes_per_token,
        "roundtrip_exact": True,
        "seconds_single_run": round(elapsed, 6),
    }, indent=2))


if __name__ == "__main__":
    main()
