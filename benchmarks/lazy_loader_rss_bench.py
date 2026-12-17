"""Synthetic lazy-loader RSS/resident measurement (NOT G0/model evidence).

Pre-registered gate (docs/decisions/2026-12-17-lazy-loader-wiring-
preregistration.md, written before this bench was run): streamed
bytes hash-identical to the uncached reader, peak resident cache
bytes <= budget (512 KiB = 1/16 of payload) on every pass, repeated
exact-range read with a fitting working set reads zero additional
payload bytes, dense reconstructed bytes = 0. RSS (ru_maxrss) is
reported, not gated. The pinned model fixture stays outside Git, so
no perplexity number is claimed: byte-identity makes downstream
output identical by construction.
"""

from __future__ import annotations

import hashlib
import io
import json
import resource
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hpsi.loader import LazyLoader
from hpsi.reader import HpsiReader
from hpsi.writer import TensorInput, build_container

LAYERS = 32
LAYER_BYTES = 256 * 1024
BLOCK = 64 * 1024
BUDGET = 512 * 1024


def rss_kib() -> int:
    # ru_maxrss is KiB on Linux, bytes on macOS; report raw + platform.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def main() -> int:
    tensors = [
        TensorInput(
            name=f"layer{i}.weight",
            shape=(LAYER_BYTES,),
            dtype="u8",
            data=bytes((i * 37 + j) % 251 for j in range(LAYER_BYTES)),
        )
        for i in range(LAYERS)
    ]
    blob = build_container(tensors, block_size=BLOCK)
    reader = HpsiReader(io.BytesIO(blob))
    names = [t.name for t in reader.tensors]
    payload = sum(b.stored_length for b in reader.blocks)
    expected = hashlib.sha256()
    for n in names:
        expected.update(reader.read_tensor(n))

    rss_before = rss_kib()
    loader = LazyLoader(reader, budget_bytes=BUDGET)
    passes = []
    for _ in range(2):
        digest = hashlib.sha256()
        before = loader.stats().bytes_read
        for _name, _idx, data in loader.iter_layers(names):
            digest.update(data)
        s = loader.stats()
        passes.append({
            "hash_identical": digest.hexdigest() == expected.hexdigest(),
            "bytes_read": s.bytes_read - before,
            "peak_resident_bytes": s.peak_resident_bytes,
            "evictions": s.evictions,
        })
    # Exact-range working set that fits the budget: warm reads are free.
    loader.read_range(names[0], 1000, 200000)
    before = loader.stats().bytes_read
    loader.read_range(names[0], 1000, 200000)
    warm_range_extra = loader.stats().bytes_read - before
    s = loader.stats()
    result = {
        "synthetic": True,
        "layers": LAYERS,
        "payload_bytes": payload,
        "budget_bytes": BUDGET,
        "budget_fraction_of_payload": BUDGET / payload,
        "passes": passes,
        "warm_range_extra_bytes_read": warm_range_extra,
        "hits": s.hits,
        "dense_reconstructed_bytes": s.dense_reconstructed_bytes,
        "rss_maxrss_before": rss_before,
        "rss_maxrss_after": rss_kib(),
        "platform": sys.platform,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    ok = (
        all(p["hash_identical"] for p in passes)
        and all(p["peak_resident_bytes"] <= BUDGET for p in passes)
        and warm_range_extra == 0
        and s.dense_reconstructed_bytes == 0
    )
    print("GATE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
