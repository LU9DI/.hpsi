"""Real-container lazy-loader RSS/resident measurement.

Pre-registered gate (docs/decisions/2026-12-17-kl-ood-rss-
preregistration.md): stream a container file through LazyLoader
(budget = payload/16 by default), two passes; streamed hash must be
identical to the uncached reader, peak resident cache bytes <=
budget, dense reconstructed bytes = 0. RSS (ru_maxrss) is reported,
not gated. The container is supplied on the command line and stays
outside Git; a missing file exits 2 and prints no numbers, so a
real RSS figure can only come from running this where a real
container exists. CI tests the harness on a synthetic container.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hpsi.loader import LazyLoader


def _rss_raw() -> int:
    # ru_maxrss is KiB on Linux, bytes on macOS; report raw + platform.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def measure(path: str | Path, budget_bytes: int | None = None) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"container not found: {path}")
    rss_before = _rss_raw()
    # Budget needs the payload size, which needs an open reader; open
    # once with a provisional 1-byte budget only to read the directory
    # (no payload read), then reopen with the real budget.
    with LazyLoader.open(path, budget_bytes=1) as probe:
        payload = sum(b.stored_length for b in probe.reader.blocks)
        tensors = [t.name for t in probe.reader.tensors]
        blocks = len(probe.reader.blocks)
    budget = budget_bytes if budget_bytes is not None else max(1, payload // 16)
    passes = []
    with LazyLoader.open(path, budget_bytes=budget) as loader:
        for _ in range(2):
            digest = hashlib.sha256()
            before = loader.stats().bytes_read
            for _name, _idx, data in loader.iter_layers(tensors):
                digest.update(data)
            s = loader.stats()
            passes.append({
                "sha256": digest.hexdigest(),
                "bytes_read": s.bytes_read - before,
                "peak_resident_bytes": s.peak_resident_bytes,
                "evictions": s.evictions,
                "bypasses": s.bypasses,
            })
        rss_after_stream = _rss_raw()
        expected = hashlib.sha256()
        for name in tensors:
            for block in loader.reader.iter_tensor_blocks(name):
                expected.update(block)
        stats = loader.stats()
    result = {
        "container": str(path),
        "container_bytes": path.stat().st_size,
        "tensors": len(tensors),
        "blocks": blocks,
        "payload_bytes": payload,
        "budget_bytes": budget,
        "budget_fraction_of_payload": budget / payload if payload else None,
        "passes": passes,
        "hash_identical": all(
            p["sha256"] == expected.hexdigest() for p in passes),
        "hits": stats.hits,
        "dense_reconstructed_bytes": stats.dense_reconstructed_bytes,
        "rss_maxrss_before": rss_before,
        "rss_maxrss_after_stream": rss_after_stream,
        "platform": sys.platform,
    }
    result["gate_pass"] = bool(
        result["hash_identical"]
        and all(p["peak_resident_bytes"] <= budget for p in passes)
        and stats.dense_reconstructed_bytes == 0)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("container", help="path to a .hpsi container file")
    parser.add_argument("--budget-bytes", type=int, default=None,
                        help="cache budget (default: payload/16)")
    args = parser.parse_args(argv)
    try:
        result = measure(args.container, args.budget_bytes)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    print("GATE:", "PASS" if result["gate_pass"] else "FAIL")
    return 0 if result["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
