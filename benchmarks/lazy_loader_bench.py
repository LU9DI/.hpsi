"""Cold/warm lazy-loader measurement: bytes read, resident bound, RSS.

Synthetic container (code-path measurement only, never quality
evidence). Prints JSON; RSS is ru_maxrss delta in KiB (Linux).
"""
import hashlib
import io
import json
import resource

from hpsi.lazy import LazyBlockCache
from hpsi.reader import HpsiReader
from hpsi.writer import TensorInput, build_container

LAYERS, LAYER_BYTES, BLOCK, BUDGET = 32, 256 * 1024, 64 * 1024, 1024 * 1024


def rss_kib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def main():
    tensors = [
        TensorInput(f"layer{i}.weight", (LAYER_BYTES,), "u8",
                    bytes((i + j) % 251 for j in range(LAYER_BYTES)))
        for i in range(LAYERS)
    ]
    blob = build_container(tensors, block_size=BLOCK)
    reader = HpsiReader(io.BytesIO(blob))
    names = [t.name for t in reader.tensors]
    cache = LazyBlockCache(reader, BUDGET)
    base = rss_kib()
    digest = hashlib.sha256()
    for _n, _i, d in cache.iter_layers(names):
        digest.update(d)
    cold = cache.stats()
    for _n, _i, d in cache.iter_layers(names):
        pass
    warm = cache.stats()
    print(json.dumps({
        "container_bytes": len(blob),
        "budget_bytes": BUDGET,
        "cold_bytes_read": cold.bytes_read,
        "warm_bytes_read_delta": warm.bytes_read - cold.bytes_read,
        "peak_resident_bytes": warm.peak_resident_bytes,
        "evictions": warm.evictions,
        "dense_reconstructed_bytes": warm.dense_reconstructed_bytes,
        "rss_peak_delta_kib": rss_kib() - base,
        "sha256": digest.hexdigest(),
    }, indent=2))


if __name__ == "__main__":
    main()
