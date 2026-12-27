"""KV cache streaming: K/V as MemoryCore blocks under a byte budget.

Appended K/V rows are packed ``chunk_tokens`` at a time into blocks in
an append-only :class:`FileBlockSource` (CRC32+SHA256 per block) and
served through :class:`MemoryCore`, so the resident KV never exceeds
the budget: cold chunks are LRU-evicted and reloaded from file on
demand, bit for bit (raw bytes are stored verbatim; no quantization,
no compression, no dtype conversion). Rows are opaque bytes of a fixed
width per cache (e.g. ``heads * head_dim * dtype_width``), so any
dtype/layout the caller uses round-trips exactly.

Honesty notes: append-only (no in-place token rewrite); the not yet
flushed tail chunk lives outside the budget and is reported as
``buffered_bytes`` (bounded by one chunk per layer). No gate claim.
"""
from __future__ import annotations

import time

from .memory_core import FileBlockSource, MemoryCore


class KVStream:
    """Budgeted, evicting, exact-reload KV cache over MemoryCore."""

    def __init__(self, path, *, row_bytes: int, budget_bytes: int,
                 chunk_tokens: int = 16):
        if row_bytes <= 0 or chunk_tokens <= 0:
            raise ValueError("row_bytes/chunk_tokens must be > 0")
        if 2 * row_bytes * chunk_tokens > budget_bytes:
            raise ValueError("one KV chunk must fit the budget")
        self.row_bytes = int(row_bytes)
        self.chunk_tokens = int(chunk_tokens)
        self.source = FileBlockSource(path)
        self.core = MemoryCore(self.source, budget_bytes)
        self._pending = {}    # layer -> [k_rows, v_rows] not yet flushed
        self._chunks = {}     # layer -> [block_id, ...] in token order
        self._lengths = {}    # layer -> tokens appended
        self.reloads = 0      # chunk re-reads after an eviction
        self._seen_blocks = set()

    def close(self):
        self.source.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def buffered_bytes(self):
        return sum(len(k) + len(v) for ks, vs in
                   ((p[0], p[1]) for p in self._pending.values())
                   for k, v in zip(ks, vs))

    def length(self, layer: int) -> int:
        return self._lengths.get(layer, 0)

    def append(self, layer: int, k_row: bytes, v_row: bytes):
        """Append one token's K and V rows (exact raw bytes)."""
        if len(k_row) != self.row_bytes or len(v_row) != self.row_bytes:
            raise ValueError(
                f"K/V rows must be {self.row_bytes}B, got "
                f"{len(k_row)}/{len(v_row)}")
        pending = self._pending.setdefault(layer, ([], []))
        pending[0].append(bytes(k_row))
        pending[1].append(bytes(v_row))
        self._lengths[layer] = self.length(layer) + 1
        if len(pending[0]) >= self.chunk_tokens:
            self.flush(layer)

    def flush(self, layer: int | None = None):
        """Pack pending rows into blocks (all layers when layer=None)."""
        for lyr in ([layer] if layer is not None
                    else list(self._pending)):
            ks, vs = self._pending.get(lyr, ([], []))
            if not ks:
                continue
            block = b"".join(ks) + b"".join(vs)
            bid = self.source.add_block(block)
            self._chunks.setdefault(lyr, []).append(bid)
            self._pending[lyr] = ([], [])

    def _chunk(self, layer: int, index: int):
        bid = self._chunks[layer][index]
        misses_before = self.core.telemetry.misses
        data = self.core.get(bid)  # evicted chunks reload + verify here
        if self.core.telemetry.misses > misses_before:
            if bid in self._seen_blocks:
                self.reloads += 1
            self._seen_blocks.add(bid)
        rows = len(data) // (2 * self.row_bytes)
        split = rows * self.row_bytes
        return data[:split], data[split:]

    def get(self, layer: int, start: int = 0, end: int | None = None):
        """Exact (K_bytes, V_bytes) for tokens [start, end) of a layer."""
        self.flush(layer)
        total = self.length(layer)
        end = total if end is None else end
        if not 0 <= start <= end <= total:
            raise ValueError(f"range [{start},{end}) outside [0,{total})")
        k_out, v_out = [], []
        for index in range(start // self.chunk_tokens,
                           (end - 1) // self.chunk_tokens + 1) if end else []:
            k_chunk, v_chunk = self._chunk(layer, index)
            lo = max(start, index * self.chunk_tokens) \
                - index * self.chunk_tokens
            hi = min(end, (index + 1) * self.chunk_tokens) \
                - index * self.chunk_tokens
            k_out.append(k_chunk[lo * self.row_bytes:hi * self.row_bytes])
            v_out.append(v_chunk[lo * self.row_bytes:hi * self.row_bytes])
        return b"".join(k_out), b"".join(v_out)

    def metrics(self, *, tokens: int | None = None):
        """Telemetry snapshot; bytes/token only with a real denominator."""
        snap = self.core.telemetry.snapshot()
        total_tokens = sum(self._lengths.values())
        return {
            "layers": len(self._lengths),
            "tokens_cached": total_tokens,
            "row_bytes": self.row_bytes,
            "chunk_tokens": self.chunk_tokens,
            "kv_payload_bytes": 2 * self.row_bytes * total_tokens,
            "buffered_bytes": self.buffered_bytes,
            "resident_bytes": self.core.resident_bytes,
            "peak_resident_bytes": snap["peak_resident_bytes"],
            "budget_bytes": self.core.budget,
            "bytes_read": snap["bytes_read"],
            "bytes_per_token": (round(snap["bytes_read"] / tokens, 3)
                                if tokens else None),
            "hits": snap["hits"], "misses": snap["misses"],
            "evictions": snap["evictions"], "reloads": self.reloads,
            "latency_p50_s": snap["latency_p50_s"],
            "latency_p95_s": snap["latency_p95_s"],
            "latency_p99_s": snap["latency_p99_s"],
        }


def benchmark(path, *, layers=4, tokens=256, row_bytes=512,
              chunk_tokens=16, budget_bytes=64 << 10, seed=5):
    """Append then re-read a KV cache larger than budget; exactness is
    checked by the caller/tests, here we only measure."""
    import random
    rng = random.Random(seed)
    rows = {(layer, t): (rng.randbytes(row_bytes), rng.randbytes(row_bytes))
            for layer in range(layers) for t in range(tokens)}
    t0 = time.perf_counter()
    with KVStream(path, row_bytes=row_bytes, budget_bytes=budget_bytes,
                  chunk_tokens=chunk_tokens) as kv:
        for t in range(tokens):
            for layer in range(layers):
                kv.append(layer, *rows[(layer, t)])
        exact = True
        # Two full read passes: the second reloads evicted chunks.
        for _pass in range(2):
            for layer in range(layers):
                k, v = kv.get(layer)
                exact &= k == b"".join(rows[(layer, t)][0]
                                       for t in range(tokens))
                exact &= v == b"".join(rows[(layer, t)][1]
                                       for t in range(tokens))
        wall = time.perf_counter() - t0
        out = kv.metrics(tokens=tokens)
    out.update({"wall_s": round(wall, 6), "exact": exact,
                "tokens_per_second": round(tokens / wall, 3) if wall else None})
    return out
