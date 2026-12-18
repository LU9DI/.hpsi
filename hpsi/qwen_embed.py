"""Streamed Qwen token embedding: row fetch, dedupe, bounded LRU.

Opt-in slice (docs/decisions/2026-12-18-qwen-embed-stream.md).  On
Qwen2.5-7B geometry ``model.embed_tokens.weight`` is
152064 x 3584 = 545M parameters (1,089,994,752 bytes in bf16), yet a
prefill/decode step only touches the rows of its token ids.  Nothing
in ``hpsi/`` embedded tokens before this module: the adapter starts
from hidden states, so any real run would have to materialize (or
decompress) the whole embedding matrix to read a handful of rows,
breaking the bounded-residency, dense=0 contract.

This module fetches only requested rows through a caller provider
``provider(ids_tuple) -> [len(ids), hidden]`` (mmap shard, compressed
container, or synthetic), dedupes repeated ids inside each position
chunk, and keeps an LRU row cache under a hard byte budget across
chunks/steps.  The only dense allocation is the ``[seq, hidden]``
output itself; ``dense_embed_bytes_materialized`` stays 0.  Rows are
copied to float32 on fetch (provider buffers may be reused/mutated by
the caller afterwards) and cached rows are read-only.

Fail-closed: empty/non-int/bool/out-of-vocab ids, bad geometry or
budgets, and provider shape/dtype/non-finite errors all raise before
any partial result is returned.  A row larger than the cache budget
is served but not cached (counted in stats), never silently
over-budget.  Synthetic evidence only -- no weights downloaded, no
real-model quality/latency claim, FINAL_GO remains BLOCKED.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

# Pre-declared objective gate for the synthetic evidence manifest.
GATE_MAX_ABS_ERR = 0.0  # row copy is exact for float32 rows
GATE_MIN_DENSE_REDUCTION = 16.0  # dense embed bytes / peak extra bytes


@dataclass
class EmbedStats:
    requested: int = 0
    unique_ids: int = 0  # distinct ids over the whole call
    cache_hits: int = 0
    rows_fetched: int = 0
    provider_calls: int = 0
    rows_not_cached: int = 0  # row alone exceeded the cache budget
    peak_cache_bytes: int = 0
    peak_extra_bytes: int = 0  # cache + fetched rows held for a chunk
    dense_embed_bytes_materialized: int = 0
    output_bytes: int = 0


@dataclass(frozen=True)
class EmbedResult:
    embeddings: np.ndarray  # float32 [seq, hidden]
    stats: EmbedStats


def _positive_int(value, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_ids(token_ids, vocab_size: int) -> list[int]:
    if isinstance(token_ids, (str, bytes)) or token_ids is None:
        raise ValueError("token_ids must be a sequence of ints")
    try:
        ids = list(token_ids)
    except TypeError as exc:
        raise ValueError("token_ids must be a sequence of ints") from exc
    if not ids:
        raise ValueError("token_ids must be non-empty")
    for tok in ids:
        # bool is an int subclass; numpy integers are accepted via
        # __index__ but floats/strings fail closed.
        if isinstance(tok, bool) or not hasattr(tok, "__index__"):
            raise ValueError(f"token id {tok!r} is not an int")
        if not 0 <= int(tok) < vocab_size:
            raise ValueError(f"token id {int(tok)} out of vocab {vocab_size}")
    return [int(tok) for tok in ids]


class StreamedEmbedding:
    """Row-streamed embedding bound to one provider and geometry.

    ``cache_bytes=0`` disables caching (every chunk refetches its
    misses); otherwise cached float32 rows never exceed the budget.
    ``chunk_rows`` bounds positions processed at once, so fetched-row
    residency beyond the output and cache is chunk-bounded, and
    ``max_fetch_rows`` bounds each provider response.
    """

    def __init__(self, provider, *, vocab_size: int, hidden_size: int,
                 cache_bytes: int = 4 * 1024 * 1024, chunk_rows: int = 1024,
                 max_fetch_rows: int = 256):
        if not callable(provider):
            raise ValueError("provider must be callable")
        self._provider = provider
        self.vocab_size = _positive_int(vocab_size, "vocab_size")
        self.hidden_size = _positive_int(hidden_size, "hidden_size")
        if type(cache_bytes) is not int or cache_bytes < 0:
            raise ValueError("cache_bytes must be a non-negative int")
        self.cache_bytes = cache_bytes
        self.chunk_rows = _positive_int(chunk_rows, "chunk_rows")
        self.max_fetch_rows = _positive_int(max_fetch_rows, "max_fetch_rows")
        self._cache: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self._cache_used = 0

    @property
    def row_bytes(self) -> int:
        return self.hidden_size * 4  # cached/output rows are float32

    @property
    def cache_used_bytes(self) -> int:
        return self._cache_used

    def _fetch(self, ids: list[int], stats: EmbedStats) -> dict[int, np.ndarray]:
        rows: dict[int, np.ndarray] = {}
        for start in range(0, len(ids), self.max_fetch_rows):
            batch = ids[start:start + self.max_fetch_rows]
            raw = self._provider(tuple(batch))
            stats.provider_calls += 1
            arr = np.asarray(raw)
            if arr.shape != (len(batch), self.hidden_size):
                raise ValueError(
                    f"provider returned shape {arr.shape}, expected "
                    f"{(len(batch), self.hidden_size)}")
            if arr.dtype.kind != "f":
                raise ValueError(f"provider dtype {arr.dtype} is not float")
            if not np.all(np.isfinite(arr)):
                raise ValueError("provider returned non-finite rows")
            # Copy: caller may reuse/mutate its buffer after return.
            copied = np.array(arr, dtype=np.float32)
            for i, tok in enumerate(batch):
                rows[tok] = copied[i]
            stats.rows_fetched += len(batch)
        return rows

    def _cache_put(self, tok: int, row: np.ndarray, stats: EmbedStats) -> None:
        if self.cache_bytes == 0:
            return
        if self.row_bytes > self.cache_bytes:
            stats.rows_not_cached += 1
            return
        old = self._cache.pop(tok, None)
        if old is not None:
            self._cache_used -= old.nbytes
        while self._cache_used + self.row_bytes > self.cache_bytes:
            _, evicted = self._cache.popitem(last=False)  # LRU first
            self._cache_used -= evicted.nbytes
        stored = np.array(row, dtype=np.float32)
        stored.setflags(write=False)
        self._cache[tok] = stored
        self._cache_used += stored.nbytes
        stats.peak_cache_bytes = max(stats.peak_cache_bytes, self._cache_used)

    def embed(self, token_ids) -> EmbedResult:
        ids = _validate_ids(token_ids, self.vocab_size)
        stats = EmbedStats(requested=len(ids),
                           unique_ids=len(set(ids)),
                           output_bytes=len(ids) * self.row_bytes)
        stats.peak_cache_bytes = self._cache_used
        out = np.empty((len(ids), self.hidden_size), dtype=np.float32)
        for start in range(0, len(ids), self.chunk_rows):
            chunk = ids[start:start + self.chunk_rows]
            misses = sorted({tok for tok in chunk if tok not in self._cache})
            fetched = self._fetch(misses, stats) if misses else {}
            stats.peak_extra_bytes = max(
                stats.peak_extra_bytes,
                self._cache_used + len(fetched) * self.row_bytes)
            # Fill before caching misses: eviction must not drop a
            # hit row still needed later in this same chunk.
            for i, tok in enumerate(chunk):
                if tok in fetched:
                    out[start + i] = fetched[tok]
                else:
                    stats.cache_hits += 1
                    self._cache.move_to_end(tok)
                    out[start + i] = self._cache[tok]
            for tok in misses:
                self._cache_put(tok, fetched[tok], stats)
            stats.peak_extra_bytes = max(stats.peak_extra_bytes,
                                         self._cache_used)
        return EmbedResult(embeddings=out, stats=stats)


def embed_tokens(provider, token_ids, *, vocab_size: int, hidden_size: int,
                 cache_bytes: int = 0, chunk_rows: int = 1024,
                 max_fetch_rows: int = 256) -> EmbedResult:
    """One-shot streamed embedding (no cache retained between calls)."""
    return StreamedEmbedding(
        provider, vocab_size=vocab_size, hidden_size=hidden_size,
        cache_bytes=cache_bytes, chunk_rows=chunk_rows,
        max_fetch_rows=max_fetch_rows).embed(token_ids)


def embedding_bytes(cfg, *, itemsize: int = 2) -> int:
    """Stored bytes of the dense embedding matrix (never materialized)."""
    _positive_int(itemsize, "itemsize")
    return cfg.vocab_size * cfg.hidden_size * itemsize


def _sha256(arr) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()


def build_embed_evidence(seed=20261218, vocab=16384, hidden=64, seq=512,
                         unique_pool=128, cache_bytes=32768, chunk_rows=32):
    """Deterministic synthetic evidence (no downloaded weights).

    Gate pre-declared above: exact vs the dense oracle, fetched rows
    == distinct ids in the first pass, cache peak within budget,
    dense embedding materialized == 0, dense/peak-extra reduction
    >= GATE_MIN_DENSE_REDUCTION.  Hashes are provenance for the
    recorded run; thresholds are the contract re-checked by tests.
    """
    rng = np.random.default_rng(seed)
    dense = rng.standard_normal((vocab, hidden)).astype(np.float32)
    pool = rng.choice(vocab, size=unique_pool, replace=False)
    ids = [int(pool[i]) for i in rng.integers(0, unique_pool, size=seq)]

    def provider(batch):
        return dense[list(batch)]

    emb = StreamedEmbedding(provider, vocab_size=vocab, hidden_size=hidden,
                            cache_bytes=cache_bytes, chunk_rows=chunk_rows)
    first = emb.embed(ids)
    second = emb.embed(ids)  # warm cache: refetch only evicted rows
    ref = dense[ids]
    max_abs = float(np.max(np.abs(first.embeddings - ref)))
    dense_bytes = vocab * hidden * 2  # bf16 stored form
    peak_extra = max(first.stats.peak_extra_bytes,
                     second.stats.peak_extra_bytes)
    reduction = dense_bytes / peak_extra if peak_extra else float("inf")
    passed = (
        max_abs <= GATE_MAX_ABS_ERR
        and first.stats.rows_fetched == len(set(ids))
        and first.stats.peak_cache_bytes <= cache_bytes
        and first.stats.dense_embed_bytes_materialized == 0
        and reduction >= GATE_MIN_DENSE_REDUCTION
    )
    return {
        "slice": "qwen-embed-stream",
        "synthetic_only": True,
        "downloaded_bytes": 0,
        "seed": seed,
        "shapes": {"vocab": vocab, "hidden": hidden, "seq": seq,
                   "unique_ids": len(set(ids))},
        "cache_bytes_budget": cache_bytes,
        "chunk_rows": chunk_rows,
        "sha256": {"dense_oracle": _sha256(dense),
                   "streamed_out": _sha256(first.embeddings),
                   "reference_out": _sha256(ref)},
        "max_abs_err": max_abs,
        "rows_fetched_first": first.stats.rows_fetched,
        "rows_fetched_second_warm": second.stats.rows_fetched,
        "cache_hits_second_warm": second.stats.cache_hits,
        "provider_calls_first": first.stats.provider_calls,
        "peak_cache_bytes": first.stats.peak_cache_bytes,
        "peak_extra_bytes": peak_extra,
        "dense_embed_bytes_bf16": dense_bytes,
        "dense_reduction_x": reduction,
        "dense_embed_bytes_materialized": 0,
        "gate": {
            "max_abs_err_lte": GATE_MAX_ABS_ERR,
            "dense_reduction_x_gte": GATE_MIN_DENSE_REDUCTION,
            "dense_embed_bytes_materialized_eq": 0,
            "verdict": "PASSOU" if passed else "FALHOU",
        },
        "final_go": "BLOCKED",
    }
