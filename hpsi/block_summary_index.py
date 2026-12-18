"""Opt-in summary index outside formula blocks (Lucas's idea, 2026-12-18).

Each block keeps its formula/payload *inside* (e.g. a circulant generator
or any encoded bytes). Outside the block lives only a small summary:
a quantized random-projection sketch of the block's vector, its norm and
its id. A query is scored against summaries only; just the top-k blocks
are opened. The rest are never touched.

Pre-registered gate (fixed before measuring, synthetic clustered corpus):
precision@10 >= 0.80 vs exact full-vector ranking, opened payload bytes
<= 5% of total, index overhead <= 8% of payload bytes, and selective
search median latency < exhaustive open-everything latency. Failing any
leg fails the gate; no claim beyond this synthetic corpus (400 blocks,
20 clusters). Harder variant measured 2026-12-18: 10 clusters drops
precision@10 to 0.695 and fails the gate -- recorded, not hidden.

Stdlib only, enabled=True required (opt-in, fail-closed). Nothing imports
this module by default.
"""

from __future__ import annotations

import hashlib
import math
import random
import struct
import time
from dataclasses import dataclass

GATE = {
    "min_precision_at_10": 0.80,
    "max_opened_fraction": 0.05,
    "max_overhead_fraction": 0.08,
}


def _require(enabled):
    if enabled is not True:
        raise ValueError("block summary index is opt-in: pass enabled=True")


@dataclass(frozen=True)
class BlockSummary:
    block_id: int
    sketch: tuple  # int8 quantized projection, outside the block
    norm: float
    payload_bytes: int
    payload_sha256: str

    @property
    def summary_bytes(self) -> int:
        return len(self.sketch) + 4 + 2 + 8  # sketch + norm + id + hash prefix


@dataclass(frozen=True)
class SummaryIndex:
    summaries: tuple
    dim: int
    sketch_dim: int
    seed: int

    @property
    def index_bytes(self) -> int:
        return sum(s.summary_bytes for s in self.summaries)

    @property
    def payload_bytes(self) -> int:
        return sum(s.payload_bytes for s in self.summaries)


def _projection(dim, sketch_dim, seed):
    rng = random.Random(seed)
    scale = 1.0 / math.sqrt(sketch_dim)
    return [[rng.gauss(0.0, scale) for _ in range(dim)]
            for _ in range(sketch_dim)]


def _sketch(vec, proj):
    raw = [sum(p * v for p, v in zip(row, vec)) for row in proj]
    peak = max((abs(x) for x in raw), default=0.0) or 1.0
    return tuple(max(-127, min(127, round(127 * x / peak))) for x in raw), peak


def build_index(blocks, *, sketch_dim=16, seed=20261218, enabled=False):
    """blocks: list of (payload_bytes, vector). Summary stays outside."""
    _require(enabled)
    if not blocks:
        raise ValueError("no blocks")
    dim = len(blocks[0][1])
    if dim == 0 or any(len(v) != dim for _, v in blocks):
        raise ValueError("inconsistent block vectors")
    if not 1 <= sketch_dim <= dim:
        raise ValueError("sketch_dim out of range")
    proj = _projection(dim, sketch_dim, seed)
    summaries = []
    for i, (payload, vec) in enumerate(blocks):
        if not payload:
            raise ValueError("empty payload")
        sketch, _ = _sketch(vec, proj)
        summaries.append(BlockSummary(
            block_id=i, sketch=sketch,
            norm=math.sqrt(sum(v * v for v in vec)),
            payload_bytes=len(payload),
            payload_sha256=hashlib.sha256(payload).hexdigest()))
    return SummaryIndex(tuple(summaries), dim, sketch_dim, seed)


def search(index, query, *, k=10, candidate_k=None, opener, enabled=False):
    """Score summaries only; open candidate_k blocks, exact-rerank opened
    payload vectors (float32) and return top-k. Unopened blocks untouched."""
    _require(enabled)
    if len(query) != index.dim or k < 1:
        raise ValueError("bad query or k")
    proj = _projection(index.dim, index.sketch_dim, index.seed)
    qsketch, _ = _sketch(query, proj)
    qnorm = math.sqrt(sum(x * x for x in qsketch)) or 1.0
    scored = []
    for s in index.summaries:
        snorm = math.sqrt(sum(x * x for x in s.sketch)) or 1.0
        score = sum(a * b for a, b in zip(qsketch, s.sketch)) / (qnorm * snorm)
        scored.append((score, s.block_id))
    scored.sort(reverse=True)
    scored_ids = [bid for _, bid in scored[:(candidate_k or k)]]
    cand = candidate_k or k
    if cand < k:
        raise ValueError("candidate_k < k")
    chosen = [bid for _, bid in scored[:cand]]
    opened = [opener(bid) for bid in chosen]
    if cand > k:
        qn = math.sqrt(sum(v * v for v in query)) or 1.0
        reranked = []
        for bid, payload in zip(chosen, opened):
            vec = struct.unpack(f"<{index.dim}f",
                                payload[:4 * index.dim])
            vn = math.sqrt(sum(v * v for v in vec)) or 1.0
            reranked.append((sum(a * b for a, b in zip(query, vec))
                             / (qn * vn), bid, payload))
        reranked.sort(reverse=True)
        chosen = [bid for _, bid, _ in reranked[:k]]
        opened = [payload for _, _, payload in reranked[:k]]
    return {
        "block_ids": chosen,
        "opened_blocks": cand,
        "opened_bytes": sum(index.summaries[b].payload_bytes for b in scored_ids),
        "payloads": opened,
    }


def _exact_topk(blocks, query, k):
    qn = math.sqrt(sum(v * v for v in query)) or 1.0
    scored = []
    for i, (_, vec) in enumerate(blocks):
        vn = math.sqrt(sum(v * v for v in vec)) or 1.0
        scored.append((sum(a * b for a, b in zip(query, vec)) / (qn * vn), i))
    scored.sort(reverse=True)
    return [i for _, i in scored[:k]]


def benchmark(*, n_blocks=400, dim=128, clusters=20, sketch_dim=16,
              k=10, repeats=30, seed=20261218, enabled=False):
    """Deterministic clustered corpus; verdict vs pre-registered GATE."""
    _require(enabled)
    rng = random.Random(seed)
    centers = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(clusters)]
    blocks = []
    for i in range(n_blocks):
        c = centers[i % clusters]
        vec = [x + rng.gauss(0, 0.35) for x in c]
        payload = struct.pack(f"<{dim}f", *vec)  # formula/payload inside
        blocks.append((payload, vec))
    index = build_index(blocks, sketch_dim=sketch_dim, seed=seed, enabled=True)
    queries = [[x + rng.gauss(0, 0.2) for x in centers[j % clusters]]
               for j in range(20)]

    precisions, opened_frac = [], []
    for q in queries:
        exact = set(_exact_topk(blocks, q, k))
        got = search(index, q, k=k, candidate_k=2 * k, opener=lambda b: blocks[b][0],
                     enabled=True)
        precisions.append(len(exact & set(got["block_ids"])) / k)
        opened_frac.append(got["opened_bytes"] / index.payload_bytes)

    def timed(fn):
        samples = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            for q in queries:
                fn(q)
            samples.append((time.perf_counter() - t0) / len(queries))
        samples.sort()
        return samples[len(samples) // 2] * 1000.0

    selective_ms = timed(lambda q: search(
        index, q, k=k, candidate_k=2 * k, opener=lambda b: blocks[b][0], enabled=True))
    exhaustive_ms = timed(lambda q: _exact_topk(blocks, q, k))
    metrics = {
        "precision_at_10": sum(precisions) / len(precisions),
        "opened_fraction": sum(opened_frac) / len(opened_frac),
        "overhead_fraction": index.index_bytes / index.payload_bytes,
        "index_bytes": index.index_bytes,
        "payload_bytes": index.payload_bytes,
        "selective_median_ms": selective_ms,
        "exhaustive_median_ms": exhaustive_ms,
        "n_blocks": n_blocks, "dim": dim, "sketch_dim": sketch_dim, "k": k,
    }
    metrics["gate"] = dict(GATE)
    metrics["passed"] = (
        metrics["precision_at_10"] >= GATE["min_precision_at_10"]
        and metrics["opened_fraction"] <= GATE["max_opened_fraction"]
        and metrics["overhead_fraction"] <= GATE["max_overhead_fraction"]
        and selective_ms < exhaustive_ms)
    return metrics
