"""MoE expert streaming/prefetch under a byte budget, tok/s measured.

Experts live as blocks in a FileBlockSource; only top-k experts per
token are loaded through MemoryCore (LRU + admission + integrity).
While computing token t, a background thread prefetches the predicted
experts for token t+1 (router scores are known ahead in this slice:
the caller supplies per-token hidden vectors). Prefetch accuracy,
cache hits, bytes/token and tokens/second are measured, never assumed.

Stdlib only, synthetic experts. No gate claim: this is the runtime
mechanism (sparse activation + streaming), not a real checkpoint.
"""
from __future__ import annotations
import hashlib, random, threading, time
from .memory_core import ExecutionCore, FileBlockSource, MemoryCore


def gen_experts(n_experts: int, expert_bytes: int, seed: int = 7):
    """Deterministic synthetic expert payloads (int8 weights)."""
    rng = random.Random(seed)
    return [bytes(rng.randrange(256) for _ in range(expert_bytes))
            for _ in range(n_experts)]


def router_scores(hidden, n_experts: int, seed: int = 13):
    """Deterministic pseudo-router: score = dot(hidden, expert key)."""
    rng = random.Random(seed)
    keys = [[rng.uniform(-1, 1) for _ in hidden] for _ in range(n_experts)]
    return [sum(h * k for h, k in zip(hidden, key)) for key in keys]


def top_k(scores, k: int):
    if not 1 <= k <= len(scores):
        raise ValueError("k must be in [1, n_experts]")
    return sorted(range(len(scores)), key=lambda i: -scores[i])[:k]


class MoEStreamer:
    """Top-k expert streaming with next-token prefetch under budget."""

    def __init__(self, path, experts, *, budget_bytes: int, topk: int = 2):
        if not experts:
            raise ValueError("experts must be non-empty")
        self.source = FileBlockSource(path)
        self.block_ids = [self.source.add_block(e) for e in experts]
        self.core = MemoryCore(self.source, budget_bytes)
        self.topk = topk
        self.n_experts = len(experts)
        self.prefetch_submitted = 0
        self.prefetch_useful = 0

    def close(self):
        self.source.close()

    def _compute(self, expert_ids, vec):
        out = 0
        for eid in expert_ids:
            data = self.core.get(self.block_ids[eid])
            out ^= ExecutionCore.checksum(data)
            out += ExecutionCore.sum_squares_i8(data[:len(vec) * 4])
        return out

    def run(self, hiddens, *, prefetch: bool = True):
        """Process tokens; returns (results, metrics dict with tok/s)."""
        routes = [top_k(router_scores(h, self.n_experts), self.topk)
                  for h in hiddens]
        results = []
        t0 = time.perf_counter()
        pending = None  # (thread, predicted_ids)
        for t, route in enumerate(routes):
            if pending is not None:
                th, predicted = pending
                th.join()
                self.prefetch_useful += len(set(predicted) & set(route))
                pending = None
            if prefetch and t + 1 < len(routes):
                nxt = routes[t + 1]
                self.prefetch_submitted += len(nxt)
                th = threading.Thread(
                    target=lambda ids=nxt: [self.core.get(self.block_ids[i])
                                             for i in ids],
                    daemon=True, name="hpsi-moe-prefetch")
                th.start()
                pending = (th, nxt)
            results.append(self._compute(route, hiddens[t]))
        wall = time.perf_counter() - t0
        self.core.record_tokens(len(hiddens))
        snap = self.core.telemetry.snapshot()
        metrics = {
            "tokens": len(hiddens),
            "wall_s": round(wall, 6),
            "tokens_per_second": round(len(hiddens) / wall, 3) if wall else None,
            "bytes_per_token": snap["bytes_per_token"],
            "bytes_read": snap["bytes_read"],
            "hits": snap["hits"], "misses": snap["misses"],
            "evictions": snap["evictions"],
            "peak_resident_bytes": snap["peak_resident_bytes"],
            "budget_bytes": self.core.budget,
            "prefetch_submitted": self.prefetch_submitted,
            "prefetch_useful": self.prefetch_useful,
            "prefetch_accuracy": (round(self.prefetch_useful /
                                         self.prefetch_submitted, 4)
                                  if self.prefetch_submitted else None),
            "latency_p50_s": snap["latency_p50_s"],
            "latency_p95_s": snap["latency_p95_s"],
            "latency_p99_s": snap["latency_p99_s"],
            "result_sha256": hashlib.sha256(
                repr(results).encode()).hexdigest(),
        }
        return results, metrics


def benchmark(path, *, n_experts=32, expert_bytes=64 << 10, tokens=64,
              hidden=32, topk=2, budget_bytes=256 << 10, seed=7):
    """Synthetic MoE benchmark: sparse activation vs resident bytes.

    Total expert payload = n_experts*expert_bytes; budget holds only a
    few experts, so tok/s reflects streaming, not full residency.
    """
    experts = gen_experts(n_experts, expert_bytes, seed)
    rng = random.Random(seed + 1)
    hiddens = [[rng.uniform(-1, 1) for _ in range(hidden)]
               for _ in range(tokens)]
    out = {}
    for label, pf in (("prefetch", True), ("no_prefetch", False)):
        s = MoEStreamer(f"{path}.{label}", experts,
                        budget_bytes=budget_bytes, topk=topk)
        try:
            _, m = s.run(hiddens, prefetch=pf)
        finally:
            s.close()
        m["total_expert_bytes"] = n_experts * expert_bytes
        m["active_fraction"] = round(topk / n_experts, 4)
        out[label] = m
    return out


if __name__ == "__main__":
    import json, tempfile, os
    with tempfile.TemporaryDirectory() as d:
        print(json.dumps(benchmark(os.path.join(d, "moe.bin")), indent=2))
