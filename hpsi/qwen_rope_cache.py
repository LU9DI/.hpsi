"""Bounded RoPE cos/sin block cache for the Qwen path (opt-in).

Bottleneck after the queued embed / KV / lm_head / generate slices:
``hpsi.qwen_adapter.apply_rope`` recomputes ``inv_freq`` (a power per
half-dimension) and the cos/sin tables on *every* call.  In decode the
queued KV path calls it twice per layer per token (Q and K), i.e. 56
trig recomputations per generated token on Qwen2.5-7B geometry
(28 layers), each for a single position -- pure repeated work that
grows with depth, not with anything the model needs.

This opt-in module caches cos/sin half-tables in position blocks
under a hard byte budget with LRU eviction:

- ``RopeCache.apply(x, positions)`` is bit-exact vs ``apply_rope``
  (same float32 ``inv_freq``/angles/cos/sin construction, same
  rotate-half arithmetic), so opting in cannot change model output;
- residency is bounded by ``budget_bytes`` regardless of context
  length: at most ``floor(budget / block_bytes)`` blocks are held,
  least-recently-used blocks are evicted and recomputed exactly on
  a later miss;
- defaults elsewhere are unchanged -- nothing imports this module
  yet; wiring it into the KV/generate path is a separate slice.

Fail-closed: odd/non-positive ``head_dim``, non-positive or
non-finite ``theta``, a budget too small for one block, positions
outside ``[0, max_positions)``, non-integer/bool positions, and
wrong ``x`` shape/dtype or non-finite ``x`` all raise *before* any
cache mutation, so a refused call leaves stats and residency intact.

Synthetic evidence only -- no weights downloaded
(``downloaded_bytes=0``), no real-model quality/latency claim,
FINAL_GO remains BLOCKED, G9 PASS_WITH_RESTRICTIONS unchanged.  A
real 7B run stays cloud/CI-only and separately gated, never the
owner's PC.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

DEFAULT_HEAD_DIM = 128            # Qwen2.5-7B: 3584 / 28 heads
DEFAULT_THETA = 1_000_000.0       # Qwen2.5 rope_theta
DEFAULT_MAX_POSITIONS = 131_072   # Qwen2.5-7B context ceiling
DEFAULT_BLOCK_POSITIONS = 256
DEFAULT_BUDGET_BYTES = 1 << 20    # 1 MiB resident cos/sin ceiling


@dataclass(frozen=True)
class RopeCacheStats:
    hits: int                  # apply() calls served fully from cache
    misses: int                # apply() calls that computed >= 1 block
    blocks_computed: int
    blocks_evicted: int
    trig_rows_computed: int    # positions whose cos/sin were computed
    resident_blocks: int
    resident_bytes: int
    capacity_blocks: int
    budget_bytes: int
    dense_table_bytes_materialized: int = 0  # full [max_pos, hd] never built


def _positive_int(value, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive int")
    return value


class RopeCache:
    """LRU cache of RoPE cos/sin half-tables, exact vs ``apply_rope``."""

    def __init__(self, head_dim: int = DEFAULT_HEAD_DIM,
                 theta: float = DEFAULT_THETA,
                 max_positions: int = DEFAULT_MAX_POSITIONS,
                 block_positions: int = DEFAULT_BLOCK_POSITIONS,
                 budget_bytes: int = DEFAULT_BUDGET_BYTES) -> None:
        head_dim = _positive_int(head_dim, "head_dim")
        if head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        theta = float(theta)
        if not math.isfinite(theta) or theta <= 0:
            raise ValueError("theta must be positive and finite")
        max_positions = _positive_int(max_positions, "max_positions")
        block_positions = _positive_int(block_positions, "block_positions")
        budget_bytes = _positive_int(budget_bytes, "budget_bytes")
        # cos half + sin half, float32: head_dim * 4 bytes per position.
        self._block_bytes = block_positions * head_dim * 4
        capacity = budget_bytes // self._block_bytes
        if capacity < 1:
            raise ValueError(
                f"budget_bytes {budget_bytes} cannot hold one block "
                f"of {self._block_bytes} bytes")
        self.head_dim = head_dim
        self.theta = theta
        self.max_positions = max_positions
        self.block_positions = block_positions
        self.budget_bytes = budget_bytes
        self.capacity_blocks = capacity
        # Identical construction to apply_rope (float32 throughout).
        self._inv_freq = 1.0 / (
            theta ** (np.arange(0, head_dim, 2, dtype=np.float32)
                      / head_dim))
        self._blocks: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = \
            OrderedDict()
        self._hits = self._misses = 0
        self._blocks_computed = self._blocks_evicted = 0
        self._trig_rows_computed = 0

    @property
    def stats(self) -> RopeCacheStats:
        return RopeCacheStats(
            hits=self._hits, misses=self._misses,
            blocks_computed=self._blocks_computed,
            blocks_evicted=self._blocks_evicted,
            trig_rows_computed=self._trig_rows_computed,
            resident_blocks=len(self._blocks),
            resident_bytes=len(self._blocks) * self._block_bytes,
            capacity_blocks=self.capacity_blocks,
            budget_bytes=self.budget_bytes)

    def _compute_block(self, block_idx: int):
        start = block_idx * self.block_positions
        positions = np.arange(start, start + self.block_positions,
                              dtype=np.float32)
        angles = np.outer(positions, self._inv_freq)
        block = (np.cos(angles), np.sin(angles))
        self._blocks[block_idx] = block
        self._blocks_computed += 1
        self._trig_rows_computed += self.block_positions
        while len(self._blocks) > self.capacity_blocks:
            self._blocks.popitem(last=False)
            self._blocks_evicted += 1
        return block

    def apply(self, x: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """RoPE on ``x`` [heads, seq, head_dim]; bit-exact vs apply_rope."""
        x = np.asarray(x)
        positions = np.asarray(positions)
        # Validate everything before mutating cache or stats.
        if x.ndim != 3 or x.shape[2] != self.head_dim or x.shape[0] == 0 \
                or x.shape[1] == 0:
            raise ValueError(
                f"x shape {x.shape} != [heads>0, seq>0, {self.head_dim}]")
        if x.dtype != np.float32:
            raise ValueError(f"x dtype {x.dtype} != float32")
        if not np.all(np.isfinite(x)):
            raise ValueError("x contains non-finite values")
        if positions.ndim != 1 or positions.shape[0] != x.shape[1]:
            raise ValueError(
                f"positions shape {positions.shape} != ({x.shape[1]},)")
        if positions.dtype == bool or not np.issubdtype(
                positions.dtype, np.integer):
            raise ValueError("positions must be integers")
        if int(positions.min()) < 0 or \
                int(positions.max()) >= self.max_positions:
            raise ValueError(
                f"positions outside [0, {self.max_positions})")

        half = self.head_dim // 2
        cos = np.empty((x.shape[1], half), dtype=np.float32)
        sin = np.empty((x.shape[1], half), dtype=np.float32)
        missed = False
        for i, pos in enumerate(positions):
            block_idx, offset = divmod(int(pos), self.block_positions)
            block = self._blocks.get(block_idx)
            if block is None:
                block = self._compute_block(block_idx)
                missed = True
                # The just-computed block is MRU, so eviction above
                # can only have dropped older blocks.
                block = self._blocks[block_idx]
            else:
                self._blocks.move_to_end(block_idx)
            cos[i] = block[0][offset]
            sin[i] = block[1][offset]
        if missed:
            self._misses += 1
        else:
            self._hits += 1
        # Rotate-half, same float32 ops as apply_rope's concat form:
        # out1 = x1*cos - x2*sin ; out2 = x2*cos + x1*sin.
        x1, x2 = x[..., :half], x[..., half:]
        out = np.empty_like(x)
        out[..., :half] = x1 * cos[None] - x2 * sin[None]
        out[..., half:] = x2 * cos[None] + x1 * sin[None]
        return out


def build_rope_cache_evidence(decode_steps: int = 512,
                              layers: int = 28) -> dict:
    """Synthetic evidence: exactness + trig-work reduction in decode.

    Simulates the queued KV decode pattern (2 apply_rope calls per
    layer per token, one position each) against the cache.  Counts
    are exact; no wall-clock or real-model claim is made.
    """
    from hpsi.qwen_adapter import apply_rope

    decode_steps = _positive_int(decode_steps, "decode_steps")
    layers = _positive_int(layers, "layers")
    rng = np.random.default_rng(20261218)
    cache = RopeCache()
    max_abs_err = 0.0
    calls = 0
    for pos in range(decode_steps):
        for _ in range(2 * layers):  # Q and K, every layer, same pos
            x = rng.standard_normal((4, 1, cache.head_dim),
                                    dtype=np.float32)
            got = cache.apply(x, np.array([pos]))
            want = apply_rope(x, np.array([pos]), cache.theta)
            max_abs_err = max(max_abs_err,
                              float(np.max(np.abs(got - want))))
            calls += 1
    stats = cache.stats
    uncached_trig_rows = calls  # one position recomputed per call
    verdict = (
        max_abs_err == 0.0
        and stats.resident_bytes <= stats.budget_bytes
        and stats.trig_rows_computed < uncached_trig_rows)
    return {
        "slice": "qwen_rope_cache",
        "synthetic": True,
        "downloaded_bytes": 0,
        "dense_table_bytes_materialized":
            stats.dense_table_bytes_materialized,
        "head_dim": cache.head_dim,
        "theta": cache.theta,
        "decode_steps": decode_steps,
        "layers": layers,
        "apply_calls": calls,
        "max_abs_err_vs_apply_rope": max_abs_err,
        "bit_exact": max_abs_err == 0.0,
        "uncached_trig_rows": uncached_trig_rows,
        "cached_trig_rows_computed": stats.trig_rows_computed,
        "trig_row_reduction_x": round(
            uncached_trig_rows / stats.trig_rows_computed, 3),
        "cache_hits": stats.hits,
        "cache_misses": stats.misses,
        "blocks_computed": stats.blocks_computed,
        "blocks_evicted": stats.blocks_evicted,
        "resident_bytes": stats.resident_bytes,
        "budget_bytes": stats.budget_bytes,
        "verdict": "PASSOU" if verdict else "FALHOU",
        "non_claims": [
            "synthetic geometry/counts only; Qwen2.5-7B NOT running",
            "no wall-clock latency claim",
            "FINAL_GO BLOCKED; G9 PASS_WITH_RESTRICTIONS unchanged",
        ],
    }
