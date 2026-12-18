"""Bounded streaming KV window: pinned sink tokens + recent window.

Opt-in, fail-closed. Nothing imports this module yet and no default
behaviour changes: construction raises unless ``enabled=True`` is
passed explicitly.

Why: every queued KV slice bounds a *representation* (contiguous GQA
cache, int8 codes, paged blocks, tiled attention masking), but the
cache still grows by one token per generated token, forever. For a
heavy model streamed on a small local machine, unbounded KV growth is
what eventually exhausts RAM on long generations. This slice bounds
*retention*: the first ``sink_tokens`` positions are pinned (attention
sinks) and only the most recent ``window_tokens`` positions after them
are kept, in a preallocated ring buffer. Resident bytes are fixed at
construction, independent of how many tokens stream through.

Semantics (exact for retained tokens, lossy vs full context):
retained original positions are ``[0, sink)`` union
``[max(sink, total - window), total)``. Evicted tokens are gone;
attention over the retained set is *not* full-context attention and
no quality claim is made here -- that needs gated real-model work.
Retained K/V values are stored bit-exact (float32 copy); the only
approximation is eviction itself. ``positions()`` returns original
positions; callers that re-index RoPE to cache positions
(StreamingLLM-style) use ``cache_positions()`` -- the choice is the
caller's, this module does not rotate anything.

Dense full-context K/V is never materialized: ``materialize()``
returns at most ``sink + window`` positions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StreamingKVStats:
    total_seen: int
    retained: int
    evicted: int
    capacity: int
    resident_bytes: int  # preallocated K+V, fixed at construction
    unbounded_bytes: int  # what total_seen tokens would cost unbounded


class StreamingKVWindow:
    """One layer's bounded KV retention (sink + ring window)."""

    def __init__(
        self,
        *,
        kv_heads: int,
        head_dim: int,
        sink_tokens: int,
        window_tokens: int,
        enabled: bool = False,
    ) -> None:
        if enabled is not True:
            raise ValueError(
                "StreamingKVWindow is opt-in: pass enabled=True explicitly"
            )
        for name, value, minimum in (
            ("kv_heads", kv_heads, 1),
            ("head_dim", head_dim, 1),
            ("sink_tokens", sink_tokens, 0),
            ("window_tokens", window_tokens, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an int, got {value!r}")
            if value < minimum:
                raise ValueError(f"{name} must be >= {minimum}, got {value}")
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.sink_tokens = sink_tokens
        self.window_tokens = window_tokens
        self.capacity = sink_tokens + window_tokens
        shape_sink = (sink_tokens, kv_heads, head_dim)
        shape_win = (window_tokens, kv_heads, head_dim)
        self._sink_k = np.zeros(shape_sink, dtype=np.float32)
        self._sink_v = np.zeros(shape_sink, dtype=np.float32)
        self._win_k = np.zeros(shape_win, dtype=np.float32)
        self._win_v = np.zeros(shape_win, dtype=np.float32)
        self._sink_filled = 0
        self._win_count = 0  # valid entries in ring, <= window_tokens
        self._win_start = 0  # ring index of oldest window entry
        self._total = 0

    # -- validation (all of it, before any mutation) -------------------
    def _validate_block(self, k: np.ndarray, v: np.ndarray) -> int:
        for name, arr in (("k", k), ("v", v)):
            if not isinstance(arr, np.ndarray):
                raise ValueError(f"{name} must be a numpy array")
            if arr.dtype != np.float32:
                raise ValueError(f"{name} must be float32, got {arr.dtype}")
            if arr.ndim == 2:
                if arr.shape != (self.kv_heads, self.head_dim):
                    raise ValueError(
                        f"{name} single-token shape {arr.shape} != "
                        f"({self.kv_heads}, {self.head_dim})"
                    )
            elif arr.ndim == 3:
                if arr.shape[1:] != (self.kv_heads, self.head_dim):
                    raise ValueError(
                        f"{name} block shape {arr.shape} incompatible with "
                        f"kv_heads={self.kv_heads}, head_dim={self.head_dim}"
                    )
                if arr.shape[0] == 0:
                    raise ValueError(f"{name} block must be non-empty")
            else:
                raise ValueError(f"{name} must be 2D or 3D, got {arr.ndim}D")
            if not np.isfinite(arr).all():
                raise ValueError(f"{name} contains non-finite values")
        if k.shape != v.shape:
            raise ValueError(f"k/v shape mismatch: {k.shape} vs {v.shape}")
        return 1 if k.ndim == 2 else int(k.shape[0])

    # -- append ---------------------------------------------------------
    def append(self, k: np.ndarray, v: np.ndarray) -> None:
        """Append one token ([heads, dim]) or a block ([n, heads, dim]).

        Fail-closed: the whole block is validated before any write, so
        a rejected append leaves the window untouched.
        """
        n = self._validate_block(k, v)
        kb = k.reshape(n, self.kv_heads, self.head_dim)
        vb = v.reshape(n, self.kv_heads, self.head_dim)
        offset = 0
        # Fill the pinned sink first, from the start of the stream.
        if self._sink_filled < self.sink_tokens:
            take = min(self.sink_tokens - self._sink_filled, n)
            s = self._sink_filled
            self._sink_k[s : s + take] = kb[:take]
            self._sink_v[s : s + take] = vb[:take]
            self._sink_filled += take
            offset = take
        rest = n - offset
        if rest:
            # Only the last window_tokens of the remainder can survive.
            skip = max(0, rest - self.window_tokens)
            kb = kb[offset + skip :]
            vb = vb[offset + skip :]
            m = kb.shape[0]
            if m >= self.window_tokens:
                self._win_k[:] = kb[-self.window_tokens :]
                self._win_v[:] = vb[-self.window_tokens :]
                self._win_start = 0
                self._win_count = self.window_tokens
            else:
                write_at = (self._win_start + self._win_count) % self.window_tokens
                first = min(m, self.window_tokens - write_at)
                self._win_k[write_at : write_at + first] = kb[:first]
                self._win_v[write_at : write_at + first] = vb[:first]
                if first < m:
                    self._win_k[: m - first] = kb[first:]
                    self._win_v[: m - first] = vb[first:]
                overflow = self._win_count + m - self.window_tokens
                if overflow > 0:
                    self._win_start = (self._win_start + overflow) % self.window_tokens
                self._win_count = min(self.window_tokens, self._win_count + m)
        self._total += n

    # -- views ----------------------------------------------------------
    def __len__(self) -> int:
        return self._sink_filled + self._win_count

    def positions(self) -> np.ndarray:
        """Original stream positions of retained tokens, in order."""
        sink_pos = np.arange(self._sink_filled, dtype=np.int64)
        win_first = self._total - self._win_count
        win_pos = win_first + np.arange(self._win_count, dtype=np.int64)
        return np.concatenate([sink_pos, win_pos])

    def cache_positions(self) -> np.ndarray:
        """Contiguous 0..len-1 positions (for RoPE re-indexing callers)."""
        return np.arange(len(self), dtype=np.int64)

    def materialize(self) -> tuple[np.ndarray, np.ndarray]:
        """Retained (K, V) copies, [len, kv_heads, head_dim], in order.

        Bounded by capacity; evicted/full-context K/V never exists here.
        """
        if self._win_count == 0:
            win_k = self._win_k[:0]
            win_v = self._win_v[:0]
        elif self._win_start + self._win_count <= self.window_tokens:
            s = self._win_start
            win_k = self._win_k[s : s + self._win_count]
            win_v = self._win_v[s : s + self._win_count]
        else:
            s = self._win_start
            tail = self.window_tokens - s
            win_k = np.concatenate([self._win_k[s:], self._win_k[: self._win_count - tail]])
            win_v = np.concatenate([self._win_v[s:], self._win_v[: self._win_count - tail]])
        k = np.concatenate([self._sink_k[: self._sink_filled], win_k]).copy()
        v = np.concatenate([self._sink_v[: self._sink_filled], win_v]).copy()
        return k, v

    def stats(self) -> StreamingKVStats:
        per_token = 2 * self.kv_heads * self.head_dim * 4  # K and V, f32
        return StreamingKVStats(
            total_seen=self._total,
            retained=len(self),
            evicted=self._total - len(self),
            capacity=self.capacity,
            resident_bytes=self.capacity * per_token,
            unbounded_bytes=self._total * per_token,
        )

    def reset(self) -> None:
        self._sink_filled = 0
        self._win_count = 0
        self._win_start = 0
        self._total = 0
