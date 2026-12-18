"""Opt-in prefill token merging with a similarity floor (stdlib reference).

Gap this fills: every merged/queued HPSI slice attacks weight bytes,
KV bytes per token, or decode steps. None reduces the *number of
prompt tokens* that prefill must process and that KV must store.
Long prompts (system boilerplate, RAG chunks, repeated templates)
contain near-duplicate token representations; merging them before
the expensive layers cuts prefill compute and KV size roughly in
proportion to the tokens removed.

Mechanism (ToMe-style bipartite matching, one round per call):
tokens are split into alternating sets A (even index) and B (odd
index). Each A token finds its most cosine-similar B token; merges
are taken greedily by descending similarity, each B token used at
most once, deterministic tie-break by index. A merge is performed
ONLY if its cosine similarity is >= ``min_cosine`` -- below the
floor the merger is a no-op for that pair, so dissimilar prompts
pass through untouched instead of being silently degraded. Merged
tokens are mass-weighted averages; ``sizes`` tracks how many
original tokens each output represents, and ``log_size_bias``
provides the proportional-attention correction term log(size).

This is LOSSY and opt-in: quality impact on a real model is NOT
measured here and must be gated by the caller. Protected indices
(e.g. sink/system tokens) are never merged away or into.

Fail-closed: strict ``enabled=True`` (``1`` does not count), finite
non-bool numbers only, rectangular non-empty input, zero-norm rows
rejected (cosine undefined), ratio/floor bounds enforced, protected
indices validated. Any violation raises ``TokenMergeError`` with no
partial result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


class TokenMergeError(ValueError):
    """Raised on any invalid input or configuration (fail-closed)."""


@dataclass(frozen=True)
class MergeResult:
    tokens: tuple[tuple[float, ...], ...]  # merged representations
    sizes: tuple[float, ...]               # originals per output
    groups: tuple[tuple[int, ...], ...]    # original indices per output
    merges: int                            # merges performed
    min_merged_cosine: float | None        # None if no merge happened
    log_size_bias: tuple[float, ...]       # log(size) per output

    @property
    def tokens_in(self) -> int:
        return sum(len(g) for g in self.groups)

    @property
    def tokens_out(self) -> int:
        return len(self.tokens)

    def unmerge(self) -> tuple[tuple[float, ...], ...]:
        """Broadcast merged tokens back to original positions.

        Lossy inverse (every member of a group gets the merged
        vector); provided for shape restoration, not recovery.
        """
        out: list[tuple[float, ...] | None] = [None] * self.tokens_in
        for tok, group in zip(self.tokens, self.groups):
            for idx in group:
                out[idx] = tok
        return tuple(t for t in out if t is not None)


class TokenMerger:
    """One bipartite merge round; call repeatedly for more rounds."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        max_merge_ratio: float = 0.25,
        min_cosine: float = 0.95,
    ) -> None:
        if enabled is not True:
            raise TokenMergeError("token merging is opt-in: enabled=True required")
        if isinstance(max_merge_ratio, bool) or not isinstance(
            max_merge_ratio, (int, float)
        ):
            raise TokenMergeError("max_merge_ratio must be a number")
        if not math.isfinite(max_merge_ratio) or not (0.0 < max_merge_ratio <= 0.5):
            raise TokenMergeError("max_merge_ratio must be in (0, 0.5]")
        if isinstance(min_cosine, bool) or not isinstance(min_cosine, (int, float)):
            raise TokenMergeError("min_cosine must be a number")
        if not math.isfinite(min_cosine) or not (-1.0 <= min_cosine <= 1.0):
            raise TokenMergeError("min_cosine must be in [-1, 1]")
        self.max_merge_ratio = float(max_merge_ratio)
        self.min_cosine = float(min_cosine)

    def merge(
        self,
        tokens: list[list[float]] | tuple[tuple[float, ...], ...],
        *,
        sizes: list[float] | tuple[float, ...] | None = None,
        protected: frozenset[int] | set[int] | tuple[int, ...] = (),
    ) -> MergeResult:
        rows = self._validate_tokens(tokens)
        n, dim = len(rows), len(rows[0])
        mass = self._validate_sizes(sizes, n)
        prot = self._validate_protected(protected, n)
        norms = [math.sqrt(sum(v * v for v in row)) for row in rows]
        if any(norm == 0.0 for norm in norms):
            raise TokenMergeError("zero-norm token row: cosine undefined")

        max_merges = int(n * self.max_merge_ratio)
        # Candidate (similarity, a_idx, b_idx): best B match per A token.
        candidates: list[tuple[float, int, int]] = []
        for a in range(0, n, 2):
            if a in prot:
                continue
            best_sim, best_b = -2.0, -1
            for b in range(1, n, 2):
                if b in prot:
                    continue
                sim = sum(rows[a][d] * rows[b][d] for d in range(dim)) / (
                    norms[a] * norms[b]
                )
                if sim > best_sim:
                    best_sim, best_b = sim, b
            if best_b >= 0 and best_sim >= self.min_cosine:
                candidates.append((best_sim, a, best_b))
        # Greedy by descending similarity; deterministic tie-break.
        candidates.sort(key=lambda c: (-c[0], c[1], c[2]))

        partner: dict[int, int] = {}  # a_idx -> b_idx it merges into
        used_b: set[int] = set()
        merged_sims: list[float] = []
        for sim, a, b in candidates:
            if len(partner) >= max_merges:
                break
            if b in used_b:
                continue
            partner[a] = b
            used_b.add(b)
            merged_sims.append(sim)

        out_tokens: list[tuple[float, ...]] = []
        out_sizes: list[float] = []
        out_groups: list[tuple[int, ...]] = []
        absorbed = set(partner)
        for i in range(n):
            if i in absorbed:
                continue
            members = [i] + [a for a, b in partner.items() if b == i]
            total = sum(mass[m] for m in members)
            merged = tuple(
                sum(rows[m][d] * mass[m] for m in members) / total
                for d in range(dim)
            )
            out_tokens.append(merged)
            out_sizes.append(total)
            out_groups.append(tuple(sorted(members)))

        return MergeResult(
            tokens=tuple(out_tokens),
            sizes=tuple(out_sizes),
            groups=tuple(out_groups),
            merges=len(partner),
            min_merged_cosine=min(merged_sims) if merged_sims else None,
            log_size_bias=tuple(math.log(s) for s in out_sizes),
        )

    # -- validation -------------------------------------------------
    @staticmethod
    def _validate_tokens(tokens) -> list[list[float]]:
        if isinstance(tokens, (str, bytes)) or not isinstance(tokens, (list, tuple)):
            raise TokenMergeError("tokens must be a list/tuple of rows")
        if len(tokens) == 0:
            raise TokenMergeError("tokens must be non-empty")
        rows: list[list[float]] = []
        dim: int | None = None
        for row in tokens:
            if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)):
                raise TokenMergeError("each token row must be a list/tuple")
            if dim is None:
                dim = len(row)
                if dim == 0:
                    raise TokenMergeError("token rows must be non-empty")
            elif len(row) != dim:
                raise TokenMergeError("ragged token rows")
            clean = []
            for v in row:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise TokenMergeError("token values must be numbers")
                if not math.isfinite(v):
                    raise TokenMergeError("token values must be finite")
                clean.append(float(v))
            rows.append(clean)
        return rows

    @staticmethod
    def _validate_sizes(sizes, n: int) -> list[float]:
        if sizes is None:
            return [1.0] * n
        if isinstance(sizes, (str, bytes)) or not isinstance(sizes, (list, tuple)):
            raise TokenMergeError("sizes must be a list/tuple")
        if len(sizes) != n:
            raise TokenMergeError("sizes length must match tokens")
        out = []
        for s in sizes:
            if isinstance(s, bool) or not isinstance(s, (int, float)):
                raise TokenMergeError("sizes must be numbers")
            if not math.isfinite(s) or s <= 0:
                raise TokenMergeError("sizes must be positive and finite")
            out.append(float(s))
        return out

    @staticmethod
    def _validate_protected(protected, n: int) -> frozenset[int]:
        if isinstance(protected, (str, bytes)) or not isinstance(
            protected, (set, frozenset, list, tuple)
        ):
            raise TokenMergeError("protected must be a set/list/tuple of indices")
        out = set()
        for i in protected:
            if isinstance(i, bool) or not isinstance(i, int):
                raise TokenMergeError("protected indices must be ints")
            if not (0 <= i < n):
                raise TokenMergeError("protected index out of range")
            out.add(i)
        return frozenset(out)
