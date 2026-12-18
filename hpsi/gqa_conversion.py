"""Opt-in MHA -> GQA conversion planner by KV-head merging (stdlib only).

Idea (Ainslie et al., GQA): a multi-head attention layer stores one K and
one V per head in the KV cache.  If several heads are converted to share a
single KV head (grouped-query attention), the KV cache shrinks by the
grouping factor -- the dominant resident-memory term at long context --
while every query head keeps its own Q projection.  The shared K/V of a
group is the mean of the member heads' K/V (mean pooling, per position).

This module does NOT claim the converted model is the same model.  It is a
fail-closed planner:

* ``plan_gqa_conversion`` greedily merges KV heads (agglomerative: always
  the pair whose merge yields the smallest exact error) and stops before
  the exact relative Frobenius error of the concatenated attention outputs
  on the caller's calibration queries/keys/values would exceed the
  declared target.  If the caller demands ``max_groups`` and that grouping
  cannot be reached within the target, the plan is refused, never
  silently degraded.
* The certificate is recomputed exactly from the data (stable softmax,
  full attention), never estimated from head similarity scores.
* ``assert_eval_error`` is the shift guard: a fresh query/KV set whose
  exact error under the planned grouping exceeds the ceiling is refused.
* ``kv_storage_bytes`` charges the group-assignment metadata against the
  grouped side.

No uptraining / fine-tuning recovery is performed or implied; if a real
model needs it after conversion, that is the caller's prerequisite.
Nothing here is imported by default anywhere: strict opt-in
(``enabled=True`` exactly), new file only, default behaviour unchanged.
"""

from __future__ import annotations

import math
from operator import mul
from dataclasses import dataclass

__all__ = [
    "GqaConversionError",
    "GqaPlan",
    "plan_gqa_conversion",
    "merged_keys_values",
    "attention_outputs",
    "grouped_attention_outputs",
    "exact_rel_error",
    "assert_eval_error",
    "kv_storage_bytes",
]

MAX_HEADS = 32
MAX_SEQ = 256
MAX_QUERIES = 64
MAX_HEAD_DIM = 64
# Upper bound on the planner's exact-evaluation work estimate:
# distinct candidate groups <= H^2, each costing <= H head evaluations of
# q*seq*(d_k + d_v) multiply-adds.  Chunking / fewer calibration tokens is
# the caller's job; we never approximate silently.
MAX_WORK = 4_000_000


class GqaConversionError(ValueError):
    """Raised on any invalid input or refused (fail-closed) plan."""


@dataclass(frozen=True)
class GqaPlan:
    groups: tuple  # tuple[tuple[int, ...], ...], partition of range(heads)
    heads: int
    rel_error: float  # exact ||Y_grouped - Y_full||_F / ||Y_full||_F
    max_abs_deviation: float
    target_rel_error: float

    @property
    def group_count(self) -> int:
        return len(self.groups)


def _require_enabled(enabled) -> None:
    if enabled is not True:
        raise GqaConversionError("opt-in required: pass enabled=True exactly")


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _validate_qkv(queries, keys, values):
    """Return (heads, q_tokens, seq, d_k, d_v) or raise fail-closed."""
    for name, arr in (("queries", queries), ("keys", keys), ("values", values)):
        if not isinstance(arr, (list, tuple)) or len(arr) == 0:
            raise GqaConversionError(f"{name} must be a non-empty per-head sequence")
    heads = len(queries)
    if len(keys) != heads or len(values) != heads:
        raise GqaConversionError("queries/keys/values must have the same head count")
    if heads > MAX_HEADS:
        raise GqaConversionError(f"heads {heads} exceeds cap {MAX_HEADS}")

    def shape(arr, name):
        rows = None
        dim = None
        for head in arr:
            if not isinstance(head, (list, tuple)) or len(head) == 0:
                raise GqaConversionError(f"{name}: each head must be a non-empty matrix")
            if rows is None:
                rows = len(head)
            elif len(head) != rows:
                raise GqaConversionError(f"{name}: ragged head row counts")
            for row in head:
                if not isinstance(row, (list, tuple)) or len(row) == 0:
                    raise GqaConversionError(f"{name}: rows must be non-empty sequences")
                if dim is None:
                    dim = len(row)
                elif len(row) != dim:
                    raise GqaConversionError(f"{name}: ragged row widths")
                for x in row:
                    if not _is_number(x):
                        raise GqaConversionError(f"{name}: non-finite or bool value {x!r}")
        return rows, dim

    q_tokens, d_k = shape(queries, "queries")
    seq, d_k2 = shape(keys, "keys")
    seq_v, d_v = shape(values, "values")
    if d_k != d_k2:
        raise GqaConversionError("query/key head_dim mismatch")
    if seq != seq_v:
        raise GqaConversionError("key/value sequence length mismatch")
    if seq > MAX_SEQ:
        raise GqaConversionError(f"seq {seq} exceeds cap {MAX_SEQ}")
    if q_tokens > MAX_QUERIES:
        raise GqaConversionError(f"queries {q_tokens} exceeds cap {MAX_QUERIES}")
    if d_k > MAX_HEAD_DIM or d_v > MAX_HEAD_DIM:
        raise GqaConversionError(f"head_dim exceeds cap {MAX_HEAD_DIM}")
    return heads, q_tokens, seq, d_k, d_v


def _validate_groups(groups, heads):
    if not isinstance(groups, (list, tuple)) or len(groups) == 0:
        raise GqaConversionError("groups must be a non-empty sequence")
    seen = []
    normalised = []
    for group in groups:
        if not isinstance(group, (list, tuple)) or len(group) == 0:
            raise GqaConversionError("each group must be a non-empty sequence")
        members = []
        for h in group:
            if not isinstance(h, int) or isinstance(h, bool) or not 0 <= h < heads:
                raise GqaConversionError(f"invalid head index {h!r}")
            members.append(h)
            seen.append(h)
        normalised.append(tuple(sorted(members)))
    if sorted(seen) != list(range(heads)):
        raise GqaConversionError("groups must partition range(heads) exactly once")
    return tuple(sorted(normalised))


def _head_output(q_head, k_head, v_head):
    """Exact scaled dot-product attention for one head (stable softmax)."""
    d_k = len(k_head[0])
    scale = 1.0 / math.sqrt(d_k)
    v_cols = list(zip(*v_head))  # transpose once: column j of V
    out = []
    for q in q_head:
        scores = [sum(map(mul, q, k)) * scale for k in k_head]
        peak = max(scores)
        weights = [math.exp(s - peak) for s in scores]
        total = sum(weights)
        weights = [w / total for w in weights]
        out.append([sum(map(mul, weights, col)) for col in v_cols])
    return out


def attention_outputs(queries, keys, values, *, enabled=False):
    """Full MHA outputs: list per head of [q_tokens][d_v]."""
    _require_enabled(enabled)
    heads, _, _, _, _ = _validate_qkv(queries, keys, values)
    return [_head_output(queries[h], keys[h], values[h]) for h in range(heads)]


def _mean_pool(mats, group):
    """Mean of mats[h] over h in group, with shape/finiteness checks."""
    ref = mats[group[0]]
    if not isinstance(ref, (list, tuple)) or len(ref) == 0:
        raise GqaConversionError("each head must be a non-empty matrix")
    rows, dim = len(ref), len(ref[0])
    merged = [[0.0] * dim for _ in range(rows)]
    for h in group:
        mat = mats[h]
        if len(mat) != rows or any(len(r) != dim for r in mat):
            raise GqaConversionError("ragged K/V shapes inside group")
        for t in range(rows):
            row, acc = mat[t], merged[t]
            for j in range(dim):
                x = row[j]
                if not _is_number(x):
                    raise GqaConversionError("non-finite or bool K/V value")
                acc[j] += x
    inv = 1.0 / len(group)
    return [[x * inv for x in row] for row in merged]


def merged_keys_values(keys, values, groups, *, enabled=False):
    """Mean-pooled K/V per group: (group_keys, group_values)."""
    _require_enabled(enabled)
    if not isinstance(keys, (list, tuple)) or len(keys) == 0:
        raise GqaConversionError("keys must be a non-empty per-head sequence")
    heads = len(keys)
    # Reuse full validation via a dummy identity query set is wasteful;
    # validate K/V shapes directly through _validate_qkv with keys as queries
    # only when seq <= MAX_QUERIES would be wrong, so validate manually here
    # by piggy-backing on grouped_attention_outputs' checks in callers.
    # Here: structural checks sufficient for mean pooling.
    if not isinstance(values, (list, tuple)) or len(values) != heads:
        raise GqaConversionError("keys/values head count mismatch")
    groups = _validate_groups(groups, heads)
    group_keys = [_mean_pool(keys, group) for group in groups]
    group_values = [_mean_pool(values, group) for group in groups]
    return group_keys, group_values


def grouped_attention_outputs(queries, keys, values, groups, *, enabled=False):
    """Outputs when each group shares its mean-pooled K/V; Q stays per-head."""
    _require_enabled(enabled)
    heads, _, _, _, _ = _validate_qkv(queries, keys, values)
    groups = _validate_groups(groups, heads)
    group_keys, group_values = merged_keys_values(keys, values, groups, enabled=True)
    out = [None] * heads
    for gi, group in enumerate(groups):
        for h in group:
            out[h] = _head_output(queries[h], group_keys[gi], group_values[gi])
    return out


def _error_stats(full, grouped):
    sse = 0.0
    norm = 0.0
    max_abs = 0.0
    for head_full, head_grouped in zip(full, grouped):
        for row_f, row_g in zip(head_full, head_grouped):
            for a, b in zip(row_f, row_g):
                diff = b - a
                sse += diff * diff
                norm += a * a
                if abs(diff) > max_abs:
                    max_abs = abs(diff)
    if norm == 0.0:
        raise GqaConversionError(
            "calibration output is identically zero; nothing to certify against"
        )
    return math.sqrt(sse / norm), max_abs, sse, norm


def exact_rel_error(queries, keys, values, groups, *, enabled=False):
    """Exact (rel_frobenius_error, max_abs_deviation) of a grouping."""
    _require_enabled(enabled)
    full = attention_outputs(queries, keys, values, enabled=True)
    grouped = grouped_attention_outputs(queries, keys, values, groups, enabled=True)
    rel, max_abs, _, _ = _error_stats(full, grouped)
    return rel, max_abs


def plan_gqa_conversion(
    queries,
    keys,
    values,
    target_rel_error,
    *,
    max_groups=None,
    enabled=False,
):
    """Greedily merge KV heads while exact calibration error <= target.

    Refuses (fail-closed) if ``max_groups`` cannot be reached within the
    target.  With no ``max_groups``, returns the smallest grouping the
    greedy path reaches without breaking the target -- which may be the
    identity grouping (no merge) when heads are too dissimilar.
    """
    _require_enabled(enabled)
    if not _is_number(target_rel_error) or not 0.0 <= target_rel_error < 1.0:
        raise GqaConversionError("target_rel_error must be in [0, 1)")
    heads, q_tokens, seq, d_k, d_v = _validate_qkv(queries, keys, values)
    if max_groups is not None:
        if (
            not isinstance(max_groups, int)
            or isinstance(max_groups, bool)
            or not 1 <= max_groups <= heads
        ):
            raise GqaConversionError("max_groups must be an int in [1, heads]")
    work = heads ** 3 * q_tokens * seq * (d_k + d_v) // 8
    if work > MAX_WORK:
        raise GqaConversionError(
            f"exact-evaluation work estimate {work} exceeds cap {MAX_WORK}; "
            "reduce calibration size (never approximated silently)"
        )

    full = attention_outputs(queries, keys, values, enabled=True)
    # Certificate denominator; also rejects identically-zero calibration.
    _, _, _, norm = _error_stats(full, full)

    # Cache exact SSE of a candidate group (its heads under mean-pooled KV).
    group_sse_cache = {}

    def group_sse(group):
        cached = group_sse_cache.get(group)
        if cached is not None:
            return cached
        if len(group) == 1:
            group_sse_cache[group] = 0.0
            return 0.0
        gk = _mean_pool(keys, group)
        gv = _mean_pool(values, group)
        sse = 0.0
        for h in group:
            out = _head_output(queries[h], gk, gv)
            for row_f, row_g in zip(full[h], out):
                for a, b in zip(row_f, row_g):
                    diff = b - a
                    sse += diff * diff
        group_sse_cache[group] = sse
        return sse

    groups = [(h,) for h in range(heads)]
    current_sse = 0.0
    while len(groups) > 1:
        if max_groups is not None and len(groups) <= max_groups:
            break
        best = None  # (total_sse_after, i, j, merged_group)
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                merged = tuple(sorted(groups[i] + groups[j]))
                total = (
                    current_sse
                    - group_sse(groups[i])
                    - group_sse(groups[j])
                    + group_sse(merged)
                )
                candidate = (total, groups[i], groups[j], merged)
                if best is None or candidate[:3] < best[:3]:
                    best = candidate
        total_sse, gi, gj, merged = best
        rel = math.sqrt(max(total_sse, 0.0) / norm)
        if rel > target_rel_error:
            break
        groups = [g for g in groups if g != gi and g != gj] + [merged]
        groups.sort()
        current_sse = total_sse

    if max_groups is not None and len(groups) > max_groups:
        rel_now = math.sqrt(max(current_sse, 0.0) / norm)
        raise GqaConversionError(
            f"cannot reach max_groups={max_groups} within target "
            f"{target_rel_error}: stopped at {len(groups)} groups "
            f"(exact rel error {rel_now:.6g}); refusing degraded plan"
        )

    # Final certificate recomputed end-to-end, independent of greedy cache.
    rel, max_abs = exact_rel_error(queries, keys, values, groups, enabled=True)
    if rel > target_rel_error:  # defensive: cache/greedy must never lie
        raise GqaConversionError("internal certificate exceeds target; refusing")
    return GqaPlan(
        groups=tuple(groups),
        heads=heads,
        rel_error=rel,
        max_abs_deviation=max_abs,
        target_rel_error=float(target_rel_error),
    )


def assert_eval_error(queries, keys, values, groups, ceiling, *, enabled=False):
    """Shift guard: refuse a fresh set whose exact error exceeds ceiling."""
    _require_enabled(enabled)
    if not _is_number(ceiling) or not 0.0 <= ceiling < 1.0:
        raise GqaConversionError("ceiling must be in [0, 1)")
    rel, max_abs = exact_rel_error(queries, keys, values, groups, enabled=True)
    if rel > ceiling:
        raise GqaConversionError(
            f"eval exact rel error {rel:.6g} exceeds ceiling {ceiling}; "
            "grouping refused for this distribution (fall back to full KV)"
        )
    return rel, max_abs


def kv_storage_bytes(
    *,
    layers,
    seq,
    heads,
    groups,
    head_dim,
    bytes_per_elem,
    enabled=False,
):
    """KV-cache bytes before/after grouping, metadata charged to grouped.

    Returns dict with ``full_bytes``, ``grouped_bytes`` (including a
    1-byte-per-head-per-layer group-assignment table) and ``ratio``.
    Geometry is caller-declared; nothing is measured from a real model.
    """
    _require_enabled(enabled)
    for name, value in (
        ("layers", layers),
        ("seq", seq),
        ("heads", heads),
        ("groups", groups),
        ("head_dim", head_dim),
        ("bytes_per_elem", bytes_per_elem),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise GqaConversionError(f"{name} must be a positive int")
    if groups > heads:
        raise GqaConversionError("groups cannot exceed heads")
    per_head = 2 * layers * seq * head_dim * bytes_per_elem  # K and V
    full = per_head * heads
    grouped = per_head * groups + layers * heads  # assignment metadata
    return {
        "full_bytes": full,
        "grouped_bytes": grouped,
        "ratio": grouped / full,
        "metadata_bytes": layers * heads,
    }
