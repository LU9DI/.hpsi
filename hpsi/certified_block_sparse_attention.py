"""Certified block-sparse attention (opt-in, standalone, stdlib only).

Gap: at long context, decode re-reads the whole KV cache every token.
Tiled online-softmax attention (queued night10) computes every block;
streaming KV windows evict old tokens heuristically (lossy, no bound).
This slice instead *skips* whole KV blocks for a given query only when
a rigorous bound proves their total softmax mass is negligible, and
returns a certificate for the output error. Nothing is evicted: the
next query may need those blocks.

Bound: each sealed KV block carries small metadata computed once when
the block is written -- key centroid ``c``, radius ``r = max_j ||k_j-c||``
and ``max_j ||v_j||``. For any key in the block, by Cauchy-Schwarz,

    q.k_j / sqrt(d) <= q.c / sqrt(d) + ||q|| * r / sqrt(d)

so the block's total unnormalised softmax mass is at most
``len(block) * exp(that bound)`` without reading the block's K/V.
Blocks are visited in descending bound order and computed exactly
(online softmax, token by token, never a dense attention matrix)
until the remaining blocks' mass bound ``Bo`` satisfies
``Bo <= epsilon * S_kept``. Then the true omitted mass fraction
``f = S_omit / (S_kept + S_omit) <= Bo / (S_kept + Bo) <= epsilon``.

Output certificate: ``out_exact = (1-f) * out_kept + f * out_omit``
with ``out_omit`` a convex combination of omitted values, hence
``||out_exact - out_kept|| <= f * (||out_kept|| + max_omit ||v||)``.
If the caller sets ``max_output_error`` and the certificate exceeds
it, the remaining blocks are computed exactly (fallback, flagged) --
quality trava over speed, never a silent approximation.

Skipped blocks are never loaded: each block is ``(meta, load)`` where
``load()`` returns ``(keys, values)`` and is only called for blocks
actually computed. The certificate is only as good as the metadata:
a wrong (too small) radius invalidates the bound, so metadata must
be built by :func:`build_metadata` when the block is sealed, not
trusted from an untrusted source. Caller passes only causally
allowed blocks; masking inside a block is out of scope.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

__all__ = [
    "BlockMeta",
    "BlockSparseError",
    "CertifiedAttentionResult",
    "build_metadata",
    "certified_attention",
    "metadata_byte_plan",
]


class BlockSparseError(ValueError):
    """Fail-closed validation error; no partial result is returned."""


def _is_number(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _validate_vector(vec: object, dim: int, what: str) -> tuple[float, ...]:
    if not isinstance(vec, (list, tuple)) or len(vec) != dim:
        raise BlockSparseError(f"{what}: expected vector of length {dim}")
    if not all(_is_number(v) for v in vec):
        raise BlockSparseError(f"{what}: non-finite or non-numeric component")
    return tuple(float(v) for v in vec)


@dataclass(frozen=True)
class BlockMeta:
    centroid: tuple[float, ...]
    radius: float
    max_value_norm: float
    length: int


@dataclass(frozen=True)
class CertifiedAttentionResult:
    output: tuple[float, ...]
    blocks_total: int
    blocks_computed: int
    blocks_skipped: int
    tokens_computed: int
    omitted_mass_bound_fraction: float
    output_error_certificate: float
    exact_fallback: bool
    dense_materialized: int = 0


def build_metadata(keys: Sequence[Sequence[float]],
                   values: Sequence[Sequence[float]]) -> BlockMeta:
    """Seal-time metadata for one KV block (computed once, then resident)."""
    if not isinstance(keys, (list, tuple)) or not keys:
        raise BlockSparseError("keys: expected non-empty sequence")
    if not isinstance(values, (list, tuple)) or len(values) != len(keys):
        raise BlockSparseError("values: length must match keys")
    first = keys[0]
    if not isinstance(first, (list, tuple)) or not first:
        raise BlockSparseError("keys: expected non-empty vectors")
    dim = len(first)
    ks = [_validate_vector(k, dim, "key") for k in keys]
    vs = [_validate_vector(v, dim, "value") for v in values]
    centroid = tuple(sum(k[i] for k in ks) / len(ks) for i in range(dim))
    radius = max(math.dist(k, centroid) for k in ks)
    max_value_norm = max(math.sqrt(sum(x * x for x in v)) for v in vs)
    return BlockMeta(centroid=centroid, radius=radius,
                     max_value_norm=max_value_norm, length=len(ks))


def metadata_byte_plan(dim: int, block_len: int, bytes_per_elem: int = 2) -> dict:
    """Resident metadata bytes vs the block's KV bytes (formula, no alloc)."""
    for name, val in (("dim", dim), ("block_len", block_len),
                      ("bytes_per_elem", bytes_per_elem)):
        if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
            raise BlockSparseError(f"{name}: expected positive int")
    meta_bytes = (dim + 2) * bytes_per_elem
    kv_bytes = 2 * block_len * dim * bytes_per_elem
    return {"metadata_bytes": meta_bytes, "kv_bytes": kv_bytes,
            "metadata_fraction_of_kv": meta_bytes / kv_bytes}


def _validate_meta(meta: object, dim: int) -> BlockMeta:
    if not isinstance(meta, BlockMeta):
        raise BlockSparseError("block meta: expected BlockMeta")
    _validate_vector(meta.centroid, dim, "centroid")
    if not _is_number(meta.radius) or meta.radius < 0:
        raise BlockSparseError("radius: expected finite number >= 0")
    if not _is_number(meta.max_value_norm) or meta.max_value_norm < 0:
        raise BlockSparseError("max_value_norm: expected finite number >= 0")
    if not isinstance(meta.length, int) or isinstance(meta.length, bool) \
            or meta.length <= 0:
        raise BlockSparseError("length: expected positive int")
    return meta


def certified_attention(
    query: Sequence[float],
    blocks: Sequence[tuple[BlockMeta, Callable[[], tuple]]],
    *,
    enabled: bool = False,
    epsilon: float = 1e-3,
    max_output_error: float | None = None,
) -> CertifiedAttentionResult:
    """Exact attention over kept blocks; certified skip of the rest.

    ``epsilon`` bounds the omitted softmax mass fraction. Opt-in only:
    ``enabled`` must be exactly ``True``.
    """
    if enabled is not True:
        raise BlockSparseError("certified block-sparse attention is opt-in: "
                               "pass enabled=True")
    if not _is_number(epsilon) or not (0.0 < epsilon < 1.0):
        raise BlockSparseError("epsilon: expected finite number in (0, 1)")
    if max_output_error is not None and (
            not _is_number(max_output_error) or max_output_error <= 0):
        raise BlockSparseError("max_output_error: expected finite number > 0")
    if not isinstance(query, (list, tuple)) or not query:
        raise BlockSparseError("query: expected non-empty vector")
    dim = len(query)
    q = _validate_vector(query, dim, "query")
    if not isinstance(blocks, (list, tuple)) or not blocks:
        raise BlockSparseError("blocks: expected non-empty sequence")
    parsed: list[tuple[BlockMeta, Callable]] = []
    for entry in blocks:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise BlockSparseError("block: expected (meta, load) pair")
        meta, load = entry
        if not callable(load):
            raise BlockSparseError("block load: expected callable")
        parsed.append((_validate_meta(meta, dim), load))

    scale = 1.0 / math.sqrt(dim)
    q_norm = math.sqrt(sum(x * x for x in q))
    upper = []
    for meta, _ in parsed:
        bound = (sum(qi * ci for qi, ci in zip(q, meta.centroid))
                 + q_norm * meta.radius) * scale
        upper.append(bound)
    shift = max(upper)
    # Per-block upper bound on unnormalised mass, in exp(logit - shift) space.
    mass_bound = [meta.length * math.exp(u - shift)
                  for (meta, _), u in zip(parsed, upper)]
    order = sorted(range(len(parsed)), key=lambda i: upper[i], reverse=True)

    kept_mass = 0.0
    accum = [0.0] * dim
    computed: list[int] = []
    remaining_bound = sum(mass_bound)
    tokens_computed = 0

    def compute_block(idx: int) -> None:
        nonlocal kept_mass, tokens_computed
        meta, load = parsed[idx]
        loaded = load()
        if not isinstance(loaded, (list, tuple)) or len(loaded) != 2:
            raise BlockSparseError("load(): expected (keys, values)")
        keys, values = loaded
        if not isinstance(keys, (list, tuple)) or len(keys) != meta.length \
                or not isinstance(values, (list, tuple)) \
                or len(values) != meta.length:
            raise BlockSparseError("load(): block length does not match metadata")
        for k_raw, v_raw in zip(keys, values):
            k = _validate_vector(k_raw, dim, "key")
            v = _validate_vector(v_raw, dim, "value")
            logit = sum(qi * ki for qi, ki in zip(q, k)) * scale
            w = math.exp(logit - shift)
            kept_mass += w
            for i in range(dim):
                accum[i] += w * v[i]
        tokens_computed += meta.length
        computed.append(idx)

    skipped: list[int] = []
    for pos, idx in enumerate(order):
        if kept_mass > 0.0 and remaining_bound <= epsilon * kept_mass:
            skipped = order[pos:]
            break
        remaining_bound -= mass_bound[idx]
        compute_block(idx)
    else:
        remaining_bound = 0.0

    if kept_mass <= 0.0:
        raise BlockSparseError("degenerate attention: zero kept mass")
    output = tuple(a / kept_mass for a in accum)

    if skipped:
        f_bound = remaining_bound / (kept_mass + remaining_bound)
        max_v_omit = max(parsed[i][0].max_value_norm for i in skipped)
        out_norm = math.sqrt(sum(x * x for x in output))
        certificate = f_bound * (out_norm + max_v_omit)
    else:
        f_bound = 0.0
        certificate = 0.0

    exact_fallback = False
    if skipped and max_output_error is not None and certificate > max_output_error:
        for idx in skipped:
            compute_block(idx)
        skipped = []
        f_bound = 0.0
        certificate = 0.0
        exact_fallback = True
        output = tuple(a / kept_mass for a in accum)

    return CertifiedAttentionResult(
        output=output,
        blocks_total=len(parsed),
        blocks_computed=len(computed),
        blocks_skipped=len(skipped),
        tokens_computed=tokens_computed,
        omitted_mass_bound_fraction=f_bound,
        output_error_certificate=certificate,
        exact_fallback=exact_fallback,
    )
