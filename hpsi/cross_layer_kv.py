"""Opt-in cross-layer KV sharing with an exact error certificate.

Standalone reference slice for HPSI (stdlib only, nothing imports this
module by default). Adjacent transformer layers sometimes hold similar
K/V tensors; this module stores ONE merged copy for an adjacent pair
(element-wise mean of the two layers' K and of their V) and lets both
layers read that copy, halving the stored elements for the pair.

Sharing is never assumed: a pair is accepted only if the *exact*
relative Frobenius error of the merged copy against BOTH originals
(K and V combined) is <= the caller's budget, computed on the tensors
actually handed in. Otherwise both layers are stored verbatim. The
certificate therefore covers exactly the measured tensors and nothing
else: it is not a quality/PPL claim, it does not bound attention-output
error, and it says nothing about future tokens or other prompts.

Fail-closed: ``enabled`` must be exactly ``True``; shapes must match
across layers; bool/NaN/inf and ragged input are rejected; size caps
bound the reference implementation. Input is never mutated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

MAX_LAYERS = 128
MAX_ROWS = 65_536
MAX_COLS = 8_192
MAX_ELEMENTS = 8_388_608  # total K+V elements across all layers

Matrix = tuple[tuple[float, ...], ...]
LayerKV = tuple[Matrix, Matrix]  # (K, V)


@dataclass(frozen=True)
class CrossLayerKVPlan:
    """Result of :func:`plan_cross_layer_kv`.

    ``assignments[i]`` is the index into ``stored`` that layer ``i``
    reads. ``certificates[i]`` is the exact relative Frobenius error
    of that stored copy against layer ``i``'s original K/V (0.0 for
    layers stored verbatim). ``shared_pairs`` lists accepted
    ``(i, i + 1)`` adjacent pairs.
    """

    assignments: tuple[int, ...]
    stored: tuple[LayerKV, ...]
    certificates: tuple[float, ...]
    shared_pairs: tuple[tuple[int, int], ...]
    original_elements: int
    stored_elements: int

    @property
    def stored_ratio(self) -> float:
        return self.stored_elements / self.original_elements


def _check_enabled(enabled: object) -> None:
    if enabled is not True:
        raise ValueError("cross-layer KV sharing is opt-in: enabled=True required")


def _validate_matrix(mat: object, name: str) -> Matrix:
    if isinstance(mat, (str, bytes)) or not hasattr(mat, "__iter__"):
        raise TypeError(f"{name} must be a sequence of rows")
    rows: list[tuple[float, ...]] = []
    width: int | None = None
    for row in mat:  # type: ignore[union-attr]
        if isinstance(row, (str, bytes)) or not hasattr(row, "__iter__"):
            raise TypeError(f"{name} rows must be sequences of numbers")
        vals: list[float] = []
        for v in row:  # type: ignore[union-attr]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise TypeError(f"{name} entries must be real numbers, not bool")
            f = float(v)
            if not math.isfinite(f):
                raise ValueError(f"{name} entries must be finite")
            vals.append(f)
        if width is None:
            width = len(vals)
            if width == 0 or width > MAX_COLS:
                raise ValueError(f"{name} width must be in 1..{MAX_COLS}")
        elif len(vals) != width:
            raise ValueError(f"{name} is ragged")
        rows.append(tuple(vals))
        if len(rows) > MAX_ROWS:
            raise ValueError(f"{name} exceeds {MAX_ROWS} rows")
    if not rows:
        raise ValueError(f"{name} must have at least one row")
    return tuple(rows)


def _rel_error(merged: LayerKV, original: LayerKV) -> float:
    """Exact ||merged-original||_F / ||original||_F over K and V."""
    num = 0.0
    den = 0.0
    for m_mat, o_mat in zip(merged, original):
        for m_row, o_row in zip(m_mat, o_mat):
            for m, o in zip(m_row, o_row):
                d = m - o
                num += d * d
                den += o * o
    if den == 0.0:
        return 0.0 if num == 0.0 else math.inf
    return math.sqrt(num / den)


def _mean_layer(a: LayerKV, b: LayerKV) -> LayerKV:
    def mean_mat(x: Matrix, y: Matrix) -> Matrix:
        return tuple(
            tuple((u + v) / 2.0 for u, v in zip(x_row, y_row))
            for x_row, y_row in zip(x, y)
        )

    return (mean_mat(a[0], b[0]), mean_mat(a[1], b[1]))


def plan_cross_layer_kv(
    layers: object,
    *,
    enabled: bool = False,
    max_rel_error: float = 0.0,
) -> CrossLayerKVPlan:
    """Plan adjacent-pair KV sharing under an exact error budget.

    Greedy left-to-right over non-overlapping adjacent pairs
    ``(0,1), (2,3), ...`` as they become available: pair ``(i, i+1)``
    is merged iff both layers' exact relative errors against the
    merged mean are ``<= max_rel_error``; otherwise layer ``i`` is
    stored verbatim and pairing retries at ``i+1``. With the default
    budget ``0.0`` only bit-identical adjacent layers share.
    """
    _check_enabled(enabled)
    if isinstance(max_rel_error, bool) or not isinstance(
        max_rel_error, (int, float)
    ):
        raise TypeError("max_rel_error must be a real number")
    budget = float(max_rel_error)
    if not math.isfinite(budget) or budget < 0.0 or budget > 1.0:
        raise ValueError("max_rel_error must be finite and in [0, 1]")
    if isinstance(layers, (str, bytes)) or not hasattr(layers, "__iter__"):
        raise TypeError("layers must be a sequence of (K, V) pairs")
    raw = list(layers)  # type: ignore[arg-type]
    if not raw or len(raw) > MAX_LAYERS:
        raise ValueError(f"layers must contain 1..{MAX_LAYERS} entries")

    parsed: list[LayerKV] = []
    shape: tuple[tuple[int, int], tuple[int, int]] | None = None
    total = 0
    for idx, entry in enumerate(raw):
        if isinstance(entry, (str, bytes)) or not hasattr(entry, "__iter__"):
            raise TypeError(f"layers[{idx}] must be a (K, V) pair")
        pair = list(entry)  # type: ignore[arg-type]
        if len(pair) != 2:
            raise ValueError(f"layers[{idx}] must be exactly (K, V)")
        k = _validate_matrix(pair[0], f"layers[{idx}].K")
        v = _validate_matrix(pair[1], f"layers[{idx}].V")
        cur = ((len(k), len(k[0])), (len(v), len(v[0])))
        if shape is None:
            shape = cur
        elif cur != shape:
            raise ValueError("all layers must share identical K/V shapes")
        total += cur[0][0] * cur[0][1] + cur[1][0] * cur[1][1]
        if total > MAX_ELEMENTS:
            raise ValueError(f"total elements exceed cap {MAX_ELEMENTS}")
        parsed.append((k, v))

    assert shape is not None
    per_layer = shape[0][0] * shape[0][1] + shape[1][0] * shape[1][1]

    assignments: list[int] = []
    stored: list[LayerKV] = []
    certificates: list[float] = []
    shared: list[tuple[int, int]] = []
    i = 0
    while i < len(parsed):
        merged = None
        err_i = err_next = math.inf
        if i + 1 < len(parsed):
            merged = _mean_layer(parsed[i], parsed[i + 1])
            err_i = _rel_error(merged, parsed[i])
            err_next = _rel_error(merged, parsed[i + 1])
        if merged is not None and err_i <= budget and err_next <= budget:
            slot = len(stored)
            stored.append(merged)
            assignments.extend((slot, slot))
            certificates.extend((err_i, err_next))
            shared.append((i, i + 1))
            i += 2
        else:
            assignments.append(len(stored))
            stored.append(parsed[i])
            certificates.append(0.0)
            i += 1

    return CrossLayerKVPlan(
        assignments=tuple(assignments),
        stored=tuple(stored),
        certificates=tuple(certificates),
        shared_pairs=tuple(shared),
        original_elements=per_layer * len(parsed),
        stored_elements=per_layer * len(stored),
    )


def reconstruct_layer(plan: CrossLayerKVPlan, layer: int) -> LayerKV:
    """Return a deep copy of the (K, V) that ``layer`` reads."""
    if not isinstance(plan, CrossLayerKVPlan):
        raise TypeError("plan must be a CrossLayerKVPlan")
    if isinstance(layer, bool) or not isinstance(layer, int):
        raise TypeError("layer must be an int")
    if layer < 0 or layer >= len(plan.assignments):
        raise ValueError("layer index out of range")
    k, v = plan.stored[plan.assignments[layer]]
    return (
        tuple(tuple(row) for row in k),
        tuple(tuple(row) for row in v),
    )


def bytes_accounting(
    plan: CrossLayerKVPlan, *, bytes_per_element: int = 2
) -> tuple[int, int]:
    """(original_bytes, stored_bytes) at an assumed element width.

    Pure accounting: the merged mean is assumed stored at the same
    width as the originals; no dtype conversion is performed here.
    """
    if not isinstance(plan, CrossLayerKVPlan):
        raise TypeError("plan must be a CrossLayerKVPlan")
    if isinstance(bytes_per_element, bool) or not isinstance(
        bytes_per_element, int
    ):
        raise TypeError("bytes_per_element must be an int")
    if bytes_per_element < 1 or bytes_per_element > 8:
        raise ValueError("bytes_per_element must be in 1..8")
    return (
        plan.original_elements * bytes_per_element,
        plan.stored_elements * bytes_per_element,
    )
