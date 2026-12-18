"""Opt-in exact sequence packing (varlen) for batched prefill.

Gap: every queued slice assumes either one sequence at a time or a padded
batch.  Padding a batch of prompts to the longest prompt wastes prefill
compute and activation memory on pad tokens -- with skewed prompt lengths
(many short, few long, the normal local-serving case) most slots are pads.
Sequence packing (varlen attention, as in FlashAttention's ``cu_seqlens``
interface) concatenates several sequences into one row of ``max_len``
tokens and lets attention see only same-segment, causal keys.  The result
is *identical* to running each sequence alone, provided two things reset
at segment boundaries: the causal mask (block-diagonal) and the position
ids (RoPE must restart at 0 per segment, not continue across the row).

This module is the exact reference for that contract:

* :func:`pack_sequences` -- deterministic first-fit-decreasing bin packing
  of sequence lengths into rows of ``max_len``; a sequence longer than
  ``max_len`` is rejected (splitting it is chunked prefill, night15, not
  packing), never silently truncated.
* :meth:`PackedBatch.position_ids` -- per-row positions restarting at 0
  for every segment (the RoPE correctness point).
* :func:`packed_causal_attention` -- online-softmax attention over one
  packed row, segment-restricted and causal, with no dense mask or score
  matrix materialised (``dense_mask_materialized=0`` in stats).
* :func:`unpack_rows` -- split flat per-row outputs back to per-sequence
  outputs in the original input order.

Packing reduces prefill slots (compute + activations); it does NOT reduce
KV bytes of retained sequences and does nothing for decode.  Stdlib only,
strict opt-in (``enabled=True`` exactly; ``1`` does not count),
fail-closed.  Nothing imports this module yet; defaults elsewhere are
unchanged.  Reference implementation: no speed claim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "SequencePackingError",
    "Segment",
    "PackedBatch",
    "pack_sequences",
    "packed_causal_attention",
    "unpack_rows",
    "activation_bytes",
]


class SequencePackingError(ValueError):
    """Raised on any invalid input; no partial result is returned."""


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise SequencePackingError(
            "sequence packing is opt-in: pass enabled=True exactly"
        )


def _check_positive_int(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise SequencePackingError(f"{what} must be a positive int")
    return value


@dataclass(frozen=True)
class Segment:
    """One sequence placed inside a packed row."""

    seq_index: int  # index into the original lengths list
    start: int  # offset within the row
    length: int

    @property
    def end(self) -> int:
        return self.start + self.length


@dataclass(frozen=True)
class PackedBatch:
    """A packing plan: rows of segments, each row at most ``max_len``."""

    lengths: tuple[int, ...]
    max_len: int
    rows: tuple[tuple[Segment, ...], ...]

    @property
    def total_tokens(self) -> int:
        return sum(self.lengths)

    @property
    def packed_slots(self) -> int:
        """Slots actually processed: rows * max_len (tail pad included)."""
        return len(self.rows) * self.max_len

    @property
    def padded_baseline_slots(self) -> int:
        """Slots a padded batch would process: n_seq * max length."""
        return len(self.lengths) * max(self.lengths)

    @property
    def slot_saving_fraction(self) -> float:
        base = self.padded_baseline_slots
        return 1.0 - self.packed_slots / base if base else 0.0

    def position_ids(self, row: int) -> tuple[int, ...]:
        """Positions for one row, restarting at 0 per segment (RoPE)."""
        if isinstance(row, bool) or not isinstance(row, int) or not (
            0 <= row < len(self.rows)
        ):
            raise SequencePackingError("row index out of range")
        out: list[int] = []
        for seg in self.rows[row]:
            out.extend(range(seg.length))
        return tuple(out)

    def stats(self) -> dict:
        return {
            "sequences": len(self.lengths),
            "rows": len(self.rows),
            "max_len": self.max_len,
            "total_tokens": self.total_tokens,
            "packed_slots": self.packed_slots,
            "padded_baseline_slots": self.padded_baseline_slots,
            "slot_saving_fraction": self.slot_saving_fraction,
            "dense_mask_materialized": 0,
        }


def pack_sequences(lengths, max_len, *, enabled=False) -> PackedBatch:
    """First-fit-decreasing packing of ``lengths`` into rows of ``max_len``.

    Deterministic: sequences are placed longest-first, ties broken by
    original index; each goes into the first row with room.  Fail-closed
    on empty/non-int/non-positive lengths and on any length > ``max_len``.
    """
    _require_enabled(enabled)
    max_len = _check_positive_int(max_len, "max_len")
    if isinstance(lengths, (str, bytes)) or not hasattr(lengths, "__iter__"):
        raise SequencePackingError("lengths must be a sequence of ints")
    lens = tuple(
        _check_positive_int(x, "each length") for x in lengths
    )
    if not lens:
        raise SequencePackingError("lengths must be non-empty")
    if max(lens) > max_len:
        raise SequencePackingError(
            "a sequence longer than max_len cannot be packed; "
            "use chunked prefill instead of truncating"
        )
    order = sorted(range(len(lens)), key=lambda i: (-lens[i], i))
    rows: list[list[Segment]] = []
    used: list[int] = []
    for i in order:
        placed = False
        for r in range(len(rows)):
            if used[r] + lens[i] <= max_len:
                rows[r].append(Segment(i, used[r], lens[i]))
                used[r] += lens[i]
                placed = True
                break
        if not placed:
            rows.append([Segment(i, 0, lens[i])])
            used.append(lens[i])
    # Segments within a row are already in placement order with ascending
    # starts; freeze as-is.
    return PackedBatch(lens, max_len, tuple(tuple(r) for r in rows))


def _check_matrix(mat, what: str) -> tuple[tuple[float, ...], ...]:
    if isinstance(mat, (str, bytes)) or not hasattr(mat, "__iter__"):
        raise SequencePackingError(f"{what} must be a sequence of vectors")
    rows = []
    dim = None
    for vec in mat:
        if isinstance(vec, (str, bytes)) or not hasattr(vec, "__iter__"):
            raise SequencePackingError(f"{what} rows must be vectors")
        out = []
        for x in vec:
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                raise SequencePackingError(f"{what} contains a non-number")
            fx = float(x)
            if not math.isfinite(fx):
                raise SequencePackingError(f"{what} contains NaN/inf")
            out.append(fx)
        if not out:
            raise SequencePackingError(f"{what} rows must be non-empty")
        if dim is None:
            dim = len(out)
        elif len(out) != dim:
            raise SequencePackingError(f"{what} is ragged")
        rows.append(tuple(out))
    if not rows:
        raise SequencePackingError(f"{what} must be non-empty")
    return tuple(rows)


def packed_causal_attention(q, k, v, segments, *, scale=None, enabled=False):
    """Exact causal attention over one packed row (single head).

    ``q``/``k``/``v`` are flat per-token vectors for the row's real tokens
    (no tail pad); ``segments`` are :class:`Segment`-like ``(start,
    length)`` pairs that must tile ``[0, n_tokens)`` exactly, in order.
    Each query attends only to keys of its own segment at positions
    ``<=`` its own.  Online softmax; no dense mask/scores materialised.
    Returns a tuple of output vectors, one per token.
    """
    _require_enabled(enabled)
    qm = _check_matrix(q, "q")
    km = _check_matrix(k, "k")
    vm = _check_matrix(v, "v")
    n = len(qm)
    if len(km) != n or len(vm) != n:
        raise SequencePackingError("q, k, v must have the same token count")
    if len(km[0]) != len(qm[0]):
        raise SequencePackingError("q and k head dims differ")
    if scale is None:
        scale = 1.0 / math.sqrt(len(qm[0]))
    elif (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(float(scale))
        or float(scale) <= 0
    ):
        raise SequencePackingError("scale must be a positive finite number")
    scale = float(scale)

    segs: list[tuple[int, int]] = []
    expect = 0
    for seg in segments:
        try:
            start, length = seg.start, seg.length
        except AttributeError:
            try:
                start, length = seg
            except (TypeError, ValueError) as exc:
                raise SequencePackingError(
                    "segments must be Segment or (start, length)"
                ) from exc
        start = _check_positive_int(start + 1, "segment start+1") - 1
        length = _check_positive_int(length, "segment length")
        if start != expect:
            raise SequencePackingError(
                "segments must tile the row exactly, in order, no gaps"
            )
        expect = start + length
        segs.append((start, length))
    if not segs or expect != n:
        raise SequencePackingError("segments must cover every token exactly")

    d_v = len(vm[0])
    out: list[tuple[float, ...]] = []
    for start, length in segs:
        for qi in range(start, start + length):
            m = -math.inf
            denom = 0.0
            acc = [0.0] * d_v
            for kj in range(start, qi + 1):  # same segment, causal only
                score = scale * sum(a * b for a, b in zip(qm[qi], km[kj]))
                if score > m:
                    if denom:
                        shrink = math.exp(m - score)
                        denom *= shrink
                        acc = [a * shrink for a in acc]
                    m = score
                w = math.exp(score - m)
                denom += w
                vj = vm[kj]
                for t in range(d_v):
                    acc[t] += w * vj[t]
            out.append(tuple(a / denom for a in acc))
    return tuple(out)


def unpack_rows(batch: PackedBatch, row_outputs) -> tuple[tuple, ...]:
    """Split per-row flat outputs back to per-sequence, original order.

    ``row_outputs[r]`` must hold exactly the row's real-token outputs.
    """
    if not isinstance(batch, PackedBatch):
        raise SequencePackingError("batch must be a PackedBatch")
    rows = list(row_outputs)
    if len(rows) != len(batch.rows):
        raise SequencePackingError("row_outputs must match the row count")
    per_seq: list[tuple | None] = [None] * len(batch.lengths)
    for r, segs in enumerate(batch.rows):
        outs = tuple(rows[r])
        need = sum(s.length for s in segs)
        if len(outs) != need:
            raise SequencePackingError(
                "row output length does not match the row's real tokens"
            )
        for s in segs:
            per_seq[s.seq_index] = outs[s.start : s.end]
    if any(x is None for x in per_seq):  # pragma: no cover - plan invariant
        raise SequencePackingError("packing plan lost a sequence")
    return tuple(per_seq)  # type: ignore[return-value]


def activation_bytes(slots: int, hidden: int, *, dtype_bytes: int = 2) -> int:
    """Bytes of one hidden-state activation buffer for ``slots`` tokens."""
    slots = _check_positive_int(slots, "slots")
    hidden = _check_positive_int(hidden, "hidden")
    dtype_bytes = _check_positive_int(dtype_bytes, "dtype_bytes")
    return slots * hidden * dtype_bytes
