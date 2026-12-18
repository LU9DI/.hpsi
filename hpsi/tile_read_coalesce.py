"""Seek-ordered, coalesced tile-read planner (opt-in, fail-closed).

Gap addressed: a compressed model streamed tile-by-tile from disk is
usually requested in compute order, which need not match file order.
On a spinning HDD every non-contiguous read costs a seek (~ms), so
thousands of tiles per token can dominate decode time even when the
compressed bytes are small. Prefetching (queued night14) hides latency
but keeps the same seek pattern; tile reads (#170) define *what* to
read, not the physical read order.

This planner, within each dependency barrier (e.g. one layer: tiles of
barrier b must all be available before barrier b+1 compute starts, but
inside a barrier order is free), sorts requests by file offset and
merges adjacent/nearby tiles into single reads when the gap waste is
within ``max_gap_bytes`` and the merged read fits ``max_buffer_bytes``
(the resident buffer bound). A single tile larger than the buffer is
chunked into buffer-sized reads. The bytes delivered per tile are
exactly the requested bytes: same math, same quality, no dense
materialization, no decompression change.

Trade-offs are reported, not hidden: gap bytes read and discarded,
max displacement of a tile vs request order, and bytes read before the
first-requested tile completes (head-of-line delay). On NVMe, where
seeks are ~free, coalescing can be neutral or worse if gaps are large;
the cost model makes that explicit before enabling.

Standalone staging module: stdlib only, nothing imports it yet,
default behaviour of the runtime is unchanged (opt-in ``enabled=True``
required, strict identity check).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


class TileReadError(ValueError):
    """Raised on any invalid input; no partial plan/result is returned."""


def _check_int(name: str, value: object, lo: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TileReadError(f"{name} must be int, got {type(value).__name__}")
    if value < lo:
        raise TileReadError(f"{name} must be >= {lo}, got {value}")
    return value


@dataclass(frozen=True)
class TileRequest:
    tile_id: str
    offset: int
    length: int
    barrier: int = 0


@dataclass(frozen=True)
class Segment:
    tile_id: str
    read_rel: int   # offset of this segment inside the planned read
    tile_rel: int   # offset of this segment inside the tile
    length: int


@dataclass(frozen=True)
class PlannedRead:
    offset: int
    length: int
    barrier: int
    segments: tuple[Segment, ...]


@dataclass(frozen=True)
class ReadPlan:
    reads: tuple[PlannedRead, ...]
    tiles: int
    bytes_requested: int
    bytes_read: int
    gap_bytes_wasted: int
    naive_reads: int
    planned_reads: int
    naive_seeks: int
    planned_seeks: int
    max_buffer_used: int
    max_displacement: int
    first_tile_bytes_before: int

    def estimated_seconds(self, seek_seconds: float,
                          bytes_per_second: float) -> tuple[float, float]:
        """(naive, planned) under an explicit, caller-supplied cost model."""
        for name, v in (("seek_seconds", seek_seconds),
                        ("bytes_per_second", bytes_per_second)):
            if isinstance(v, bool) or not isinstance(v, (int, float)) \
                    or not math.isfinite(v) or v <= 0:
                raise TileReadError(f"{name} must be a positive finite number")
        naive = self.naive_seeks * seek_seconds \
            + self.bytes_requested / bytes_per_second
        planned = self.planned_seeks * seek_seconds \
            + self.bytes_read / bytes_per_second
        return naive, planned


def _seeks(spans: list[tuple[int, int]]) -> int:
    seeks, prev_end = 0, None
    for offset, length in spans:
        if prev_end is None or offset != prev_end:
            seeks += 1
        prev_end = offset + length
    return seeks


def plan_tile_reads(requests, *, enabled=False, max_gap_bytes=65536,
                    max_buffer_bytes=8 * 1024 * 1024) -> ReadPlan:
    if enabled is not True:
        raise TileReadError("opt-in required: enabled=True")
    _check_int("max_gap_bytes", max_gap_bytes, 0)
    _check_int("max_buffer_bytes", max_buffer_bytes, 1)
    if not isinstance(requests, (list, tuple)) or not requests:
        raise TileReadError("requests must be a non-empty list/tuple")

    reqs: list[TileRequest] = []
    seen: set[str] = set()
    for r in requests:
        if not isinstance(r, TileRequest):
            raise TileReadError("each request must be a TileRequest")
        if not isinstance(r.tile_id, str) or not r.tile_id:
            raise TileReadError("tile_id must be a non-empty str")
        if r.tile_id in seen:
            raise TileReadError(f"duplicate tile_id {r.tile_id!r}")
        seen.add(r.tile_id)
        _check_int("offset", r.offset, 0)
        _check_int("length", r.length, 1)
        _check_int("barrier", r.barrier, 0)
        reqs.append(r)

    # Tiles partition the container: overlapping ranges are a bug upstream.
    by_offset = sorted(reqs, key=lambda r: (r.offset, r.tile_id))
    for a, b in zip(by_offset, by_offset[1:]):
        if b.offset < a.offset + a.length:
            raise TileReadError(
                f"overlapping tiles {a.tile_id!r} and {b.tile_id!r}")

    naive_seeks = _seeks([(r.offset, r.length) for r in reqs])

    ordered = sorted(reqs, key=lambda r: (r.barrier, r.offset, r.tile_id))
    reads: list[PlannedRead] = []
    # Open merged read being built: [start, end, barrier, segments]
    cur: list | None = None

    def flush() -> None:
        nonlocal cur
        if cur is not None:
            reads.append(PlannedRead(cur[0], cur[1] - cur[0], cur[2],
                                     tuple(cur[3])))
            cur = None

    for r in ordered:
        if r.length > max_buffer_bytes:
            flush()
            done = 0
            while done < r.length:
                n = min(max_buffer_bytes, r.length - done)
                reads.append(PlannedRead(
                    r.offset + done, n, r.barrier,
                    (Segment(r.tile_id, 0, done, n),)))
                done += n
            continue
        if cur is not None and r.barrier == cur[2]:
            gap = r.offset - cur[1]
            merged = r.offset + r.length - cur[0]
            if 0 <= gap <= max_gap_bytes and merged <= max_buffer_bytes:
                cur[3].append(Segment(r.tile_id, r.offset - cur[0], 0,
                                      r.length))
                cur[1] = r.offset + r.length
                continue
        flush()
        cur = [r.offset, r.offset + r.length, r.barrier,
               [Segment(r.tile_id, 0, 0, r.length)]]
    flush()

    bytes_requested = sum(r.length for r in reqs)
    bytes_read = sum(rd.length for rd in reads)
    planned_seeks = _seeks([(rd.offset, rd.length) for rd in reads])

    # Completion order = order in which each tile's last segment is read.
    completion: list[str] = []
    remaining = {r.tile_id: r.length for r in reqs}
    first_id = reqs[0].tile_id
    bytes_before_first = 0
    first_done = False
    for rd in reads:
        if not first_done:
            bytes_before_first += rd.length
        for seg in rd.segments:
            remaining[seg.tile_id] -= seg.length
            if remaining[seg.tile_id] == 0:
                completion.append(seg.tile_id)
                if seg.tile_id == first_id:
                    first_done = True
                    bytes_before_first -= rd.length  # its own read excluded
    request_pos = {r.tile_id: i for i, r in enumerate(reqs)}
    max_displacement = max(
        abs(i - request_pos[tid]) for i, tid in enumerate(completion))

    return ReadPlan(
        reads=tuple(reads), tiles=len(reqs),
        bytes_requested=bytes_requested, bytes_read=bytes_read,
        gap_bytes_wasted=bytes_read - bytes_requested,
        naive_reads=len(reqs), planned_reads=len(reads),
        naive_seeks=naive_seeks, planned_seeks=planned_seeks,
        max_buffer_used=max(rd.length for rd in reads),
        max_displacement=max_displacement,
        first_tile_bytes_before=bytes_before_first)


def execute_plan(plan: ReadPlan, read_at, *, enabled=False) -> dict[str, bytes]:
    """Run a plan via ``read_at(offset, length) -> bytes``.

    Returns {tile_id: exact requested bytes}. Fail-closed: a short/long
    or non-bytes read raises and no partial dict is returned. At most
    one planned read (<= max_buffer_bytes) is held at a time, plus the
    assembled tiles the caller asked for.
    """
    if enabled is not True:
        raise TileReadError("opt-in required: enabled=True")
    if not isinstance(plan, ReadPlan) or not callable(read_at):
        raise TileReadError("plan must be a ReadPlan and read_at callable")
    parts: dict[str, dict[int, bytes]] = {}
    total: dict[str, int] = {}
    for rd in plan.reads:
        buf = read_at(rd.offset, rd.length)
        if not isinstance(buf, (bytes, bytearray)) or len(buf) != rd.length:
            raise TileReadError(
                f"read_at({rd.offset}, {rd.length}) returned "
                f"{'non-bytes' if not isinstance(buf, (bytes, bytearray)) else len(buf)}")
        for seg in rd.segments:
            chunk = bytes(buf[seg.read_rel:seg.read_rel + seg.length])
            slot = parts.setdefault(seg.tile_id, {})
            if seg.tile_rel in slot:
                raise TileReadError(f"duplicate segment for {seg.tile_id!r}")
            slot[seg.tile_rel] = chunk
            total[seg.tile_id] = total.get(seg.tile_id, 0) + seg.length
    out: dict[str, bytes] = {}
    for tile_id, slot in parts.items():
        assembled = bytearray(total[tile_id])
        covered = 0
        for rel in sorted(slot):
            if rel != covered:
                raise TileReadError(f"hole in tile {tile_id!r} at {covered}")
            assembled[rel:rel + len(slot[rel])] = slot[rel]
            covered += len(slot[rel])
        out[tile_id] = bytes(assembled)
    if len(out) != plan.tiles:
        raise TileReadError("plan did not cover every tile")
    return out
