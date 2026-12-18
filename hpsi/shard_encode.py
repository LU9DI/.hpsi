"""Shard-a-shard tiled encode: never hold the whole model dense.

After the sharded store (#168: one shard mmap resident, shard-grouped
iteration), the next prerequisite for encoding a real Qwen2.5-7B
checkpoint is the encode loop itself: a naive loop materializes each
tensor whole (gate/up are 18944x3584, ~271 MB as float32) and, if it
collects tensors before encoding, the whole ~15 GB model.  This module
is the opt-in encode driver:

- ``plan_tiles`` sizes row tiles for a shape under a byte budget, so
  the transient dense tile is bounded regardless of tensor size
  (18944x3584 at the 4 MiB default -> 292-row tiles, 65 tiles);
- ``encode_tensor_tiled`` hands the caller's encoder *views* of one
  tensor (no extra dense copy: ``dense_copy_bytes=0``), optionally on
  a thread pool (``workers>1``, opt-in; the encoder must be
  thread-safe, e.g. NumPy-bound), preserving tile order;
- ``encode_from_store`` consumes ``store.iter_tensors`` (shard-grouped,
  one shard open), encodes tensor by tensor and drops each dense
  tensor before the next, so peak dense residency is the largest
  single tensor the store hands out plus one tile -- never the model.

Row tiling is exact for row-independent encoders (the additive/codebook
encoders with fixed codebooks are): tiled codes equal whole-tensor
codes, which the tests assert against ``hpsi.codec.encode_additive``.
Encoders with cross-row state must not use this driver.

No weights are downloaded here; callers pass a local store.
Real-model quality/latency gates stay unmeasured.  FINAL_GO BLOCKED.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

try:
    import numpy as np
except ImportError as exc:  # NumPy is an optional extra, not core
    raise ImportError(
        "hpsi.shard_encode requires NumPy, which is an optional "
        "dependency: pip install 'hpsi[codec]'"
    ) from exc

DEFAULT_MAX_TILE_BYTES = 4 * 1024 * 1024


def _require_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


@dataclass(frozen=True)
class TilePlan:
    rows: int
    cols: int
    tile_rows: int
    tile_count: int
    peak_tile_bytes: int
    workers: int


def plan_tiles(rows, cols, *, itemsize=4,
               max_tile_bytes=DEFAULT_MAX_TILE_BYTES, workers=1) -> TilePlan:
    """Row-tile plan bounding one dense tile to ``max_tile_bytes``.

    Fail-closed: a budget smaller than a single row is an error, never
    a silent whole-tensor tile.  ``workers`` is capped at the tile
    count so small tensors do not spawn idle threads.
    """
    rows = _require_positive_int(rows, "rows")
    cols = _require_positive_int(cols, "cols")
    itemsize = _require_positive_int(itemsize, "itemsize")
    max_tile_bytes = _require_positive_int(max_tile_bytes, "max_tile_bytes")
    workers = _require_positive_int(workers, "workers")
    row_bytes = cols * itemsize
    if max_tile_bytes < row_bytes:
        raise ValueError(
            f"max_tile_bytes={max_tile_bytes} < one row ({row_bytes} B); "
            "refusing an unbounded tile")
    tile_rows = min(rows, max_tile_bytes // row_bytes)
    tile_count = math.ceil(rows / tile_rows)
    return TilePlan(rows, cols, tile_rows, tile_count,
                    tile_rows * row_bytes, min(workers, tile_count))


@dataclass
class EncodeStats:
    tensors_encoded: int = 0
    tiles_encoded: int = 0
    peak_tile_bytes: int = 0
    peak_input_bytes: int = 0  # largest single dense tensor handed in
    dense_copy_bytes: int = 0  # tiles are views; no extra dense copy
    order: list = field(default_factory=list)


def encode_tensor_tiled(w, encode_fn, *, max_tile_bytes=DEFAULT_MAX_TILE_BYTES,
                        workers=1):
    """Encode one 1-D/2-D tensor in row tiles; returns (results, stats).

    ``encode_fn(tile_view)`` is called once per tile, in row order in
    the returned list even when ``workers>1`` runs tiles concurrently.
    """
    if not callable(encode_fn):
        raise TypeError("encode_fn must be callable")
    arr = np.asarray(w)
    if arr.ndim not in (1, 2) or arr.size == 0:
        raise ValueError(f"tensor must be non-empty 1-D/2-D, got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"tensor dtype must be floating, got {arr.dtype}")
    stats = EncodeStats(tensors_encoded=1, peak_input_bytes=int(arr.nbytes))
    if arr.ndim == 1:
        if not np.all(np.isfinite(arr)):
            raise ValueError("tensor contains non-finite values")
        stats.tiles_encoded = 1
        stats.peak_tile_bytes = int(arr.nbytes)
        return [encode_fn(arr)], stats
    plan = plan_tiles(arr.shape[0], arr.shape[1], itemsize=arr.itemsize,
                      max_tile_bytes=max_tile_bytes, workers=workers)
    tiles = [arr[start:start + plan.tile_rows]
             for start in range(0, plan.rows, plan.tile_rows)]
    for tile in tiles:
        if not np.all(np.isfinite(tile)):
            raise ValueError("tensor contains non-finite values")
    if plan.workers > 1:
        with ThreadPoolExecutor(max_workers=plan.workers) as pool:
            results = list(pool.map(encode_fn, tiles))
    else:
        results = [encode_fn(tile) for tile in tiles]
    stats.tiles_encoded = plan.tile_count
    stats.peak_tile_bytes = plan.peak_tile_bytes
    return results, stats


def encode_from_store(store, names, encode_fn, *,
                      max_tile_bytes=DEFAULT_MAX_TILE_BYTES, workers=1):
    """Encode ``names`` shard-a-shard; returns ({name: tile_results}, stats).

    Consumes the store's shard-grouped ``iter_tensors`` so each shard
    opens once, and drops each dense tensor before pulling the next:
    encoded outputs are retained (that is the artifact), dense inputs
    are not.  Duplicate/empty name lists fail before any read.
    """
    names = list(names)
    if not names or len(set(names)) != len(names):
        raise ValueError("names must be non-empty and unique")
    if not all(isinstance(n, str) and n for n in names):
        raise ValueError("names must be non-empty strings")
    encoded, total = {}, EncodeStats()
    for name, arr in store.iter_tensors(names):
        results, stats = encode_tensor_tiled(
            arr, encode_fn, max_tile_bytes=max_tile_bytes, workers=workers)
        encoded[name] = results
        total.tensors_encoded += 1
        total.tiles_encoded += stats.tiles_encoded
        total.peak_tile_bytes = max(total.peak_tile_bytes,
                                    stats.peak_tile_bytes)
        total.peak_input_bytes = max(total.peak_input_bytes,
                                     stats.peak_input_bytes)
        total.order.append(name)
        del arr  # dense tensor released before the next shard read
    if set(encoded) != set(names):
        raise ValueError("store did not yield every requested tensor")
    return encoded, total
