"""Shard-a-shard codebook calibration: bounded sample, never whole model.

``hpsi.codec.train_codebook`` needs one whole dense tensor and reshapes
every subvector before sampling, so calibrating a codebook for a real
Qwen2.5-7B checkpoint (per-tensor gate/up is 18944x3584, ~271 MB as
float32; a codebook shared across layers would need far more) defeats
the bounded residency the sharded store (#168) and tiled encode (#170)
established.  This opt-in module closes that gap:

- ``PrioritySampleCollector`` keeps a uniform random sample of at most
  ``sample_size`` subvectors from a stream of unknown length: each
  subvector draws one seeded uniform key and only the smallest keys
  survive, which is an exact uniform sample without replacement.
  Keys are drawn in stream order, so the retained sample is identical
  regardless of how the stream is tiled or chunked (asserted in tests);
  when ``sample_size`` covers the whole stream every subvector is
  retained exactly.
- ``collect_from_tensors`` / ``calibrate_from_store`` consume tensors
  one at a time (store iteration is shard-grouped, one shard open),
  in row tiles under a byte budget, dropping each dense tensor before
  the next.  Retained state is the bounded sample plus its keys.
- ``train_codebook_from_sample`` runs deterministic seeded Lloyd
  k-means on that bounded sample only (forgy / kmeans++ init, empty
  clusters reseeded at the farthest sample point), returning float16
  centers in the same layout ``codec.encode_codebook`` consumes.

Distortion reported here is measured on the retained sample, never
claimed for the whole checkpoint.  No weights are downloaded; callers
pass a local store.  Real-model quality/latency/RSS stay unmeasured.
G9 PASS_WITH_RESTRICTIONS, FINAL_GO BLOCKED.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

try:
    import numpy as np
except ImportError as exc:  # NumPy is an optional extra, not core
    raise ImportError(
        "hpsi.shard_calibrate requires NumPy, which is an optional "
        "dependency: pip install 'hpsi[codec]'"
    ) from exc

DEFAULT_MAX_TILE_BYTES = 4 * 1024 * 1024
MAX_CODEBOOK_K = 256  # uint8 codes, mirrors hpsi.codec


def _require_int(value, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


class PrioritySampleCollector:
    """Uniform sample of <= ``sample_size`` subvectors from a stream."""

    def __init__(self, dim, sample_size, seed=0):
        self.dim = _require_int(dim, "dim", 1)
        self.sample_size = _require_int(sample_size, "sample_size", 1)
        self._rng = np.random.default_rng(_require_int(seed, "seed", 0))
        self._sample = np.empty((0, self.dim), dtype=np.float32)
        self._keys = np.empty(0, dtype=np.float64)
        self.seen = 0

    @property
    def sample(self) -> np.ndarray:
        return self._sample

    @property
    def retained_bytes(self) -> int:
        return int(self._sample.nbytes + self._keys.nbytes)

    def update(self, subvectors) -> None:
        sub = np.asarray(subvectors)
        if sub.ndim != 2 or sub.shape[1] != self.dim or sub.shape[0] == 0:
            raise ValueError(
                f"subvectors must be non-empty (n, {self.dim}), "
                f"got {sub.shape}")
        if not np.issubdtype(sub.dtype, np.floating):
            raise ValueError(f"subvectors dtype must be floating, {sub.dtype}")
        if not np.all(np.isfinite(sub)):
            raise ValueError("subvectors contain non-finite values")
        keys = self._rng.random(sub.shape[0])
        self.seen += int(sub.shape[0])
        merged = np.concatenate([self._sample, sub.astype(np.float32)])
        merged_keys = np.concatenate([self._keys, keys])
        if merged.shape[0] > self.sample_size:
            keep = np.argpartition(merged_keys, self.sample_size - 1)
            keep = keep[:self.sample_size]
            # Stable order by key so equal streams give identical arrays.
            keep = keep[np.argsort(merged_keys[keep], kind="stable")]
            merged, merged_keys = merged[keep], merged_keys[keep]
        self._sample, self._keys = merged, merged_keys


@dataclass
class CalibrationStats:
    tensors_seen: int = 0
    tiles_seen: int = 0
    subvectors_seen: int = 0
    sample_kept: int = 0
    sample_bytes: int = 0  # retained sample + keys, the bounded state
    peak_tile_bytes: int = 0
    peak_input_bytes: int = 0  # largest single dense tensor handed in
    order: list = field(default_factory=list)


@dataclass(frozen=True)
class CalibrationResult:
    codebook16: np.ndarray  # (k, dim) float16, codec.encode_codebook layout
    sample_distortion_mse: float  # on the retained sample only
    stats: CalibrationStats


def _collect(items, dim, sample_size, seed, max_tile_bytes):
    collector = PrioritySampleCollector(dim, sample_size, seed)
    stats = CalibrationStats()
    for name, arr in items:
        arr = np.asarray(arr)
        if arr.ndim != 2 or arr.size == 0:
            raise ValueError(f"{name}: tensor must be non-empty 2-D, {arr.shape}")
        if not np.issubdtype(arr.dtype, np.floating):
            raise ValueError(f"{name}: dtype must be floating, {arr.dtype}")
        rows, cols = arr.shape
        if cols % dim:
            raise ValueError(f"{name}: cols {cols} not divisible by dim {dim}")
        row_bytes = cols * arr.itemsize
        if max_tile_bytes < row_bytes:
            raise ValueError(
                f"max_tile_bytes={max_tile_bytes} < one row of {name} "
                f"({row_bytes} B); refusing an unbounded tile")
        tile_rows = min(rows, max_tile_bytes // row_bytes)
        for start in range(0, rows, tile_rows):
            tile = arr[start:start + tile_rows]
            collector.update(tile.reshape(-1, dim))
            stats.tiles_seen += 1
            stats.peak_tile_bytes = max(stats.peak_tile_bytes,
                                        int(tile.nbytes))
        stats.tensors_seen += 1
        stats.peak_input_bytes = max(stats.peak_input_bytes, int(arr.nbytes))
        stats.order.append(name)
        del arr  # dense tensor released before the next shard read
    if stats.tensors_seen == 0:
        raise ValueError("no tensors supplied for calibration")
    stats.subvectors_seen = collector.seen
    stats.sample_kept = int(collector.sample.shape[0])
    stats.sample_bytes = collector.retained_bytes
    return collector.sample, stats


def collect_from_tensors(items, *, dim=8, sample_size=65536, seed=0,
                         max_tile_bytes=DEFAULT_MAX_TILE_BYTES):
    """Bounded uniform subvector sample from an iterable of (name, 2-D)."""
    dim = _require_int(dim, "dim", 1)
    sample_size = _require_int(sample_size, "sample_size", 1)
    max_tile_bytes = _require_int(max_tile_bytes, "max_tile_bytes", 1)
    return _collect(items, dim, sample_size, seed, max_tile_bytes)


def _initial_centers(sample, k, rng, init):
    if init == "forgy":
        idx = rng.choice(sample.shape[0], size=k, replace=False)
        return sample[idx].copy()
    centers = np.empty((k, sample.shape[1]), dtype=np.float32)
    centers[0] = sample[rng.integers(sample.shape[0])]
    nearest = ((sample - centers[0]) ** 2).sum(axis=1)
    for j in range(1, k):
        total = float(nearest.sum())
        if total > 0.0:
            pick = int(rng.choice(sample.shape[0], p=nearest / total))
        else:  # degenerate sample: uniform fallback
            pick = int(rng.integers(sample.shape[0]))
        centers[j] = sample[pick]
        nearest = np.minimum(nearest, ((sample - centers[j]) ** 2).sum(axis=1))
    return centers


def train_codebook_from_sample(sample, *, k=256, iterations=25, seed=0,
                               init="forgy"):
    """Seeded Lloyd k-means on a bounded (n, dim) sample -> float16 centers."""
    k = _require_int(k, "k", 1)
    if k > MAX_CODEBOOK_K:
        raise ValueError(f"k={k} outside 1..{MAX_CODEBOOK_K} (uint8 codes)")
    iterations = _require_int(iterations, "iterations", 0)
    if init not in ("forgy", "kmeans++"):
        raise ValueError(f'init must be "forgy" or "kmeans++", got {init!r}')
    sample = np.asarray(sample)
    if sample.ndim != 2 or sample.shape[0] == 0 or sample.shape[1] == 0:
        raise ValueError(f"sample must be non-empty 2-D, got {sample.shape}")
    if not np.issubdtype(sample.dtype, np.floating):
        raise ValueError(f"sample dtype must be floating, {sample.dtype}")
    if not np.all(np.isfinite(sample)):
        raise ValueError("sample contains non-finite values")
    if k > sample.shape[0]:
        raise ValueError(f"k={k} exceeds sample of {sample.shape[0]}")
    sample = sample.astype(np.float32, copy=False)
    dim = sample.shape[1]
    rng = np.random.default_rng(_require_int(seed, "seed", 0))
    centers = _initial_centers(sample, k, rng, init)
    for _ in range(iterations):
        dist = ((centers ** 2).sum(axis=1)[None, :]
                - 2.0 * sample @ centers.T)
        labels = np.argmin(dist, axis=1)
        counts = np.bincount(labels, minlength=k)
        sums = np.stack([
            np.bincount(labels, weights=sample[:, j], minlength=k)
            for j in range(dim)], axis=1).astype(np.float32)
        new = np.where(counts[:, None] > 0,
                       sums / np.maximum(counts, 1)[:, None], centers)
        empty = np.flatnonzero(counts == 0)
        if len(empty):  # deterministic reseed at farthest sample point
            d = ((sample - centers[labels]) ** 2).sum(axis=1)
            new[empty] = sample[int(np.argmax(d))]
        if np.array_equal(new, centers):
            centers = new
            break
        centers = new
    codebook16 = centers.astype(np.float16)
    # Distortion of the shipped float16 centers, on the sample only.
    shipped = codebook16.astype(np.float32)
    dist = ((shipped ** 2).sum(axis=1)[None, :] - 2.0 * sample @ shipped.T
            + (sample ** 2).sum(axis=1)[:, None])
    mse = float(np.maximum(dist.min(axis=1), 0.0).mean())
    if not math.isfinite(mse):
        raise ValueError("non-finite sample distortion")
    return codebook16, mse


def calibrate_from_tensors(items, *, dim=8, k=256, sample_size=65536,
                           iterations=25, seed=0, init="forgy",
                           max_tile_bytes=DEFAULT_MAX_TILE_BYTES):
    """Collect a bounded sample from (name, tensor) items and train on it."""
    sample, stats = collect_from_tensors(
        items, dim=dim, sample_size=sample_size, seed=seed,
        max_tile_bytes=max_tile_bytes)
    # Distinct stream for init so sampling keys and center picks do not
    # reuse the same draws.
    codebook16, mse = train_codebook_from_sample(
        sample, k=k, iterations=iterations, seed=seed + 1, init=init)
    return CalibrationResult(codebook16, mse, stats)


def calibrate_from_store(store, names, **kwargs):
    """Calibrate shard-a-shard via the store's shard-grouped iteration."""
    names = list(names)
    if not names or len(set(names)) != len(names):
        raise ValueError("names must be non-empty and unique")
    if not all(isinstance(n, str) and n for n in names):
        raise ValueError("names must be non-empty strings")
    result = calibrate_from_tensors(store.iter_tensors(names), **kwargs)
    if set(result.stats.order) != set(names):
        raise ValueError("store did not yield every requested tensor")
    return result
