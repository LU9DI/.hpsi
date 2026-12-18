"""Bounded one-layer-lookahead prefetch for streamed Qwen layers.

Gap closed: the queued streamed multi-layer driver holds exactly one
layer and drops its weights *before* requesting the next layer, so
storage reads and per-layer compute are fully serialized.  For a
heavy model streamed from local disk that serialization is the
decode-latency floor: every token re-reads every layer.  This
opt-in iterator overlaps the two: while the caller computes layer
``i``, a single worker thread fetches layer ``i+1``.

Contract (fail-closed, defaults unchanged, nothing imports this yet):

* Exact order: layers are yielded ``0..num_layers-1``; fetches run
  strictly sequentially on one worker, never concurrently, so the
  provider only needs to tolerate being called from that one worker
  thread (never from the caller's thread).
* Bounded residency: at most ``lookahead + 1`` layers are resident
  (the one held by the caller plus in-flight fetches), and the sum
  of their *declared* sizes never exceeds ``max_resident_bytes``.
  If the budget fits only one layer, prefetch degrades to serial
  fetching instead of exceeding the budget.  A single layer larger
  than the budget is refused at construction, before any fetch.
* Provider errors surface at their own layer, in order; after an
  error or ``close()`` no further fetch is submitted.  A provider
  returning ``None`` is refused.
* ``close()`` is idempotent and non-blocking: pending fetches are
  cancelled; a fetch already running is abandoned, not awaited.

Honest limit: prefetch hides only the smaller of fetch/compute time.
It does not beat storage bandwidth -- if fetching a layer takes
longer than computing it, the pipeline stays IO-bound (see the
benchmark's arithmetic model).  No latency, quality or real-model
claim is made here; Qwen2.5-7B is NOT running and no weights were
downloaded.  FINAL_GO remains BLOCKED.
"""

from __future__ import annotations

import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence, Union

__all__ = ["LayerPrefetcher", "PrefetchStats"]

_MAX_LOOKAHEAD = 8


@dataclass(frozen=True)
class PrefetchStats:
    layers_yielded: int
    fetches_started: int
    fetches_completed: int
    overlapped_fetches: int  # submitted while caller held a layer
    peak_resident_layers: int
    peak_resident_bytes: int


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


class LayerPrefetcher(Iterator[tuple[int, Any]]):
    """Yield ``(layer_index, weights)`` with bounded lookahead fetch."""

    def __init__(
        self,
        provider: Callable[[int], Any],
        num_layers: int,
        layer_bytes: Union[int, Sequence[int], Callable[[int], int]],
        *,
        max_resident_bytes: int,
        lookahead: int = 1,
    ) -> None:
        if not callable(provider):
            raise ValueError("provider must be callable")
        if isinstance(num_layers, bool) or not isinstance(num_layers, int):
            raise ValueError(f"num_layers must be an int, got {num_layers!r}")
        if num_layers < 0:
            raise ValueError("num_layers must be >= 0")
        _positive_int(max_resident_bytes, "max_resident_bytes")
        _positive_int(lookahead, "lookahead")
        if lookahead > _MAX_LOOKAHEAD:
            raise ValueError(f"lookahead must be <= {_MAX_LOOKAHEAD}")

        if callable(layer_bytes):
            sizes = [layer_bytes(i) for i in range(num_layers)]
        elif isinstance(layer_bytes, int) and not isinstance(layer_bytes, bool):
            sizes = [layer_bytes] * num_layers
        else:
            sizes = list(layer_bytes)
            if len(sizes) != num_layers:
                raise ValueError(
                    f"layer_bytes has {len(sizes)} entries, "
                    f"num_layers is {num_layers}"
                )
        for i, size in enumerate(sizes):
            _positive_int(size, f"layer_bytes[{i}]")
            if size > max_resident_bytes:
                raise ValueError(
                    f"layer {i} is {size} bytes, exceeding "
                    f"max_resident_bytes={max_resident_bytes}; "
                    "refused before any fetch"
                )

        self._provider = provider
        self._sizes = sizes
        self._budget = max_resident_bytes
        self._lookahead = lookahead
        self._next_to_submit = 0
        self._inflight: deque[tuple[int, int, Any]] = deque()
        self._held_bytes = 0
        self._closed = False
        self._failed = False
        self._lock = threading.Lock()
        self._executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="hpsi-prefetch")
            if num_layers
            else None
        )
        self._yielded = 0
        self._started = 0
        self._completed = 0
        self._overlapped = 0
        self._peak_layers = 0
        self._peak_bytes = 0
        self._refill()

    # -- internals ---------------------------------------------------

    def _resident_bytes(self) -> int:
        return self._held_bytes + sum(size for _, size, _ in self._inflight)

    def _note_peak(self) -> None:
        layers = (1 if self._held_bytes else 0) + len(self._inflight)
        self._peak_layers = max(self._peak_layers, layers)
        self._peak_bytes = max(self._peak_bytes, self._resident_bytes())

    def _refill(self) -> None:
        """Submit fetches up to lookahead, respecting the byte budget."""
        if self._closed or self._failed or self._executor is None:
            return
        while (
            self._next_to_submit < len(self._sizes)
            and len(self._inflight) < self._lookahead
        ):
            idx = self._next_to_submit
            size = self._sizes[idx]
            # The layer about to be yielded plus lookahead fetches may
            # be resident; never let declared residency pass budget.
            if self._resident_bytes() + size > self._budget:
                return  # degrade to serial; retry when caller releases
            future = self._executor.submit(self._provider, idx)
            self._inflight.append((idx, size, future))
            self._next_to_submit += 1
            self._started += 1
            if self._held_bytes:
                self._overlapped += 1
            self._note_peak()

    def _shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    # -- iterator protocol -------------------------------------------

    def __iter__(self) -> "LayerPrefetcher":
        return self

    def __next__(self) -> tuple[int, Any]:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("LayerPrefetcher is not re-entrant")
        try:
            if self._closed or self._failed:
                raise StopIteration
            self._held_bytes = 0  # caller finished the previous layer
            self._refill()
            if not self._inflight:
                self.close()
                raise StopIteration
            idx, size, future = self._inflight.popleft()
            try:
                weights = future.result()
            except BaseException:
                self._failed = True
                self._inflight.clear()
                self._shutdown()
                raise
            self._completed += 1
            if weights is None:
                self._failed = True
                self._inflight.clear()
                self._shutdown()
                raise ValueError(f"provider returned None for layer {idx}")
            self._held_bytes = size
            self._yielded += 1
            self._refill()  # fetch next layer while caller computes
            self._note_peak()
            return idx, weights
        finally:
            self._lock.release()

    def close(self) -> None:
        """Stop submitting fetches; cancel pending, abandon running."""
        if self._closed:
            return
        self._closed = True
        self._held_bytes = 0
        for _, _, future in self._inflight:
            future.cancel()
        self._inflight.clear()
        self._shutdown()

    def __enter__(self) -> "LayerPrefetcher":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @property
    def stats(self) -> PrefetchStats:
        return PrefetchStats(
            layers_yielded=self._yielded,
            fetches_started=self._started,
            fetches_completed=self._completed,
            overlapped_fetches=self._overlapped,
            peak_resident_layers=self._peak_layers,
            peak_resident_bytes=self._peak_bytes,
        )
