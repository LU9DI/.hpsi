"""Sharded safetensors streaming: one shard open at a time.

The Qwen2.5-7B checkpoint layout is multi-shard
(``model.safetensors.index.json`` + ``model-0000N-of-0000M.safetensors``),
while :class:`hpsi.qwen_adapter.SafetensorsMmapStore` reads a single
file.  A shard store existed only inside ``benchmarks/feature031.py``
(Pythia-1.4B): it opened *every* shard's mmap up front, had no BF16,
and trusted ``weight_map`` blindly (path traversal, missing/extra
tensors).  This module promotes that idea into the library, hardened:

- fail-closed index validation (basename ``*.safetensors`` shards only,
  non-empty string ``weight_map``, ``metadata.total_size`` sanity);
- lazy open: constructing the store opens no shard; at most **one**
  shard mmap is resident at any moment (the previous shard is closed
  before the next opens), so resident mappings stay O(1) in shard
  count instead of O(model);
- on shard open, the shard's tensor set must exactly match the names
  the index assigns to it (missing/extra/duplicate assignment fails);
- ``iter_tensors``/``iter_layer`` yield shard-grouped order so a
  layer encode touches each shard once, not once per tensor switch.

No weights are downloaded here; callers pass a local directory.
Real-model quality/latency gates stay unmeasured.  FINAL_GO BLOCKED.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .qwen_adapter import QwenConfig, SafetensorsMmapStore, layer_tensor_shapes

INDEX_NAME = "model.safetensors.index.json"
SINGLE_NAME = "model.safetensors"


@dataclass
class ShardStats:
    tensors_read: int = 0
    shards_opened: int = 0
    shard_switches: int = 0
    peak_open_shards: int = 0


class ShardedSafetensorsStore:
    """Stream tensors from a sharded (or single-file) checkpoint dir."""

    def __init__(self, model_dir: str | Path):
        self._dir = Path(model_dir)
        if not self._dir.is_dir():
            raise ValueError(f"model_dir {model_dir!r} is not a directory")
        self.stats = ShardStats()
        self._open_name: str | None = None
        self._open_store: SafetensorsMmapStore | None = None
        self._closed = False
        index_path = self._dir / INDEX_NAME
        if index_path.is_file():
            self._weight_map = self._parse_index(index_path)
        elif (self._dir / SINGLE_NAME).is_file():
            self._weight_map = None  # built lazily from the single shard
        else:
            raise ValueError(
                f"{model_dir!r} has neither {INDEX_NAME} nor {SINGLE_NAME}"
            )

    # -- index validation -------------------------------------------------
    def _parse_index(self, index_path: Path) -> dict[str, str]:
        try:
            raw = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"unreadable {INDEX_NAME}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError("safetensors index must be an object")
        weight_map = raw.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("weight_map must be a non-empty object")
        for tensor, shard in weight_map.items():
            if not isinstance(tensor, str) or not tensor:
                raise ValueError(f"invalid tensor name {tensor!r}")
            if (
                not isinstance(shard, str)
                or Path(shard).name != shard
                or shard in (".", "..")
                or not shard.endswith(".safetensors")
            ):
                raise ValueError(f"invalid shard name {shard!r}")
        shards = sorted(set(weight_map.values()))
        total_file_bytes = 0
        for shard in shards:
            path = self._dir / shard
            if not path.is_file():
                raise ValueError(f"shard {shard!r} listed in index is missing")
            total_file_bytes += path.stat().st_size
        metadata = raw.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise ValueError("index metadata must be an object")
        total_size = metadata.get("total_size")
        if total_size is not None:
            if type(total_size) is not int or total_size <= 0:
                raise ValueError("metadata.total_size must be a positive int")
            # total_size counts tensor bytes only; shard files also carry
            # headers, so it can never exceed their combined size.
            if total_size > total_file_bytes:
                raise ValueError(
                    "metadata.total_size exceeds combined shard file sizes"
                )
        return dict(weight_map)

    # -- shard lifecycle ----------------------------------------------------
    def _ensure_open(self, shard: str) -> SafetensorsMmapStore:
        if self._closed:
            raise ValueError("store is closed")
        if self._open_name == shard and self._open_store is not None:
            return self._open_store
        if self._open_store is not None:
            self._open_store.close()
            self.stats.shard_switches += 1
            self._open_store, self._open_name = None, None
        store = SafetensorsMmapStore(self._dir / shard)
        try:
            if self._weight_map is None:
                self._weight_map = {name: shard for name in store.names()}
            else:
                expected = {
                    n for n, s in self._weight_map.items() if s == shard
                }
                actual = set(store.names())
                if actual != expected:
                    raise ValueError(
                        f"shard {shard!r} tensors do not match index: "
                        f"missing={sorted(expected - actual)} "
                        f"extra={sorted(actual - expected)}"
                    )
        except Exception:
            store.close()
            raise
        self._open_store, self._open_name = store, shard
        self.stats.shards_opened += 1
        self.stats.peak_open_shards = max(self.stats.peak_open_shards, 1)
        return store

    def _shard_of(self, name: str) -> str:
        if self._weight_map is None:
            self._ensure_open(SINGLE_NAME)
        assert self._weight_map is not None
        return self._weight_map[name]  # KeyError fail-closed on unknown

    # -- public API (mirrors SafetensorsMmapStore) -------------------------
    @property
    def shards(self) -> list[str]:
        if self._weight_map is None:
            return [SINGLE_NAME]
        return sorted(set(self._weight_map.values()))

    def names(self) -> list[str]:
        if self._weight_map is None:
            self._ensure_open(SINGLE_NAME)
        assert self._weight_map is not None
        return sorted(self._weight_map)

    def shape(self, name: str) -> tuple[int, ...]:
        return self._ensure_open(self._shard_of(name)).shape(name)

    def get(self, name: str):
        arr = self._ensure_open(self._shard_of(name)).get(name)
        self.stats.tensors_read += 1
        return arr

    def iter_tensors(self, names):
        """Yield (name, array) shard-grouped: each shard opened once.

        Order is grouped by shard (stable within a shard), *not* the
        caller's order -- that is the point for shard-a-shard encode.
        Unknown names fail before any tensor is yielded.
        """
        names = list(names)
        grouped = sorted(
            enumerate(names), key=lambda p: (self._shard_of(p[1]), p[0])
        )
        for _, name in grouped:
            yield name, self.get(name)

    def iter_layer(self, cfg: QwenConfig, layer: int):
        """Yield one Qwen layer's tensors shard-grouped.

        Each shard's shapes are validated before any of that shard's
        tensors are yielded, and each shard is opened exactly once.
        (A shape mismatch in a later shard therefore surfaces after
        earlier shards were yielded -- encode callers must treat the
        layer as failed as a whole, never partially committed.)
        """
        shapes = layer_tensor_shapes(cfg, layer)
        grouped = sorted(
            enumerate(shapes), key=lambda p: (self._shard_of(p[1]), p[0])
        )
        current_shard = None
        for _, name in grouped:
            shard = self._shard_of(name)
            if shard != current_shard:
                store = self._ensure_open(shard)
                for _, other in grouped:
                    if self._shard_of(other) == shard and (
                        store.shape(other) != shapes[other]
                    ):
                        raise ValueError(
                            f"{other} shape {store.shape(other)} "
                            f"!= {shapes[other]}"
                        )
                current_shard = shard
            yield name, self.get(name)

    def close(self) -> None:
        if self._open_store is not None:
            self._open_store.close()
            self._open_store, self._open_name = None, None
        self._closed = True

    def __enter__(self) -> "ShardedSafetensorsStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
