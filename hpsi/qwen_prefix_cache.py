"""Opt-in exact prefix cache: reuse computed KV blocks across requests.

Gap: the queued Qwen path can share a prompt prefix *within* one
request (paged-KV copy-on-write fork, night12) and schedule many
requests (continuous batching, night15), but nothing reuses KV that a
previous request already computed. On a local PC the dominant repeated
cost is exactly that: the same system prompt / few-shot preamble is
re-prefilled for every request. Prefill is the expensive phase
(compute-bound, all prompt tokens through every layer), so skipping a
cached prefix is a direct latency and energy saving with *zero*
quality change -- identical tokens at identical positions produce
identical K/V, by construction of causal attention.

Design (content-addressed blocks, vLLM-style chaining):

* The token stream is cut into fixed ``block_size`` blocks. Only full
  blocks are cacheable; a trailing partial block is never stored
  (its K/V would be wrong once more tokens land in it -- actually K/V
  per position is final, but the block is the unit the paged cache
  shares, so partial blocks stay private).
* Block ``i`` is keyed by a chained hash of (parent key, tokens of
  block ``i``), so the same tokens at a different prefix do NOT hit:
  position and full left context are part of the identity.
* The hash is only an index. Every entry also stores its exact token
  tuple and parent key, and a hit requires exact equality of both, so
  a hash collision can never return wrong KV -- it degrades to a miss.
* ``lookup(tokens)`` returns the longest block-aligned cached prefix:
  ``(matched_tokens, block_ids)`` and pins those blocks (refcount+1)
  so eviction cannot free KV a live request is reading. The caller
  must ``release(block_ids)`` when the request finishes.
* ``insert(tokens, block_ids)`` registers newly computed full blocks
  (ids are the caller's paged-KV block ids; this module owns only the
  index, never the KV bytes). Inserting an already-cached block is a
  no-op that returns the existing id -- the caller may then free its
  duplicate. Inserted blocks start pinned (refcount 1, owned by the
  inserting request) unless ``pin=False``.
* Capacity is a hard byte budget: ``max_bytes`` over
  ``bytes_per_block`` (caller-supplied, e.g. Qwen2.5-7B geometry:
  28 layers x 4 KV heads x 128 head_dim x 2 (K+V) x 2 B (fp16) x
  block_size). Eviction is LRU over *unpinned* blocks only -- live KV
  is never freed. If even after evicting every unpinned block the
  whole insert does not fit, only the leading prefix of blocks that
  fits is registered and the rest is reported as ``skipped_blocks``
  (the caller keeps owning those ids); a budget smaller than one
  prompt therefore still caches its head instead of nothing.
* Evicted block ids are returned to the caller for freeing; this
  module never frees anything itself.

Exactness boundary: reuse is exact only if the caller's KV for a
block depends solely on (tokens, positions) -- true for standard
causal decoder KV, false if the caller applied per-request transforms
(e.g. different RoPE scaling, KV quantization with request-local
scales, sliding-window eviction that already dropped positions).
Callers with such transforms must namespace by using separate cache
instances; that is stated here, not hidden.

Opt-in and fail-closed: construction raises unless ``enabled=True``
(default behaviour elsewhere unchanged; nothing imports this yet).
All inputs validated before any mutation. Pure stdlib; no model, no
weights, downloaded_bytes=0.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass

MAX_BLOCK_SIZE = 1024
MAX_TOKENS = 1_048_576
MAX_VOCAB = 1_048_576


def _require_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _block_key(parent_key: bytes, tokens: tuple[int, ...]) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    h.update(parent_key)
    for t in tokens:
        h.update(t.to_bytes(4, "little"))
    return h.digest()


@dataclass
class _Entry:
    block_id: int
    tokens: tuple[int, ...]
    parent_key: bytes
    refcount: int


@dataclass(frozen=True)
class LookupResult:
    matched_tokens: int
    block_ids: tuple[int, ...]


@dataclass(frozen=True)
class InsertResult:
    # Canonical id per full block of the input (existing id on a hit,
    # the caller's id on a fresh insert), in order.
    block_ids: tuple[int, ...]
    # Caller ids that turned out to be duplicates of cached blocks;
    # safe for the caller to free.
    duplicate_ids: tuple[int, ...]
    # Previously cached ids evicted to fit the budget; caller frees.
    evicted_ids: tuple[int, ...]
    # Leading blocks actually processed (len(block_ids)); the tail
    # beyond the budget was not registered and stays caller-owned.
    skipped_blocks: int = 0


class PrefixCache:
    """Content-addressed index over caller-owned KV blocks."""

    def __init__(self, *, block_size: int, bytes_per_block: int,
                 max_bytes: int, vocab_size: int,
                 enabled: bool = False):
        if enabled is not True:
            raise ValueError("PrefixCache is opt-in: pass enabled=True")
        _require_int(block_size, "block_size")
        _require_int(bytes_per_block, "bytes_per_block")
        _require_int(max_bytes, "max_bytes")
        _require_int(vocab_size, "vocab_size")
        if not 1 <= block_size <= MAX_BLOCK_SIZE:
            raise ValueError(f"block_size out of range: {block_size}")
        if bytes_per_block <= 0:
            raise ValueError("bytes_per_block must be positive")
        if max_bytes < bytes_per_block:
            raise ValueError("max_bytes cannot hold even one block")
        if not 1 <= vocab_size <= MAX_VOCAB:
            raise ValueError(f"vocab_size out of range: {vocab_size}")
        self.block_size = block_size
        self.bytes_per_block = bytes_per_block
        self.max_blocks = max_bytes // bytes_per_block
        self.vocab_size = vocab_size
        self._entries: OrderedDict[bytes, _Entry] = OrderedDict()
        self._by_id: dict[int, bytes] = {}
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    # -- validation -------------------------------------------------
    def _validate_tokens(self, tokens) -> tuple[int, ...]:
        toks = tuple(tokens)
        if len(toks) > MAX_TOKENS:
            raise ValueError(f"too many tokens: {len(toks)}")
        for t in toks:
            _require_int(t, "token")
            if not 0 <= t < self.vocab_size:
                raise ValueError(f"token out of vocab range: {t}")
        return toks

    def _full_blocks(self, toks):
        n = len(toks) // self.block_size
        return [toks[i * self.block_size:(i + 1) * self.block_size]
                for i in range(n)]

    # -- core -------------------------------------------------------
    def lookup(self, tokens) -> LookupResult:
        """Longest cached block-aligned prefix; pins what it returns."""
        toks = self._validate_tokens(tokens)
        parent = b""
        matched: list[_Entry] = []
        keys: list[bytes] = []
        for block in self._full_blocks(toks):
            key = _block_key(parent, block)
            entry = self._entries.get(key)
            if (entry is None or entry.tokens != block
                    or entry.parent_key != parent):
                break
            matched.append(entry)
            keys.append(key)
            parent = key
        # Mutation only after the walk: pin + LRU touch.
        for key, entry in zip(keys, matched):
            entry.refcount += 1
            self._entries.move_to_end(key)
        if matched:
            self.hits += 1
        else:
            self.misses += 1
        return LookupResult(
            matched_tokens=len(matched) * self.block_size,
            block_ids=tuple(e.block_id for e in matched))

    def insert(self, tokens, block_ids, *, pin: bool = True) -> InsertResult:
        """Register full blocks of ``tokens`` under caller ``block_ids``.

        ``block_ids`` must have exactly one id per full block. Blocks
        already cached keep their existing id (caller's id reported in
        ``duplicate_ids``). If the budget cannot hold every fresh
        block even after evicting all unpinned non-planned blocks,
        only the leading prefix that fits is registered; see
        ``InsertResult.skipped_blocks``.
        """
        toks = self._validate_tokens(tokens)
        blocks = self._full_blocks(toks)
        ids = tuple(block_ids)
        if len(ids) != len(blocks):
            raise ValueError(
                f"need one block id per full block: {len(blocks)}, "
                f"got {len(ids)}")
        for bid in ids:
            _require_int(bid, "block_id")
            if bid < 0:
                raise ValueError(f"block_id negative: {bid}")
        if len(set(ids)) != len(ids):
            raise ValueError("block_ids must be unique")

        # Plan first; mutate only once the whole insert is known good.
        parent = b""
        plan = []          # (key, block, parent, caller_id, existing|None)
        for block, bid in zip(blocks, ids):
            key = _block_key(parent, block)
            entry = self._entries.get(key)
            if entry is not None and (entry.tokens != block
                                      or entry.parent_key != parent):
                raise ValueError("hash collision with different content; "
                                 "refusing to insert (fail-closed)")
            if entry is None and bid in self._by_id:
                raise ValueError(f"block_id {bid} already indexed for "
                                 "different content")
            plan.append((key, block, parent, bid, entry))
            parent = key

        # Room for fresh blocks: free slots + evictable (unpinned,
        # not part of this plan) entries, LRU first.
        planned = {p[0] for p in plan}
        evictable = [k for k, e in self._entries.items()
                     if e.refcount == 0 and k not in planned]
        room = (self.max_blocks - len(self._entries)) + len(evictable)
        # Truncate the plan to the leading prefix whose fresh blocks
        # fit in ``room``; existing-block hits cost nothing.
        kept, fresh_kept = [], 0
        for item in plan:
            if item[4] is None:
                if fresh_kept >= room:
                    break
                fresh_kept += 1
            kept.append(item)
        skipped = len(plan) - len(kept)
        plan = kept
        overflow = len(self._entries) + fresh_kept - self.max_blocks
        evict_keys = evictable[:overflow] if overflow > 0 else []

        evicted_ids = []
        for key in evict_keys:
            entry = self._entries.pop(key)
            del self._by_id[entry.block_id]
            evicted_ids.append(entry.block_id)
            self.evictions += 1

        canonical, duplicates = [], []
        for key, block, par, bid, entry in plan:
            if entry is not None:
                if pin:
                    entry.refcount += 1
                self._entries.move_to_end(key)
                canonical.append(entry.block_id)
                duplicates.append(bid)
            else:
                self._entries[key] = _Entry(
                    block_id=bid, tokens=block, parent_key=par,
                    refcount=1 if pin else 0)
                self._by_id[bid] = key
                canonical.append(bid)
        return InsertResult(tuple(canonical), tuple(duplicates),
                            tuple(evicted_ids), skipped)

    def release(self, block_ids) -> None:
        """Drop one pin per id. Unknown/double release fails closed."""
        ids = tuple(block_ids)
        entries = []
        for bid in ids:
            _require_int(bid, "block_id")
            key = self._by_id.get(bid)
            if key is None:
                raise ValueError(f"release of unknown block_id {bid}")
            entry = self._entries[key]
            if entry.refcount <= 0:
                raise ValueError(f"release of unpinned block_id {bid}")
            entries.append(entry)
        # Validate the whole batch (incl. repeated ids) before mutating.
        counts: dict[int, int] = {}
        for bid in ids:
            counts[bid] = counts.get(bid, 0) + 1
        for bid, n in counts.items():
            if self._entries[self._by_id[bid]].refcount < n:
                raise ValueError(f"release exceeds pins for block_id {bid}")
        for entry in entries:
            entry.refcount -= 1

    # -- introspection ----------------------------------------------
    @property
    def cached_blocks(self) -> int:
        return len(self._entries)

    @property
    def cached_bytes(self) -> int:
        return len(self._entries) * self.bytes_per_block

    @property
    def pinned_blocks(self) -> int:
        return sum(1 for e in self._entries.values() if e.refcount > 0)

    @staticmethod
    def qwen25_7b_bytes_per_block(block_size: int) -> int:
        """Arithmetic only: 28 layers x 4 KV heads x 128 head_dim x
        2 (K+V) x 2 B (fp16) per token. No weights involved."""
        _require_int(block_size, "block_size")
        return 28 * 4 * 128 * 2 * 2 * block_size
