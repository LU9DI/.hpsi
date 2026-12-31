"""Exact chained-hash prefix cache with per-block file invalidation.

Generic/public implementation, stdlib only. No model/GPU involved: this
caches opaque per-block values (e.g. a KV block handle in a real runtime)
keyed by an exact hash chain over fixed-size text blocks.

Exactness guarantees:
- A block is a hit only if every preceding block is also a hit, in order
  (hash chaining makes a later block unaddressable without its prefix).
- Stored block text is compared character-for-character on lookup, so a
  hit never relies on the hash alone.
- File dependencies are verified against disk before any hit is served,
  at two granularities:
  * Legacy whole-file deps (`file_deps`: path -> sha256 of the whole
    file) attach to every block: any edit evicts the first block.
  * Per-block slice deps (`insert_segments` / `block_slice_deps`): each
    block depends only on the exact character slices of source files
    that overlap that block. Editing the end of a file therefore keeps
    the intact prefix hittable, while the first block whose slice no
    longer matches the file on disk is evicted and stops the hit run:
    zero stale blocks are ever served, and no intact block is lost.
"""

from __future__ import annotations

import codecs
import hashlib
import os
import sys
from collections import OrderedDict
from dataclasses import dataclass, field

BLOCK_CHARS = 512  # ~128 approx tokens (chars/4) per block


def approx_tokens(text: str) -> float:
    """Labelled approximation: chars/4. Not a real tokenizer."""
    return len(text) / 4.0


def file_sha256(path: str) -> str | None:
    """sha256 hex of file bytes, or None if unreadable/missing."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _read_text(path: str) -> str | None:
    """File decoded as utf-8 (errors replaced), or None if unreadable.

    Slice offsets are character offsets into this decoded text, matching
    how callers build prompts from file contents read the same way.
    """
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return None


def _read_text_prefix(path: str, max_chars: int) -> str | None:
    """Decoded text prefix of at most ``max_chars`` chars, or None.

    Reads the file in bounded chunks with an incremental decoder and
    stops as soon as ``max_chars`` characters are available, so
    verifying a slice near the start of a large file never reads (or
    materializes) the whole file. Decoding matches ``_read_text``
    (utf-8, errors replaced); a multi-byte sequence split across chunk
    boundaries is handled by the incremental decoder.
    """
    if max_chars <= 0:
        return ""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    parts: list[str] = []
    have = 0
    try:
        with open(path, "rb") as fh:
            while have < max_chars:
                chunk = fh.read(65536)
                if not chunk:
                    tail = decoder.decode(b"", final=True)
                    if tail:
                        parts.append(tail)
                    break
                text = decoder.decode(chunk)
                if text:
                    parts.append(text)
                    have += len(text)
    except OSError:
        return None
    return "".join(parts)[:max_chars]


def _slice_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _chain_hashes(blocks: list[str], namespace: str) -> list[bytes]:
    prev = hashlib.sha256(b"prefix-cache\x00" + namespace.encode()).digest()
    out = []
    for block in blocks:
        prev = hashlib.sha256(prev + b"\x00" + block.encode()).digest()
        out.append(prev)
    return out


@dataclass(frozen=True)
class FileSliceDep:
    """Dependency on one exact character slice of a source file.

    Fresh iff the file still exists and its current text at
    ``[start:end]`` hashes to ``sha256`` (captured from the prompt text
    at insert time). An edit outside the slice does not affect it; an
    edit inside it, a shift of the content, or deletion makes it stale.
    """

    path: str
    start: int
    end: int
    sha256: str

    def is_fresh(self, cache: dict[str, str | None] | None = None) -> bool:
        """Verify only this slice, reading at most up to ``end`` chars.

        ``cache`` (optional, shared across deps of one lookup) memoizes
        the decoded prefix read per path; a cached prefix shorter than
        this slice needs is re-read with the larger bound, never
        trusted as EOF.
        """
        if cache is not None:
            text = cache.get(self.path)
            if text is None and self.path in cache:
                return False  # known unreadable
            if text is None or len(text) < self.end:
                text = _read_text_prefix(self.path, self.end)
                cache[self.path] = text
        else:
            text = _read_text_prefix(self.path, self.end)
        if text is None or self.end > len(text):
            return False
        return _slice_sha256(text[self.start:self.end]) == self.sha256


@dataclass(frozen=True)
class Segment:
    """One piece of a prompt, optionally sourced from a file.

    If ``path`` is given, ``text`` is claimed to be the file's decoded
    text starting at character offset ``start``. The claim is verified
    on every lookup via slice deps: if it was wrong (or the file has
    since changed there), the affected blocks simply never hit.
    """

    text: str
    path: str | None = None
    start: int = 0


def file_segment(path: str) -> Segment:
    """Segment holding a whole file's current text, sourced from it."""
    text = _read_text(os.fspath(path))
    if text is None:
        raise OSError(f"cannot read file segment: {path}")
    return Segment(text=text, path=os.fspath(path), start=0)


def slice_deps_for_segments(
        segments: list[Segment],
        block_chars: int = BLOCK_CHARS) -> list[list[FileSliceDep]]:
    """Per-full-block slice deps for the prompt ``''.join(s.text)``.

    Block ``i`` covers prompt chars ``[i*block_chars, (i+1)*block_chars)``;
    it depends on every sourced segment overlapping that range, but only
    on the overlapping slice of the segment's file.
    """
    prompt_len = sum(len(s.text) for s in segments)
    n_blocks = prompt_len // block_chars
    deps: list[list[FileSliceDep]] = [[] for _ in range(n_blocks)]
    pos = 0
    for seg in segments:
        seg_end = pos + len(seg.text)
        if seg.path is not None and seg.text:
            first = pos // block_chars
            last = min((seg_end - 1) // block_chars, n_blocks - 1)
            for b in range(first, last + 1):
                lo = max(pos, b * block_chars)
                hi = min(seg_end, (b + 1) * block_chars)
                if lo >= hi:
                    continue
                deps[b].append(FileSliceDep(
                    path=seg.path,
                    start=seg.start + (lo - pos),
                    end=seg.start + (hi - pos),
                    sha256=_slice_sha256(seg.text[lo - pos:hi - pos])))
        pos = seg_end
    return deps


@dataclass
class _Entry:
    block_text: str
    value: object = None
    file_deps: dict[str, str] = field(default_factory=dict)  # path -> sha256
    slice_deps: tuple[FileSliceDep, ...] = ()


@dataclass
class LookupResult:
    hit_blocks: int
    hit_chars: int
    total_blocks: int  # full blocks in the prompt
    stale_evicted: int = 0
    # Opaque values stored for the hit blocks, in block order. Length
    # is exactly ``hit_blocks``; entries inserted without values yield
    # None per block. A miss/stale block contributes nothing.
    values: tuple = ()

    @property
    def hit_tokens_approx(self) -> float:
        return self.hit_chars / 4.0


def _value_bytes(value: object) -> int:
    """Shallow byte estimate for an opaque stored value.

    bytes/str are counted by content; anything else (e.g. a KV block
    handle) by ``sys.getsizeof`` -- the handle itself, not whatever it
    references in a runtime this cache cannot see.
    """
    if value is None:
        return 0
    if isinstance(value, (bytes, bytearray)):
        return len(value)
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    return sys.getsizeof(value)


def _entry_bytes(entry: _Entry) -> int:
    total = len(entry.block_text.encode("utf-8")) + _value_bytes(entry.value)
    total += sum(len(p.encode("utf-8")) + len(d)
                 for p, d in entry.file_deps.items())
    total += sum(len(d.path.encode("utf-8")) + len(d.sha256) + 16
                 for d in entry.slice_deps)
    return total


DEFAULT_MAX_BYTES = 64 << 20  # 64 MiB estimated resident cap


class PrefixCache:
    def __init__(self, namespace: str = "default", max_blocks: int = 4096,
                 block_chars: int = BLOCK_CHARS,
                 max_bytes: int | None = DEFAULT_MAX_BYTES):
        """``max_blocks`` caps entry count; ``max_bytes`` caps estimated
        resident bytes (block text + shallow value size + deps), LRU
        evicting until both hold. ``max_bytes=None`` disables the byte
        cap (count cap only). A single entry larger than ``max_bytes``
        is not stored."""
        if max_blocks < 1 or block_chars < 1:
            raise ValueError("max_blocks and block_chars must be >= 1")
        if max_bytes is not None and max_bytes < 1:
            raise ValueError("max_bytes must be >= 1 or None")
        self.namespace = namespace
        self.max_blocks = max_blocks
        self.block_chars = block_chars
        self.max_bytes = max_bytes
        self._entries: "OrderedDict[bytes, _Entry]" = OrderedDict()
        self._entry_bytes: dict[bytes, int] = {}
        self._bytes = 0
        self.stats = {"lookups": 0, "hit_blocks": 0, "miss_blocks": 0,
                      "stale_evicted": 0, "lru_evicted": 0, "inserts": 0,
                      "bytes": 0, "oversize_skipped": 0}

    # -- internals -----------------------------------------------------
    def _blocks(self, prompt: str) -> list[str]:
        n = len(prompt) // self.block_chars  # full blocks only
        return [prompt[i * self.block_chars:(i + 1) * self.block_chars]
                for i in range(n)]

    def _deps_fresh(self, entry: _Entry,
                    text_cache: dict[str, str | None]) -> bool:
        if any(file_sha256(p) != digest
               for p, digest in entry.file_deps.items()):
            return False
        return all(dep.is_fresh(text_cache) for dep in entry.slice_deps)

    def _drop(self, key: bytes) -> None:
        del self._entries[key]
        self._bytes -= self._entry_bytes.pop(key, 0)
        self.stats["bytes"] = self._bytes

    @property
    def current_bytes(self) -> int:
        """Estimated resident bytes of stored entries (see max_bytes)."""
        return self._bytes

    # -- public API ----------------------------------------------------
    def lookup(self, prompt: str) -> LookupResult:
        """Longest exact cached prefix of `prompt` (full blocks only).

        Stops at the first miss or stale block; a stale block is evicted
        and never served, so hits are exactly the intact prefix.
        """
        blocks = self._blocks(prompt)
        hashes = _chain_hashes(blocks, self.namespace)
        hit = 0
        stale = 0
        values: list = []
        text_cache: dict[str, str | None] = {}  # read each file once
        for block, key in zip(blocks, hashes):
            entry = self._entries.get(key)
            if entry is None or entry.block_text != block:
                break  # exactness: hash alone is never enough
            if (entry.file_deps or entry.slice_deps) and not \
                    self._deps_fresh(entry, text_cache):
                self._drop(key)  # stale: never serve, stop the run
                stale += 1
                break
            self._entries.move_to_end(key)
            values.append(entry.value)
            hit += 1
        self.stats["lookups"] += 1
        self.stats["hit_blocks"] += hit
        self.stats["miss_blocks"] += len(blocks) - hit
        self.stats["stale_evicted"] += stale
        return LookupResult(hit_blocks=hit,
                            hit_chars=hit * self.block_chars,
                            total_blocks=len(blocks),
                            stale_evicted=stale,
                            values=tuple(values))

    def insert(self, prompt: str, values: list | None = None,
               file_deps: dict[str, str] | None = None,
               block_slice_deps: list | None = None) -> int:
        """Cache all full blocks of `prompt`. Returns blocks stored
        (an entry larger than `max_bytes` alone is skipped).

        `values`, if given, is one opaque value per full block.
        `file_deps` (legacy, whole-file) is attached to every block.
        `block_slice_deps`, if given, is one iterable of FileSliceDep
        per full block (see `slice_deps_for_segments`); each block then
        depends only on its own slices.
        """
        blocks = self._blocks(prompt)
        if values is not None and len(values) != len(blocks):
            raise ValueError("values must have one entry per full block")
        if block_slice_deps is not None and \
                len(block_slice_deps) != len(blocks):
            raise ValueError(
                "block_slice_deps must have one entry per full block")
        hashes = _chain_hashes(blocks, self.namespace)
        deps = dict(file_deps or {})
        stored = 0
        for i, (block, key) in enumerate(zip(blocks, hashes)):
            entry = _Entry(
                block_text=block,
                value=None if values is None else values[i],
                file_deps=dict(deps),
                slice_deps=() if block_slice_deps is None
                else tuple(block_slice_deps[i]))
            size = _entry_bytes(entry)
            if self.max_bytes is not None and size > self.max_bytes:
                self.stats["oversize_skipped"] += 1
                continue  # one entry alone busts the byte cap: skip it
            if key in self._entries:
                self._bytes -= self._entry_bytes.pop(key, 0)
            self._entries[key] = entry
            self._entry_bytes[key] = size
            self._bytes += size
            self._entries.move_to_end(key)
            self.stats["inserts"] += 1
            stored += 1
            while len(self._entries) > self.max_blocks or (
                    self.max_bytes is not None
                    and self._bytes > self.max_bytes):
                self._drop(next(iter(self._entries)))  # LRU
                self.stats["lru_evicted"] += 1
            self.stats["bytes"] = self._bytes
        return stored

    def insert_segments(self, segments: list[Segment],
                        values: list | None = None) -> int:
        """Cache the prompt built from `segments`, with per-block slice
        deps derived from the sourced segments. Returns blocks inserted.
        The prompt text is ``''.join(s.text for s in segments)``.
        """
        prompt = "".join(s.text for s in segments)
        return self.insert(
            prompt, values=values,
            block_slice_deps=slice_deps_for_segments(segments,
                                                     self.block_chars))

    def invalidate_changed_files(self) -> int:
        """Proactively evict every entry whose deps no longer match disk.

        With slice deps this evicts only the blocks whose own slice
        changed; intact prefix blocks survive and keep hitting.
        """
        text_cache: dict[str, str | None] = {}
        doomed = [k for k, e in self._entries.items()
                  if (e.file_deps or e.slice_deps)
                  and not self._deps_fresh(e, text_cache)]
        for k in doomed:
            self._drop(k)
        self.stats["stale_evicted"] += len(doomed)
        return len(doomed)

    def __len__(self) -> int:
        return len(self._entries)


def deps_for_files(paths: list[str]) -> dict[str, str]:
    """Capture current content hashes for `paths` (missing -> '' sentinel,
    which will never match a real hash, so the entry is never served).

    Legacy whole-file granularity; prefer `insert_segments` /
    `slice_deps_for_segments` so an edit at the end of a file does not
    invalidate its intact prefix.
    """
    return {os.fspath(p): (file_sha256(os.fspath(p)) or "") for p in paths}
