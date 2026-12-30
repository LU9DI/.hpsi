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

import hashlib
import os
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
        if cache is not None:
            if self.path not in cache:
                cache[self.path] = _read_text(self.path)
            text = cache[self.path]
        else:
            text = _read_text(self.path)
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

    @property
    def hit_tokens_approx(self) -> float:
        return self.hit_chars / 4.0


class PrefixCache:
    def __init__(self, namespace: str = "default", max_blocks: int = 4096,
                 block_chars: int = BLOCK_CHARS):
        if max_blocks < 1 or block_chars < 1:
            raise ValueError("max_blocks and block_chars must be >= 1")
        self.namespace = namespace
        self.max_blocks = max_blocks
        self.block_chars = block_chars
        self._entries: "OrderedDict[bytes, _Entry]" = OrderedDict()
        self.stats = {"lookups": 0, "hit_blocks": 0, "miss_blocks": 0,
                      "stale_evicted": 0, "lru_evicted": 0, "inserts": 0}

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
        text_cache: dict[str, str | None] = {}  # read each file once
        for block, key in zip(blocks, hashes):
            entry = self._entries.get(key)
            if entry is None or entry.block_text != block:
                break  # exactness: hash alone is never enough
            if (entry.file_deps or entry.slice_deps) and not \
                    self._deps_fresh(entry, text_cache):
                del self._entries[key]  # stale: never serve, stop the run
                stale += 1
                break
            self._entries.move_to_end(key)
            hit += 1
        self.stats["lookups"] += 1
        self.stats["hit_blocks"] += hit
        self.stats["miss_blocks"] += len(blocks) - hit
        self.stats["stale_evicted"] += stale
        return LookupResult(hit_blocks=hit,
                            hit_chars=hit * self.block_chars,
                            total_blocks=len(blocks),
                            stale_evicted=stale)

    def insert(self, prompt: str, values: list | None = None,
               file_deps: dict[str, str] | None = None,
               block_slice_deps: list | None = None) -> int:
        """Cache all full blocks of `prompt`. Returns blocks inserted.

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
        for i, (block, key) in enumerate(zip(blocks, hashes)):
            self._entries[key] = _Entry(
                block_text=block,
                value=None if values is None else values[i],
                file_deps=dict(deps),
                slice_deps=() if block_slice_deps is None
                else tuple(block_slice_deps[i]))
            self._entries.move_to_end(key)
            self.stats["inserts"] += 1
            while len(self._entries) > self.max_blocks:
                self._entries.popitem(last=False)  # LRU
                self.stats["lru_evicted"] += 1
        return len(blocks)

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
            del self._entries[k]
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
