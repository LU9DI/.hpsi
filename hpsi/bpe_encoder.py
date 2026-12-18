"""Opt-in byte-level BPE encoder (caller-supplied vocab/merges).

The queued HPSI slices cover decode-side detokenization and generation from
token ids, but nothing turns text into ids. This module fills that gap with
an exact, deterministic byte-level BPE encoder:

* The caller supplies the vocabulary (``bytes -> id``) and the ranked merge
  list. Nothing is downloaded and no tokenizer files are read, so using a
  real model's tokenizer remains a separate, gated slice.
* All 256 single bytes must be in the vocabulary (fail-closed at
  construction), so any UTF-8 text is encodable and round-trips exactly.
* Merges are applied lowest-rank-first, leftmost on ties, with a heap over a
  doubly linked list: O(n log n) heap operations, no repeated rescans.
* Special tokens are atomic and opt-in: by default, text containing a
  special-token string raises instead of silently encoding it (the
  prompt-injection-safe behaviour); ``allow_special=True`` splits on them
  with longest-match, left to right.

No pretokenization regex is applied: merges may cross word boundaries
unless the caller splits first via :meth:`BPEEncoder.encode_chunks`. This
module therefore does NOT claim to reproduce any specific model's
tokenization. Default behaviour of the repo is unchanged; nothing imports
this module yet.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Mapping, Sequence

__all__ = ["BPEEncoder", "BPEError", "EncodeStats"]


class BPEError(ValueError):
    """Raised on any invalid vocab/merges/input (fail-closed)."""


def _check_id(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise BPEError(f"{what} id must be a non-negative int, got {value!r}")
    return value


@dataclass(frozen=True)
class EncodeStats:
    input_bytes: int
    merges_applied: int
    token_count: int

    @property
    def bytes_per_token(self) -> float:
        return self.input_bytes / self.token_count if self.token_count else 0.0


class BPEEncoder:
    def __init__(
        self,
        vocab: Mapping[bytes, int],
        merges: Sequence[tuple[bytes, bytes]],
        special_tokens: Mapping[str, int] | None = None,
    ) -> None:
        if not isinstance(vocab, Mapping) or not vocab:
            raise BPEError("vocab must be a non-empty mapping of bytes -> id")
        self._vocab: dict[bytes, int] = {}
        seen_ids: dict[int, bytes] = {}
        for piece, tid in vocab.items():
            if not isinstance(piece, bytes) or not piece:
                raise BPEError(f"vocab piece must be non-empty bytes, got {piece!r}")
            _check_id(tid, "vocab")
            if tid in seen_ids:
                raise BPEError(f"duplicate vocab id {tid} for {seen_ids[tid]!r} and {piece!r}")
            seen_ids[tid] = piece
            self._vocab[piece] = tid
        missing = [b for b in range(256) if bytes([b]) not in self._vocab]
        if missing:
            raise BPEError(
                f"vocab missing {len(missing)} single-byte pieces "
                f"(first: {missing[0]}); byte-level fallback requires all 256"
            )

        self._rank: dict[tuple[bytes, bytes], int] = {}
        for rank, pair in enumerate(merges):
            if (
                not isinstance(pair, tuple)
                or len(pair) != 2
                or not all(isinstance(p, bytes) and p for p in pair)
            ):
                raise BPEError(f"merge #{rank} must be a pair of non-empty bytes, got {pair!r}")
            if pair in self._rank:
                raise BPEError(f"duplicate merge {pair!r}")
            for part in pair:
                if part not in self._vocab:
                    raise BPEError(f"merge #{rank} part {part!r} not in vocab")
            if pair[0] + pair[1] not in self._vocab:
                raise BPEError(f"merge #{rank} result {pair[0] + pair[1]!r} not in vocab")
            self._rank[pair] = rank

        self._special: dict[str, int] = {}
        for text, tid in (special_tokens or {}).items():
            if not isinstance(text, str) or not text:
                raise BPEError(f"special token text must be non-empty str, got {text!r}")
            _check_id(tid, "special token")
            if tid in seen_ids:
                raise BPEError(f"special token {text!r} id {tid} collides with vocab")
            if tid in self._special.values():
                raise BPEError(f"duplicate special token id {tid}")
            self._special[text] = tid
        # Longest first so longest-match wins at a given position.
        self._special_sorted = sorted(self._special, key=len, reverse=True)

    @property
    def vocab_size(self) -> int:
        return len(self._vocab) + len(self._special)

    @property
    def merge_count(self) -> int:
        return len(self._rank)

    # -- core -------------------------------------------------------------

    def _encode_bytes(self, data: bytes) -> tuple[list[int], int]:
        """Return (token ids, merges applied) for raw bytes."""
        n = len(data)
        if n == 0:
            return [], 0
        pieces: list[bytes] = [data[i : i + 1] for i in range(n)]
        prev = list(range(-1, n - 1))
        nxt = list(range(1, n + 1))
        nxt[n - 1] = -1
        alive = [True] * n
        heap: list[tuple[int, int]] = []
        for i in range(n - 1):
            rank = self._rank.get((pieces[i], pieces[i + 1]))
            if rank is not None:
                heapq.heappush(heap, (rank, i))
        merges_applied = 0
        while heap:
            rank, i = heapq.heappop(heap)
            j = nxt[i] if alive[i] else -1
            if j == -1 or not alive[j]:
                continue
            if self._rank.get((pieces[i], pieces[j])) != rank:
                continue  # stale entry; pair changed since it was queued
            pieces[i] = pieces[i] + pieces[j]
            alive[j] = False
            k = nxt[j]
            nxt[i] = k
            if k != -1:
                prev[k] = i
            merges_applied += 1
            p = prev[i]
            if p != -1:
                r = self._rank.get((pieces[p], pieces[i]))
                if r is not None:
                    heapq.heappush(heap, (r, p))
            if k != -1:
                r = self._rank.get((pieces[i], pieces[k]))
                if r is not None:
                    heapq.heappush(heap, (r, i))
        ids = [self._vocab[pieces[i]] for i in range(n) if alive[i]]
        return ids, merges_applied

    def encode_bytes(self, data: bytes) -> list[int]:
        if not isinstance(data, (bytes, bytearray)):
            raise BPEError(f"encode_bytes expects bytes, got {type(data).__name__}")
        return self._encode_bytes(bytes(data))[0]

    def encode(self, text: str, *, allow_special: bool = False) -> list[int]:
        return self.encode_with_stats(text, allow_special=allow_special)[0]

    def encode_with_stats(
        self, text: str, *, allow_special: bool = False
    ) -> tuple[list[int], EncodeStats]:
        if not isinstance(text, str):
            raise BPEError(f"encode expects str, got {type(text).__name__}")
        ids: list[int] = []
        total_bytes = 0
        total_merges = 0
        for segment, special_id in self._split_special(text, allow_special):
            if special_id is not None:
                ids.append(special_id)
                total_bytes += len(segment.encode("utf-8"))
            else:
                data = segment.encode("utf-8")
                seg_ids, seg_merges = self._encode_bytes(data)
                ids.extend(seg_ids)
                total_bytes += len(data)
                total_merges += seg_merges
        return ids, EncodeStats(total_bytes, total_merges, len(ids))

    def encode_chunks(
        self, chunks: Sequence[str], *, allow_special: bool = False
    ) -> list[int]:
        """Encode caller-pretokenized chunks; merges never cross chunk bounds."""
        ids: list[int] = []
        for chunk in chunks:
            ids.extend(self.encode(chunk, allow_special=allow_special))
        return ids

    def _split_special(
        self, text: str, allow_special: bool
    ) -> list[tuple[str, int | None]]:
        if not self._special:
            return [(text, None)]
        parts: list[tuple[str, int | None]] = []
        buf_start = 0
        i = 0
        while i < len(text):
            hit = next(
                (s for s in self._special_sorted if text.startswith(s, i)), None
            )
            if hit is None:
                i += 1
                continue
            if not allow_special:
                raise BPEError(
                    f"text contains special token {hit!r}; pass "
                    "allow_special=True to encode it atomically"
                )
            if buf_start < i:
                parts.append((text[buf_start:i], None))
            parts.append((hit, self._special[hit]))
            i += len(hit)
            buf_start = i
        if buf_start < len(text) or not parts:
            parts.append((text[buf_start:], None))
        return parts
