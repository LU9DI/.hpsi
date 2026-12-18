"""Sparse constrained-decoding masks for tiled lm_head streaming (opt-in).

Gap addressed
-------------
The queued/merged HPSI slices cover a streamed lm_head + sampler
(temperature/top-k/top-p), sparse logit penalties and sparse beam search,
but none of them restricts generation to a grammar.  Grammar-constrained
decoding (e.g. "the output must be one JSON value") needs, at every step,
the set of token ids that keep the partial output a valid prefix of the
grammar, applied to logits that are produced one lm_head tile at a time.

Design constraints honoured here
--------------------------------
* Sparse only: the allowed set is stored as sorted per-tile offsets.
  A dense boolean mask over the whole vocabulary is never materialised
  (``dense_mask_materialized == 0`` by construction), and tiles with no
  allowed token can be skipped entirely by the lm_head streamer.
* Fail-closed: invalid ids, mismatched vocab/tile geometry, a malformed
  current prefix, or an empty allowed set raise instead of silently
  allowing everything.
* Opt-in / default unchanged: nothing imports this module yet; wiring it
  into the generate loop is a separate, later slice.
* Stdlib only, no downloads, no model weights.

Honest limits
-------------
* Token texts are *decoded text* fragments supplied by the caller.  Byte
  level BPE pieces that split a UTF-8 sequence or a JSON escape across
  tokens are out of scope for this slice and must be handled (or rejected)
  by the caller before filtering; this module never guesses bytes.
* The grammar is exactly one top-level JSON value (RFC 8259), optionally
  surrounded by whitespace.  JSON Schema / arbitrary regex / CFG grammars
  are not implemented.
* Filtering costs O(vocab) prefix checks per step in the worst case; the
  win claimed here is only tile skipping + sparse mask storage, not a
  measured latency improvement on any real model.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

__all__ = [
    "ConstrainedDecodingError",
    "TileMask",
    "JsonPrefixState",
    "classify_json_prefix",
    "allowed_token_ids_for_json",
    "build_json_tile_mask",
]


class ConstrainedDecodingError(ValueError):
    """Raised whenever constrained decoding cannot proceed safely."""


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConstrainedDecodingError(f"{name} must be an int, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class TileMask:
    """Allowed token ids as sorted offsets per lm_head tile.

    ``tiles[i]`` holds the sorted offsets (relative to the tile start) of
    allowed ids inside tile ``i``; empty tuple means the tile can be
    skipped by the streamer.  No dense vocab-sized structure exists.
    """

    vocab_size: int
    tile_size: int
    tiles: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        _check_int("vocab_size", self.vocab_size)
        _check_int("tile_size", self.tile_size)
        if self.vocab_size <= 0:
            raise ConstrainedDecodingError("vocab_size must be > 0")
        if self.tile_size <= 0:
            raise ConstrainedDecodingError("tile_size must be > 0")
        expected_tiles = -(-self.vocab_size // self.tile_size)
        if len(self.tiles) != expected_tiles:
            raise ConstrainedDecodingError(
                f"expected {expected_tiles} tiles, got {len(self.tiles)}"
            )
        for index, offsets in enumerate(self.tiles):
            start, end = self.tile_range(index)
            width = end - start
            previous = -1
            for offset in offsets:
                _check_int("offset", offset)
                if not 0 <= offset < width:
                    raise ConstrainedDecodingError(
                        f"offset {offset} outside tile {index} width {width}"
                    )
                if offset <= previous:
                    raise ConstrainedDecodingError("tile offsets must be strictly increasing")
                previous = offset

    # -- construction -----------------------------------------------------
    @classmethod
    def from_allowed_ids(cls, allowed_ids, vocab_size: int, tile_size: int) -> "TileMask":
        _check_int("vocab_size", vocab_size)
        _check_int("tile_size", tile_size)
        if vocab_size <= 0 or tile_size <= 0:
            raise ConstrainedDecodingError("vocab_size and tile_size must be > 0")
        unique: set[int] = set()
        for token_id in allowed_ids:
            _check_int("token_id", token_id)
            if not 0 <= token_id < vocab_size:
                raise ConstrainedDecodingError(
                    f"token_id {token_id} outside vocab_size {vocab_size}"
                )
            unique.add(token_id)
        num_tiles = -(-vocab_size // tile_size)
        buckets: list[list[int]] = [[] for _ in range(num_tiles)]
        for token_id in sorted(unique):
            buckets[token_id // tile_size].append(token_id % tile_size)
        return cls(
            vocab_size=vocab_size,
            tile_size=tile_size,
            tiles=tuple(tuple(bucket) for bucket in buckets),
        )

    # -- geometry / accounting -------------------------------------------
    @property
    def num_tiles(self) -> int:
        return len(self.tiles)

    def tile_range(self, tile_index: int) -> tuple[int, int]:
        _check_int("tile_index", tile_index)
        if not 0 <= tile_index < self.num_tiles:
            raise ConstrainedDecodingError(f"tile_index {tile_index} out of range")
        start = tile_index * self.tile_size
        return start, min(start + self.tile_size, self.vocab_size)

    @property
    def allowed_count(self) -> int:
        return sum(len(offsets) for offsets in self.tiles)

    @property
    def touched_tile_count(self) -> int:
        return sum(1 for offsets in self.tiles if offsets)

    @property
    def skipped_tile_count(self) -> int:
        return self.num_tiles - self.touched_tile_count

    @property
    def stored_offset_count(self) -> int:
        """Ints actually stored; compare against a dense vocab mask."""
        return self.allowed_count

    @property
    def dense_mask_materialized(self) -> int:
        return 0

    def coverage(self) -> float:
        return self.allowed_count / self.vocab_size

    def require_nonempty(self) -> "TileMask":
        if self.allowed_count == 0:
            raise ConstrainedDecodingError(
                "constrained decoding has no allowed token (fail-closed)"
            )
        return self

    # -- queries ----------------------------------------------------------
    def is_allowed(self, token_id: int) -> bool:
        _check_int("token_id", token_id)
        if not 0 <= token_id < self.vocab_size:
            raise ConstrainedDecodingError(f"token_id {token_id} outside vocab")
        offsets = self.tiles[token_id // self.tile_size]
        offset = token_id % self.tile_size
        pos = bisect.bisect_left(offsets, offset)
        return pos < len(offsets) and offsets[pos] == offset

    def allowed_ids_in_tile(self, tile_index: int) -> tuple[int, ...]:
        start, _ = self.tile_range(tile_index)
        return tuple(start + offset for offset in self.tiles[tile_index])

    def iter_tile_plan(self):
        """Yield (tile_index, start, end, allowed_offsets) for touched tiles.

        Untouched tiles are omitted so a streamed lm_head can skip computing
        them at all under this constraint.
        """
        for index, offsets in enumerate(self.tiles):
            if offsets:
                start, end = self.tile_range(index)
                yield index, start, end, offsets

    # -- algebra ----------------------------------------------------------
    def _check_compatible(self, other: "TileMask") -> None:
        if not isinstance(other, TileMask):
            raise ConstrainedDecodingError("other must be a TileMask")
        if (self.vocab_size, self.tile_size) != (other.vocab_size, other.tile_size):
            raise ConstrainedDecodingError(
                "TileMask geometry mismatch: "
                f"{(self.vocab_size, self.tile_size)} vs {(other.vocab_size, other.tile_size)}"
            )

    def intersect(self, other: "TileMask") -> "TileMask":
        self._check_compatible(other)
        merged = []
        for mine, theirs in zip(self.tiles, other.tiles):
            theirs_set = set(theirs)
            merged.append(tuple(o for o in mine if o in theirs_set))
        return TileMask(self.vocab_size, self.tile_size, tuple(merged))

    def union(self, other: "TileMask") -> "TileMask":
        self._check_compatible(other)
        merged = [
            tuple(sorted(set(mine) | set(theirs)))
            for mine, theirs in zip(self.tiles, other.tiles)
        ]
        return TileMask(self.vocab_size, self.tile_size, tuple(merged))

    # -- application ------------------------------------------------------
    def apply_to_logits_tile(self, logits, tile_index: int) -> list[float]:
        """Return a copy of one tile's logits with disallowed entries -inf.

        The input sequence is never mutated.  Length must match the tile
        width exactly (the last tile may be narrower); anything else is a
        geometry bug and fails closed.
        """
        start, end = self.tile_range(tile_index)
        width = end - start
        values = list(logits)
        if len(values) != width:
            raise ConstrainedDecodingError(
                f"logits tile length {len(values)} != tile width {width}"
            )
        allowed = set(self.tiles[tile_index])
        out: list[float] = []
        for offset, value in enumerate(values):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConstrainedDecodingError("logits must be real numbers")
            numeric = float(value)
            if math.isnan(numeric):
                raise ConstrainedDecodingError("logit is NaN (fail-closed)")
            out.append(numeric if offset in allowed else -math.inf)
        return out


# ---------------------------------------------------------------------------
# JSON prefix grammar (one top-level RFC 8259 value)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JsonPrefixState:
    valid_prefix: bool
    complete: bool  # a full top-level value (plus optional ws) is present


class _Incomplete(Exception):
    pass


class _Invalid(Exception):
    pass


_WS = " \t\n\r"
_HEX = set("0123456789abcdefABCDEF")
_ESCAPES = set('"\\/bfnrt')


class _JsonPrefixParser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0
        self.n = len(text)

    def _peek(self) -> str:
        if self.pos >= self.n:
            raise _Incomplete
        return self.text[self.pos]

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.text[self.pos] in _WS:
            self.pos += 1

    def parse(self) -> JsonPrefixState:
        try:
            self._skip_ws()
            self._value()
            self._skip_ws()
            if self.pos != self.n:
                raise _Invalid
            return JsonPrefixState(valid_prefix=True, complete=True)
        except _Incomplete:
            return JsonPrefixState(valid_prefix=True, complete=False)
        except _Invalid:
            return JsonPrefixState(valid_prefix=False, complete=False)

    def _value(self) -> None:
        ch = self._peek()
        if ch == "{":
            self._object()
        elif ch == "[":
            self._array()
        elif ch == '"':
            self._string()
        elif ch == "t":
            self._literal("true")
        elif ch == "f":
            self._literal("false")
        elif ch == "n":
            self._literal("null")
        elif ch == "-" or ch.isdigit():
            self._number()
        else:
            raise _Invalid

    def _literal(self, word: str) -> None:
        for expected in word:
            if self.pos >= self.n:
                raise _Incomplete
            if self.text[self.pos] != expected:
                raise _Invalid
            self.pos += 1

    def _string(self) -> None:
        self.pos += 1  # opening quote
        while True:
            if self.pos >= self.n:
                raise _Incomplete
            ch = self.text[self.pos]
            if ch == '"':
                self.pos += 1
                return
            if ch == "\\":
                self.pos += 1
                if self.pos >= self.n:
                    raise _Incomplete
                esc = self.text[self.pos]
                if esc in _ESCAPES:
                    self.pos += 1
                elif esc == "u":
                    self.pos += 1
                    for _ in range(4):
                        if self.pos >= self.n:
                            raise _Incomplete
                        if self.text[self.pos] not in _HEX:
                            raise _Invalid
                        self.pos += 1
                else:
                    raise _Invalid
            elif ord(ch) < 0x20:
                raise _Invalid
            else:
                self.pos += 1

    def _number(self) -> None:
        if self._peek() == "-":
            self.pos += 1
            if self.pos >= self.n:
                raise _Incomplete
        # integer part: 0 | [1-9][0-9]*
        ch = self._peek()
        if ch == "0":
            self.pos += 1
        elif ch.isdigit():  # 1-9 here (0 handled above)
            while self.pos < self.n and self.text[self.pos].isdigit():
                self.pos += 1
        else:
            raise _Invalid
        # fraction
        if self.pos < self.n and self.text[self.pos] == ".":
            self.pos += 1
            if self.pos >= self.n:
                raise _Incomplete
            if not self.text[self.pos].isdigit():
                raise _Invalid
            while self.pos < self.n and self.text[self.pos].isdigit():
                self.pos += 1
        # exponent
        if self.pos < self.n and self.text[self.pos] in "eE":
            self.pos += 1
            if self.pos >= self.n:
                raise _Incomplete
            if self.text[self.pos] in "+-":
                self.pos += 1
                if self.pos >= self.n:
                    raise _Incomplete
            if not self.text[self.pos].isdigit():
                raise _Invalid
            while self.pos < self.n and self.text[self.pos].isdigit():
                self.pos += 1

    def _object(self) -> None:
        self.pos += 1  # {
        self._skip_ws()
        if self._peek() == "}":
            self.pos += 1
            return
        while True:
            self._skip_ws()
            if self._peek() != '"':
                raise _Invalid
            self._string()
            self._skip_ws()
            if self._peek() != ":":
                raise _Invalid
            self.pos += 1
            self._skip_ws()
            self._value()
            self._skip_ws()
            ch = self._peek()
            if ch == "}":
                self.pos += 1
                return
            if ch != ",":
                raise _Invalid
            self.pos += 1

    def _array(self) -> None:
        self.pos += 1  # [
        self._skip_ws()
        if self._peek() == "]":
            self.pos += 1
            return
        while True:
            self._skip_ws()
            self._value()
            self._skip_ws()
            ch = self._peek()
            if ch == "]":
                self.pos += 1
                return
            if ch != ",":
                raise _Invalid
            self.pos += 1


def classify_json_prefix(text: str) -> JsonPrefixState:
    """Classify ``text`` as invalid / valid-but-incomplete / complete JSON."""
    if not isinstance(text, str):
        raise ConstrainedDecodingError("text must be a str")
    return _JsonPrefixParser(text).parse()


def allowed_token_ids_for_json(
    current_text: str,
    token_texts,
    *,
    eos_id: int | None = None,
) -> tuple[int, ...]:
    """Ids whose decoded text keeps ``current_text`` a valid JSON prefix.

    ``eos_id`` (index into ``token_texts``) is allowed only when the current
    text is already a complete JSON value; its own text is ignored.  Empty
    non-EOS token texts are never allowed (they would loop forever).
    Fails closed if ``current_text`` is not itself a valid prefix.
    """
    state = classify_json_prefix(current_text)
    if not state.valid_prefix:
        raise ConstrainedDecodingError("current_text is not a valid JSON prefix")
    texts = list(token_texts)
    if eos_id is not None:
        _check_int("eos_id", eos_id)
        if not 0 <= eos_id < len(texts):
            raise ConstrainedDecodingError("eos_id outside token_texts")
    allowed: list[int] = []
    for token_id, fragment in enumerate(texts):
        if token_id == eos_id:
            if state.complete:
                allowed.append(token_id)
            continue
        if not isinstance(fragment, str):
            raise ConstrainedDecodingError("token_texts entries must be str")
        if fragment == "":
            continue
        if classify_json_prefix(current_text + fragment).valid_prefix:
            allowed.append(token_id)
    return tuple(allowed)


def build_json_tile_mask(
    current_text: str,
    token_texts,
    tile_size: int,
    *,
    eos_id: int | None = None,
) -> TileMask:
    """Build the sparse tile mask for the next JSON-constrained step.

    Raises (fail-closed) when no token can continue the grammar, instead of
    returning an all-disallowed mask a sampler might mishandle.
    """
    texts = list(token_texts)
    if not texts:
        raise ConstrainedDecodingError("token_texts must be non-empty")
    allowed = allowed_token_ids_for_json(current_text, texts, eos_id=eos_id)
    mask = TileMask.from_allowed_ids(allowed, vocab_size=len(texts), tile_size=tile_size)
    return mask.require_nonempty()
