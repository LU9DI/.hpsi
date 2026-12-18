"""Opt-in incremental detokenizer with stop-string holdback.

The queued generation loop emits token ids. Turning them into streamed
text naively (re-decode the whole prefix every step) is O(n^2) work and
leaks two kinds of garbage to the user: U+FFFD replacement characters
when a byte-level BPE token splits a multi-byte UTF-8 character, and
the first half of a stop string that spans two tokens (which then
cannot be un-emitted when the second half arrives).

``IncrementalDetokenizer`` fixes both with bounded state:

* token pieces are raw ``bytes`` (the caller maps token id -> piece
  bytes, e.g. from the Qwen byte-level BPE vocab); an incomplete UTF-8
  tail (at most 3 bytes) is held until the rest of the character
  arrives, and invalid UTF-8 raises instead of emitting U+FFFD;
* decoded text is held back only while it is a proper prefix of some
  stop string, so a completed stop string is truncated exactly and
  never partially emitted; the holdback is therefore bounded by
  ``max(len(s) for s in stop_strings) - 1`` characters plus the UTF-8
  tail, independent of generation length;
* total decode work is O(total bytes): each byte is decoded once.

Opt-in and fail-closed: construction raises unless ``enabled=True``;
every ``feed`` validates (token id type, known id, piece type) before
mutating any state, so a rejected token leaves the stream untouched.
Nothing imports this module yet; defaults elsewhere are unchanged.
No tokenizer files or weights are read here.
"""

from __future__ import annotations

from collections.abc import Mapping

_MAX_STOP_STRINGS = 32
_MAX_STOP_LEN = 256


class IncrementalDetokenizer:
    """Stream token ids to safe text chunks. See module docstring."""

    def __init__(
        self,
        pieces: Mapping[int, bytes],
        *,
        stop_strings: tuple[str, ...] = (),
        enabled: bool = False,
    ) -> None:
        if enabled is not True:
            raise ValueError(
                "IncrementalDetokenizer is opt-in: pass enabled=True")
        if not isinstance(pieces, Mapping) or not pieces:
            raise ValueError("pieces must be a non-empty mapping")
        stops = tuple(stop_strings)
        if len(stops) > _MAX_STOP_STRINGS:
            raise ValueError(
                f"at most {_MAX_STOP_STRINGS} stop strings allowed")
        for s in stops:
            if not isinstance(s, str) or not s:
                raise ValueError("stop strings must be non-empty str")
            if len(s) > _MAX_STOP_LEN:
                raise ValueError(
                    f"stop string longer than {_MAX_STOP_LEN} chars")
        if len(set(stops)) != len(stops):
            raise ValueError("duplicate stop strings")
        # Reference, not copy: a 152k-entry vocab mapping stays caller-owned.
        # Pieces are validated per feed, before any state mutation.
        self._pieces = pieces
        self._stops = stops
        self._max_holdback_chars = max((len(s) - 1 for s in stops),
                                       default=0)
        self._pending_bytes = b""   # incomplete UTF-8 tail, <= 3 bytes
        self._pending_text = ""     # stop-prefix holdback, bounded above
        self._stopped = False
        self._flushed = False
        self.tokens_fed = 0
        self.bytes_fed = 0
        self.chars_emitted = 0
        self.peak_holdback_chars = 0
        self.peak_pending_bytes = 0

    @property
    def stopped(self) -> bool:
        return self._stopped

    @property
    def holdback_chars(self) -> int:
        return len(self._pending_text)

    @property
    def max_holdback_chars(self) -> int:
        return self._max_holdback_chars

    def feed(self, token_id: int) -> str:
        """Feed one token id; return the text that is safe to emit now
        (possibly ``""`` while a character/stop prefix is incomplete)."""
        if self._flushed:
            raise RuntimeError("feed after flush")
        if self._stopped:
            raise RuntimeError("feed after stop string matched")
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise ValueError("token_id must be an int")
        if token_id < 0:
            raise ValueError("token_id must be >= 0")
        try:
            piece = self._pieces[token_id]
        except KeyError:
            raise ValueError(f"unknown token_id {token_id}") from None
        if not isinstance(piece, (bytes, bytearray)):
            raise ValueError("token piece must be bytes")
        piece = bytes(piece)
        if not piece:
            raise ValueError("token piece must be non-empty")

        # Decode locally first: on invalid UTF-8 nothing is mutated.
        buf = self._pending_bytes + piece
        try:
            text = buf.decode("utf-8")
            tail = b""
        except UnicodeDecodeError as exc:
            if exc.reason != "unexpected end of data":
                raise ValueError(
                    f"invalid UTF-8 in token stream: {exc}") from None
            text = buf[:exc.start].decode("utf-8")
            tail = buf[exc.start:]
            if len(tail) > 3:  # defensive; decoder guarantees <= 3
                raise ValueError("UTF-8 tail longer than 3 bytes")

        combined = self._pending_text + text
        emit, hold, stopped = self._split(combined)

        self._pending_bytes = tail
        self._pending_text = hold
        self._stopped = stopped
        self.tokens_fed += 1
        self.bytes_fed += len(piece)
        self.chars_emitted += len(emit)
        self.peak_holdback_chars = max(self.peak_holdback_chars, len(hold))
        self.peak_pending_bytes = max(self.peak_pending_bytes, len(tail))
        return emit

    def feed_many(self, token_ids) -> str:
        """Feed ids in order, stopping early if a stop string matches
        (remaining ids are not consumed). Returns concatenated text."""
        out = []
        for token_id in token_ids:
            out.append(self.feed(token_id))
            if self._stopped:
                break
        return "".join(out)

    def flush(self) -> str:
        """End of generation: emit held-back text (a stop-prefix that
        never completed is real output). Raises, without mutating, if
        the stream ends mid-character."""
        if self._flushed:
            return ""
        if self._stopped:
            self._flushed = True
            return ""
        if self._pending_bytes:
            raise ValueError(
                "stream ends with incomplete UTF-8 sequence "
                f"({len(self._pending_bytes)} byte(s) held)")
        emit, self._pending_text = self._pending_text, ""
        self._flushed = True
        self.chars_emitted += len(emit)
        return emit

    def reset(self) -> None:
        self._pending_bytes = b""
        self._pending_text = ""
        self._stopped = False
        self._flushed = False
        self.tokens_fed = 0
        self.bytes_fed = 0
        self.chars_emitted = 0
        self.peak_holdback_chars = 0
        self.peak_pending_bytes = 0

    def _split(self, text: str) -> tuple[str, str, bool]:
        """(emit, hold, stopped): truncate at earliest stop match,
        else hold the longest suffix that is a proper stop prefix."""
        best_idx, best_len = -1, 0
        for s in self._stops:
            idx = text.find(s)
            if idx != -1 and (best_idx == -1 or idx < best_idx
                              or (idx == best_idx and len(s) > best_len)):
                best_idx, best_len = idx, len(s)
        if best_idx != -1:
            return text[:best_idx], "", True
        hold = 0
        for s in self._stops:
            # Longest proper prefix of s that is a suffix of text.
            for k in range(min(len(s) - 1, len(text)), hold, -1):
                if text.endswith(s[:k]):
                    hold = k
                    break
        if hold:
            return text[:-hold], text[-hold:], False
        return text, "", False
