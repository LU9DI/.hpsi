"""Zero-weight n-gram (prompt-lookup) draft source for speculative decoding.

Night13 shipped the exact speculative-decoding *verifier* and listed
"draft wiring" as a follow-up: nothing in the queue proposes draft
tokens.  A conventional draft model would cost extra resident weights
-- the opposite of HPSI's goal (run heavy models in little memory).
Prompt-lookup drafting (Saxena 2023) needs no weights at all: find the
longest suffix of the current sequence that occurred earlier in the
context (prompt + generated so far) and propose the tokens that
followed that earlier occurrence.  It shines exactly where a streamed
heavy model is most painful -- summarisation, RAG, code editing and
other copy-heavy generation -- and proposes nothing on novel text.

Exactness argument: this module only *proposes*.  Paired with the
night13 verifier (rejection sampling / greedy match against the
target), the emitted distribution stays exactly the target's; a bad
proposal costs one wasted verify slot, never quality.  Standalone it
changes no default behaviour: construction is opt-in
(``enabled=True``) and nothing imports it yet.

Memory is bounded and accounted: the index stores, per distinct
n-gram, the two most recent start positions, for
``min_n..max_n``.  ``max_index_entries`` caps the index; once full,
new n-grams are simply not indexed (draft quality degrades, output
quality cannot -- see above) and ``stats()["saturated"]`` reports it
honestly instead of growing without bound on a long context.
"""

from __future__ import annotations

from dataclasses import dataclass


class NGramDraftError(ValueError):
    """Fail-closed validation error; raised before any mutation."""


@dataclass(frozen=True)
class Proposal:
    tokens: tuple[int, ...]  # proposed draft tokens (may be empty)
    matched_n: int           # n-gram length that matched (0 = no match)
    source_pos: int          # start index of the earlier occurrence (-1)


def _check_token(tok: object) -> int:
    if isinstance(tok, bool) or not isinstance(tok, int) or tok < 0:
        raise NGramDraftError(f"invalid token id: {tok!r}")
    return tok


class NGramDraft:
    """Incremental prompt-lookup drafter over one token sequence.

    Feed prompt + accepted tokens via :meth:`extend`, call
    :meth:`propose` before each target forward, and report how many
    proposed tokens the verifier accepted via :meth:`record_outcome`
    for honest acceptance accounting.
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        min_n: int = 2,
        max_n: int = 5,
        max_draft: int = 8,
        max_index_entries: int = 200_000,
    ) -> None:
        if enabled is not True:
            raise NGramDraftError(
                "NGramDraft is opt-in: pass enabled=True explicitly"
            )
        for name, val, lo in (
            ("min_n", min_n, 1), ("max_n", max_n, 1),
            ("max_draft", max_draft, 1),
            ("max_index_entries", max_index_entries, 1),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < lo:
                raise NGramDraftError(f"{name} must be int >= {lo}: {val!r}")
        if max_n < min_n:
            raise NGramDraftError("max_n must be >= min_n")
        self.min_n, self.max_n = min_n, max_n
        self.max_draft = max_draft
        self.max_index_entries = max_index_entries
        self._seq: list[int] = []
        # n -> {ngram tuple: (latest start, previous start or -1)}.
        # Two positions are kept because the latest occurrence of the
        # current suffix is the suffix itself, which is unusable; the
        # previous one is the prompt-lookup source.
        self._index: dict[int, dict[tuple[int, ...], tuple[int, int]]] = {
            n: {} for n in range(min_n, max_n + 1)
        }
        self._entries = 0
        self._saturated = False
        self._proposals = 0
        self._proposed_tokens = 0
        self._accepted_tokens = 0
        self._matched_hist: dict[int, int] = {}

    # -- ingestion ----------------------------------------------------
    def extend(self, tokens) -> None:
        """Append tokens (prompt or accepted) and index their n-grams.

        All tokens are validated before any mutation (fail-closed).
        """
        toks = [_check_token(t) for t in tokens]
        base = len(self._seq)
        self._seq.extend(toks)
        # Index every n-gram ending at or after the first new token,
        # i.e. start positions that were not fully inside the old seq.
        for n in range(self.min_n, self.max_n + 1):
            table = self._index[n]
            first_start = max(0, base - n + 1)
            for start in range(first_start, len(self._seq) - n + 1):
                key = tuple(self._seq[start:start + n])
                if key in table:
                    latest, _prev = table[key]
                    if start != latest:
                        table[key] = (start, latest)
                elif self._entries < self.max_index_entries:
                    table[key] = (start, -1)
                    self._entries += 1
                else:
                    self._saturated = True

    def reset(self) -> None:
        self._seq.clear()
        for table in self._index.values():
            table.clear()
        self._entries = 0
        self._saturated = False
        self._proposals = self._proposed_tokens = self._accepted_tokens = 0
        self._matched_hist.clear()

    # -- drafting -----------------------------------------------------
    def propose(self, k: int | None = None) -> Proposal:
        """Propose up to ``k`` draft tokens from the longest suffix match.

        The matched occurrence must end strictly before the current
        suffix starts being the only copy -- concretely its
        continuation must exist inside the sequence and the occurrence
        must not be the suffix itself.  No match -> empty proposal
        (caller falls back to a plain autoregressive step).
        """
        if k is None:
            k = self.max_draft
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= self.max_draft:
            raise NGramDraftError(f"k must be int in [1, {self.max_draft}]: {k!r}")
        seq, length = self._seq, len(self._seq)
        self._proposals += 1
        for n in range(min(self.max_n, length), self.min_n - 1, -1):
            suffix = tuple(seq[length - n:])
            occ = self._index[n].get(suffix)
            if occ is None:
                continue
            # A usable occurrence needs a continuation inside the
            # sequence and must not be the suffix itself: pos+n<length.
            pos = next((p for p in occ if 0 <= p and p + n < length), -1)
            if pos < 0:
                continue
            draft = tuple(seq[pos + n: pos + n + k])
            if not draft:
                continue
            self._proposed_tokens += len(draft)
            self._matched_hist[n] = self._matched_hist.get(n, 0) + 1
            return Proposal(tokens=draft, matched_n=n, source_pos=pos)
        self._matched_hist[0] = self._matched_hist.get(0, 0) + 1
        return Proposal(tokens=(), matched_n=0, source_pos=-1)

    def record_outcome(self, accepted: int) -> None:
        """Record verifier-accepted count for the last proposal(s)."""
        if isinstance(accepted, bool) or not isinstance(accepted, int) or accepted < 0:
            raise NGramDraftError(f"accepted must be int >= 0: {accepted!r}")
        if self._accepted_tokens + accepted > self._proposed_tokens:
            raise NGramDraftError("accepted exceeds proposed tokens")
        self._accepted_tokens += accepted

    # -- accounting ---------------------------------------------------
    def stats(self) -> dict:
        return {
            "sequence_len": len(self._seq),
            "index_entries": self._entries,
            "index_cap": self.max_index_entries,
            "saturated": self._saturated,
            "proposals": self._proposals,
            "proposed_tokens": self._proposed_tokens,
            "accepted_tokens": self._accepted_tokens,
            "acceptance_rate": (
                self._accepted_tokens / self._proposed_tokens
                if self._proposed_tokens else None
            ),
            "matched_n_hist": dict(sorted(self._matched_hist.items())),
            # Rough upper bound: tuple key + int + dict slot per entry.
            "index_bytes_estimate": self._entries * (56 + 8 * self.max_n + 72),
        }
