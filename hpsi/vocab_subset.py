"""HPSI night66 -- domain vocabulary-subset planner (opt-in, fail-closed).

Idea
----
Embedding and lm_head matrices have one row per vocabulary token.  For a
deployment whose text support is genuinely limited (one language/script,
one domain, a fixed tool/JSON grammar), most rows are never read or
emitted.  This planner selects the smallest token subset that covers a
caller-declared fraction of calibration token mass -- mandatory/special
ids always kept -- and produces an exact old->new id remap so the caller
can extract only the kept rows of embedding/lm_head.

Exactness boundary (stated, not hidden)
----------------------------------------
Kept rows are extracted verbatim, so logits/embeddings for kept tokens
are bit-identical to the full model.  Pruned tokens, however, can neither
be consumed nor emitted: this is NOT the same model on unrestricted
text.  Any prompt token outside the subset is refused fail-closed
(``remap_tokens`` raises, no partial result), so a caller must fall back
to the full vocabulary instead of silently mistranslating.  The coverage
certificate is over the calibration counts only; it says nothing about
future/domain-shifted text -- ``assert_eval_coverage`` exists so a live
count sample can veto a stale plan.

Stdlib only.  No model download, no I/O, deterministic (count ties break
toward the lower token id; kept ids are stored sorted ascending).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MAX_VOCAB_SIZE = 1_048_576
MAX_TOKENS_PER_CALL = 1_048_576


class VocabSubsetError(ValueError):
    """Raised on any invalid input or refused (fail-closed) plan."""


@dataclass(frozen=True)
class VocabSubsetConfig:
    """Strict opt-in: disabled by default, behaviour unchanged when off."""

    enabled: bool = False
    # A live/eval count sample must cover at least this mass under the
    # plan, or assert_eval_coverage refuses it (domain-shift guard).
    min_eval_coverage: float = 0.999

    def validate(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be bool")
        if (isinstance(self.min_eval_coverage, bool)
                or not isinstance(self.min_eval_coverage, (int, float))
                or not math.isfinite(self.min_eval_coverage)
                or not 0.0 < self.min_eval_coverage <= 1.0):
            raise VocabSubsetError("min_eval_coverage must be in (0, 1]")


def _require_enabled(config: VocabSubsetConfig) -> None:
    if not isinstance(config, VocabSubsetConfig):
        raise TypeError("config must be VocabSubsetConfig")
    config.validate()
    if config.enabled is not True:
        raise VocabSubsetError(
            "vocab subset is opt-in: pass VocabSubsetConfig(enabled=True)")


def _check_counts(counts: object, name: str) -> tuple[int, int]:
    """Return (vocab_size, total).  Counts must be non-negative ints."""
    if not isinstance(counts, (list, tuple)) or not counts:
        raise VocabSubsetError(f"{name} must be a non-empty list/tuple")
    if len(counts) > MAX_VOCAB_SIZE:
        raise VocabSubsetError(f"{name} exceeds cap {MAX_VOCAB_SIZE}")
    total = 0
    for c in counts:
        if isinstance(c, bool) or not isinstance(c, int) or c < 0:
            raise VocabSubsetError(f"{name} entries must be ints >= 0")
        total += c
    if total <= 0:
        raise VocabSubsetError(f"{name} total must be > 0")
    return len(counts), total


@dataclass(frozen=True)
class VocabSubsetPlan:
    vocab_size: int
    kept_ids: tuple[int, ...]          # sorted ascending, unique
    calibration_coverage: float        # covered calibration mass, [0, 1]
    target_coverage: float

    def __post_init__(self) -> None:
        if list(self.kept_ids) != sorted(set(self.kept_ids)):
            raise VocabSubsetError("kept_ids must be sorted and unique")
        if self.kept_ids and (self.kept_ids[0] < 0
                               or self.kept_ids[-1] >= self.vocab_size):
            raise VocabSubsetError("kept_ids out of range")

    @property
    def kept_count(self) -> int:
        return len(self.kept_ids)

    @property
    def kept_fraction(self) -> float:
        return len(self.kept_ids) / self.vocab_size

    def contains(self, token_id: int) -> bool:
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise VocabSubsetError("token_id must be int")
        # kept_ids is sorted; binary search via bisect on the tuple.
        import bisect
        i = bisect.bisect_left(self.kept_ids, token_id)
        return i < len(self.kept_ids) and self.kept_ids[i] == token_id

    def new_id(self, token_id: int) -> int:
        """Old -> contiguous new id; pruned ids are refused, never mapped."""
        import bisect
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise VocabSubsetError("token_id must be int")
        i = bisect.bisect_left(self.kept_ids, token_id)
        if i >= len(self.kept_ids) or self.kept_ids[i] != token_id:
            raise VocabSubsetError(
                f"token {token_id} is pruned by this plan; "
                "fall back to the full vocabulary (fail-closed)")
        return i

    def old_id(self, new_id: int) -> int:
        if (isinstance(new_id, bool) or not isinstance(new_id, int)
                or not 0 <= new_id < len(self.kept_ids)):
            raise VocabSubsetError("new_id out of range")
        return self.kept_ids[new_id]


def plan_vocab_subset(counts, mandatory_ids=(), *, target_coverage: float,
                      max_kept: int | None = None,
                      config: VocabSubsetConfig) -> VocabSubsetPlan:
    """Smallest subset covering ``target_coverage`` of calibration mass.

    Mandatory ids are kept first (even at zero count: specials/EOS must
    survive).  Remaining ids are added by descending count, ties toward
    the lower id, until coverage is met.  Zero-count non-mandatory ids
    are never added -- note this means target_coverage=1.0 certifies the
    calibration mass only, not unseen tokens.  If ``max_kept`` makes the
    target unreachable the plan is refused instead of silently shipping
    lower coverage than declared.
    """
    _require_enabled(config)
    vocab_size, total = _check_counts(counts, "counts")
    if (isinstance(target_coverage, bool)
            or not isinstance(target_coverage, (int, float))
            or not math.isfinite(target_coverage)
            or not 0.0 < target_coverage <= 1.0):
        raise VocabSubsetError("target_coverage must be in (0, 1]")
    if max_kept is not None and (isinstance(max_kept, bool)
                                 or not isinstance(max_kept, int)
                                 or not 1 <= max_kept <= vocab_size):
        raise VocabSubsetError("max_kept must be an int in [1, vocab_size]")
    if not isinstance(mandatory_ids, (list, tuple)):
        raise VocabSubsetError("mandatory_ids must be a list/tuple")
    mandatory: set[int] = set()
    for t in mandatory_ids:
        if isinstance(t, bool) or not isinstance(t, int) \
                or not 0 <= t < vocab_size:
            raise VocabSubsetError("mandatory id out of range")
        if t in mandatory:
            raise VocabSubsetError("mandatory ids must be unique")
        mandatory.add(t)
    if max_kept is not None and len(mandatory) > max_kept:
        raise VocabSubsetError("mandatory ids exceed max_kept (fail-closed)")

    covered = sum(counts[t] for t in mandatory)
    kept = set(mandatory)
    if covered / total < target_coverage:
        ranked = sorted(
            (t for t in range(vocab_size)
             if t not in mandatory and counts[t] > 0),
            key=lambda t: (-counts[t], t))
        for t in ranked:
            if max_kept is not None and len(kept) >= max_kept:
                break
            kept.add(t)
            covered += counts[t]
            if covered / total >= target_coverage:
                break
    coverage = covered / total
    if coverage < target_coverage:
        raise VocabSubsetError(
            f"target coverage {target_coverage} unreachable within "
            f"max_kept={max_kept}: best {coverage:.6f} (fail-closed, "
            "no under-covering plan emitted)")
    return VocabSubsetPlan(
        vocab_size=vocab_size,
        kept_ids=tuple(sorted(kept)),
        calibration_coverage=coverage,
        target_coverage=float(target_coverage),
    )


def remap_tokens(plan: VocabSubsetPlan, token_ids) -> list[int]:
    """Remap a prompt; ANY pruned/out-of-range token refuses the batch."""
    if not isinstance(token_ids, (list, tuple)):
        raise VocabSubsetError("token_ids must be a list/tuple")
    if len(token_ids) > MAX_TOKENS_PER_CALL:
        raise VocabSubsetError("too many tokens in one call")
    return [plan.new_id(t) for t in token_ids]  # raises before returning


def unmap_tokens(plan: VocabSubsetPlan, new_ids) -> list[int]:
    if not isinstance(new_ids, (list, tuple)):
        raise VocabSubsetError("new_ids must be a list/tuple")
    if len(new_ids) > MAX_TOKENS_PER_CALL:
        raise VocabSubsetError("too many tokens in one call")
    return [plan.old_id(t) for t in new_ids]


def eval_coverage(plan: VocabSubsetPlan, counts) -> float:
    """Fraction of an eval count sample's mass the plan can represent."""
    vocab_size, total = _check_counts(counts, "counts")
    if vocab_size != plan.vocab_size:
        raise VocabSubsetError("counts vocab_size != plan vocab_size")
    return sum(counts[t] for t in plan.kept_ids) / total


def assert_eval_coverage(plan: VocabSubsetPlan, counts,
                         config: VocabSubsetConfig) -> float:
    """Domain-shift guard: refuse a plan whose live coverage decayed."""
    _require_enabled(config)
    cov = eval_coverage(plan, counts)
    if cov < config.min_eval_coverage:
        raise VocabSubsetError(
            f"eval coverage {cov:.6f} < floor {config.min_eval_coverage}; "
            "plan is stale for this text -- use full vocabulary")
    return cov


def extract_rows(rows, plan: VocabSubsetPlan) -> list[list]:
    """Verbatim kept rows (copies) of an embedding/lm_head-like matrix."""
    if not isinstance(rows, (list, tuple)) or len(rows) != plan.vocab_size:
        raise VocabSubsetError("rows must have exactly vocab_size rows")
    width = None
    for row in rows:
        if not isinstance(row, (list, tuple)) or not row:
            raise VocabSubsetError("rows must be non-empty sequences")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise VocabSubsetError("rows must be rectangular")
        for v in row:
            if isinstance(v, bool) or not isinstance(v, (int, float)) \
                    or not math.isfinite(v):
                raise VocabSubsetError("row entries must be finite numbers")
    return [list(rows[t]) for t in plan.kept_ids]


def subset_logits(full_logits, plan: VocabSubsetPlan) -> list[float]:
    """Logits of kept tokens, exact values, in kept-id order."""
    if not isinstance(full_logits, (list, tuple)) \
            or len(full_logits) != plan.vocab_size:
        raise VocabSubsetError("full_logits must have vocab_size entries")
    for v in full_logits:
        if isinstance(v, bool) or not isinstance(v, (int, float)) \
                or not math.isfinite(v):
            raise VocabSubsetError("logits must be finite numbers")
    return [float(full_logits[t]) for t in plan.kept_ids]


def full_argmax_is_kept(full_logits, plan: VocabSubsetPlan) -> bool:
    """Would greedy decoding pick the same token under the subset?"""
    sub = subset_logits(full_logits, plan)
    if not sub:
        return False
    full_best = max(range(plan.vocab_size), key=lambda t: full_logits[t])
    return plan.contains(full_best)


def storage_bytes(plan: VocabSubsetPlan, *, hidden_dim: int,
                  bytes_per_elem: int, matrices: int = 2) -> dict:
    """Byte accounting, mapping overhead (uint32/kept id) included.

    ``matrices=2`` counts embedding + untied lm_head; use 1 when tied.
    This is accounting at a caller-assumed element width, not a
    measurement of any real model.
    """
    for name, v in (("hidden_dim", hidden_dim),
                    ("bytes_per_elem", bytes_per_elem),
                    ("matrices", matrices)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise VocabSubsetError(f"{name} must be a positive int")
    row_bytes = hidden_dim * bytes_per_elem * matrices
    full = plan.vocab_size * row_bytes
    subset = plan.kept_count * row_bytes + plan.kept_count * 4
    return {
        "full_bytes": full,
        "subset_bytes_incl_mapping": subset,
        "saved_bytes": full - subset,
        "ratio": subset / full if full else 1.0,
        "mapping_bytes": plan.kept_count * 4,
    }
