"""Opt-in speculative-tree attention plan + exact greedy tree verifier.

Standalone, stdlib only, shadow only: nothing imports this module by
default and importing it has no side effects.

Idea (SpecInfer / tree-attention style): instead of drafting one linear
chain of candidate tokens, draft a *tree* of candidates rooted at the
last accepted token.  One target forward over all tree nodes can verify
every root-to-leaf path at once, provided each node attends only to the
shared prefix and its own ancestors (never to siblings or other
branches).  This module builds that plan:

* ``position_ids`` -- root at ``prefix_len``, a node at depth ``d`` at
  ``prefix_len + d`` (siblings share a position, as they are alternative
  continuations of the same prefix).
* ``mask_bitmasks`` -- one Python-int bitmask per node over tree-node
  indices: bit ``j`` set iff ``j`` is the node itself or an ancestor.
  The shared prefix is *not* expanded into bits; every row additionally
  allows all ``prefix_len`` prefix positions (reported as a count).
* exact greedy verification -- given the target model's argmax token
  after each node, walk from the root always following the child whose
  token equals the target argmax; stop at the first node with no such
  child and emit that argmax as the correction/bonus token.  The emitted
  sequence is exactly the target's greedy continuation for those steps,
  by construction.  Greedy only: this makes no sampling-distribution
  claim (rejection sampling over a linear draft is a different slice).
* KV compaction bookkeeping -- only root + accepted path KV entries are
  retained; every other branch's KV is discarded.
* an analytic planner comparing, at equal verifier-node budget, a
  balanced ``b``-ary tree against a linear chain, so the crossover
  (tree wins when top-1 draft accuracy is low but top-``b`` coverage is
  high; chain wins when top-1 is already high) is explicit, not assumed.

Fail-closed: every entry point requires ``enabled=True`` exactly
(``1`` is rejected), validates types/bounds strictly, and raises
``SpeculativeTreeError`` without partial output on any violation.
No model, no download, no quality/PPL/latency claim.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

__all__ = [
    "SpeculativeTreeError",
    "TreePlan",
    "Verification",
    "build_tree_plan",
    "verify_greedy",
    "validate_entry",
    "expected_emitted",
    "balanced_node_count",
    "compare_tree_vs_chain",
    "MAX_NODES",
    "MAX_DEPTH",
    "MAX_BRANCHING",
]

MAX_NODES = 512
MAX_DEPTH = 32
MAX_BRANCHING = 16
MAX_TOKEN = 2**31 - 1
MAX_PREFIX_LEN = 1_000_000
KIND = "hpsi_speculative_tree_plan"


class SpeculativeTreeError(ValueError):
    """Raised on any opt-in or validation failure (fail-closed)."""


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise SpeculativeTreeError("opt-in required: enabled=True exactly")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_token(value: object, what: str) -> int:
    if not _is_int(value) or not 0 <= value <= MAX_TOKEN:
        raise SpeculativeTreeError(f"{what} must be an int in [0, 2^31)")
    return value


@dataclass(frozen=True)
class TreePlan:
    kind: str
    shadow: bool
    downloaded_bytes: int
    prefix_len: int
    tokens: tuple
    parents: tuple
    depths: tuple
    position_ids: tuple
    children: tuple  # tuple[tuple[int, ...], ...]
    mask_bitmasks: tuple  # tuple[int, ...] over tree-node indices
    prefix_allowed_per_row: int
    node_count: int
    max_depth: int
    mask_bytes_bitpacked: int
    mask_bytes_dense_bool: int
    checksum: str

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "shadow": self.shadow,
            "downloaded_bytes": self.downloaded_bytes,
            "prefix_len": self.prefix_len,
            "tokens": list(self.tokens),
            "parents": list(self.parents),
            "depths": list(self.depths),
            "position_ids": list(self.position_ids),
            "children": [list(c) for c in self.children],
            "mask_bitmasks": list(self.mask_bitmasks),
            "prefix_allowed_per_row": self.prefix_allowed_per_row,
            "node_count": self.node_count,
            "max_depth": self.max_depth,
            "mask_bytes_bitpacked": self.mask_bytes_bitpacked,
            "mask_bytes_dense_bool": self.mask_bytes_dense_bool,
            "checksum": self.checksum,
        }


@dataclass(frozen=True)
class Verification:
    kind: str
    shadow: bool
    downloaded_bytes: int
    accepted_node_ids: tuple  # excludes root
    accepted_tokens: tuple
    bonus_token: int
    emitted_tokens: tuple  # accepted_tokens + (bonus_token,)
    stopped_at_node: int
    retained_node_ids: tuple  # root + accepted path (KV to keep)
    discarded_node_count: int
    verifier_node_count: int  # nodes in the single verification pass


def _checksum(prefix_len, tokens, parents, mask_bitmasks) -> str:
    canon = repr((KIND, prefix_len, tuple(tokens), tuple(parents),
                  tuple(mask_bitmasks)))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def build_tree_plan(tokens, parents, *, prefix_len=0, enabled=False) -> TreePlan:
    """Build the tree-attention plan. Node 0 is the root (last accepted
    token); every other node's parent index must be strictly smaller, so
    the given order is a valid one-pass verification order and cycles
    are impossible by construction."""
    _require_enabled(enabled)
    if isinstance(tokens, (str, bytes)) or isinstance(parents, (str, bytes)):
        raise SpeculativeTreeError("tokens/parents must be sequences of ints")
    try:
        tokens = list(tokens)
        parents = list(parents)
    except TypeError as exc:
        raise SpeculativeTreeError("tokens/parents must be sequences") from exc
    n = len(tokens)
    if n == 0 or n > MAX_NODES:
        raise SpeculativeTreeError(f"node count must be in [1, {MAX_NODES}]")
    if len(parents) != n:
        raise SpeculativeTreeError("tokens/parents length mismatch")
    if not _is_int(prefix_len) or not 0 <= prefix_len <= MAX_PREFIX_LEN:
        raise SpeculativeTreeError("prefix_len out of bounds")
    tokens = [_check_token(t, f"tokens[{i}]") for i, t in enumerate(tokens)]
    if not _is_int(parents[0]) or parents[0] != -1:
        raise SpeculativeTreeError("parents[0] must be -1 (single root)")
    depths = [0] * n
    children = [[] for _ in range(n)]
    for i in range(1, n):
        p = parents[i]
        if not _is_int(p) or not 0 <= p < i:
            raise SpeculativeTreeError(
                f"parents[{i}] must be an int in [0, {i}) (parent before child)")
        depths[i] = depths[p] + 1
        if depths[i] > MAX_DEPTH:
            raise SpeculativeTreeError(f"depth exceeds {MAX_DEPTH}")
        children[p].append(i)
        if len(children[p]) > MAX_BRANCHING:
            raise SpeculativeTreeError(f"branching exceeds {MAX_BRANCHING}")
    for p in range(n):
        sibling_tokens = [tokens[c] for c in children[p]]
        if len(set(sibling_tokens)) != len(sibling_tokens):
            raise SpeculativeTreeError(
                f"duplicate sibling token under node {p} (ambiguous walk)")
    mask_bitmasks = []
    for i in range(n):
        bits = 0
        j = i
        while j != -1:
            bits |= 1 << j
            j = parents[j]
        mask_bitmasks.append(bits)
    row_bytes = (n + 7) // 8
    return TreePlan(
        kind=KIND,
        shadow=True,
        downloaded_bytes=0,
        prefix_len=prefix_len,
        tokens=tuple(tokens),
        parents=tuple(parents),
        depths=tuple(depths),
        position_ids=tuple(prefix_len + d for d in depths),
        children=tuple(tuple(c) for c in children),
        mask_bitmasks=tuple(mask_bitmasks),
        prefix_allowed_per_row=prefix_len,
        node_count=n,
        max_depth=max(depths),
        mask_bytes_bitpacked=n * row_bytes,
        mask_bytes_dense_bool=n * n,
        checksum=_checksum(prefix_len, tokens, parents, mask_bitmasks),
    )


def verify_greedy(plan, target_argmax, *, enabled=False) -> Verification:
    """Exact greedy walk. ``target_argmax[i]`` is the target model's
    argmax token *after* node ``i`` (for every node, as produced by the
    single tree-attention forward)."""
    _require_enabled(enabled)
    if not isinstance(plan, TreePlan):
        raise SpeculativeTreeError("plan must be a TreePlan")
    # Recompute and compare: a hand-forged/tampered plan is rejected.
    rebuilt = build_tree_plan(plan.tokens, plan.parents,
                              prefix_len=plan.prefix_len, enabled=True)
    if rebuilt != plan:
        raise SpeculativeTreeError("plan does not match recomputation")
    if isinstance(target_argmax, (str, bytes)):
        raise SpeculativeTreeError("target_argmax must be a sequence of ints")
    try:
        target_argmax = list(target_argmax)
    except TypeError as exc:
        raise SpeculativeTreeError("target_argmax must be a sequence") from exc
    if len(target_argmax) != plan.node_count:
        raise SpeculativeTreeError("target_argmax length must equal node_count")
    target_argmax = [_check_token(t, f"target_argmax[{i}]")
                     for i, t in enumerate(target_argmax)]
    accepted = []
    cur = 0
    while True:
        nxt = target_argmax[cur]
        match = None
        for c in plan.children[cur]:
            if plan.tokens[c] == nxt:
                match = c
                break
        if match is None:
            bonus = nxt
            break
        accepted.append(match)
        cur = match
    accepted_tokens = tuple(plan.tokens[i] for i in accepted)
    retained = (0,) + tuple(accepted)
    return Verification(
        kind="hpsi_speculative_tree_verification",
        shadow=True,
        downloaded_bytes=0,
        accepted_node_ids=tuple(accepted),
        accepted_tokens=accepted_tokens,
        bonus_token=bonus,
        emitted_tokens=accepted_tokens + (bonus,),
        stopped_at_node=cur,
        retained_node_ids=retained,
        discarded_node_count=plan.node_count - len(retained),
        verifier_node_count=plan.node_count,
    )


def validate_entry(entry, *, enabled=False) -> TreePlan:
    """Validate a serialized plan dict by full recomputation."""
    _require_enabled(enabled)
    if not isinstance(entry, dict):
        raise SpeculativeTreeError("entry must be a dict")
    if entry.get("kind") != KIND or entry.get("shadow") is not True:
        raise SpeculativeTreeError("entry kind/shadow mismatch")
    if entry.get("downloaded_bytes") != 0 or isinstance(
            entry.get("downloaded_bytes"), bool):
        raise SpeculativeTreeError("downloaded_bytes must be 0")
    try:
        plan = build_tree_plan(entry["tokens"], entry["parents"],
                               prefix_len=entry["prefix_len"], enabled=True)
    except KeyError as exc:
        raise SpeculativeTreeError(f"entry missing field {exc}") from exc
    if plan.to_dict() != entry:
        raise SpeculativeTreeError("entry does not match recomputation")
    return plan


def expected_emitted(depth, match_prob) -> float:
    """Analytic E[emitted] = 1 + sum_{i=1..depth} p^i (bonus always
    emitted; EOS handling is out of scope)."""
    if not _is_int(depth) or not 0 <= depth <= 100_000:
        raise SpeculativeTreeError("depth out of bounds")
    if isinstance(match_prob, bool) or not isinstance(
            match_prob, (int, float)) or not math.isfinite(match_prob) \
            or not 0.0 <= match_prob <= 1.0:
        raise SpeculativeTreeError("match_prob must be a finite number in [0, 1]")
    return 1.0 + sum(match_prob ** i for i in range(1, depth + 1))


def balanced_node_count(branching, depth) -> int:
    if not _is_int(branching) or not 1 <= branching <= MAX_BRANCHING:
        raise SpeculativeTreeError("branching out of bounds")
    if not _is_int(depth) or not 0 <= depth <= 100_000:
        raise SpeculativeTreeError("depth out of bounds")
    if branching == 1:
        return depth + 1
    # Iterative with an early cap: huge depths must not build huge ints.
    total, level = 0, 1
    for _ in range(depth + 1):
        total += level
        if total > 10**18:
            return total
        level *= branching
    return total


def compare_tree_vs_chain(node_budget, branching, top1_prob, coverage_prob,
                          *, enabled=False) -> dict:
    """Equal verifier-node budget: balanced tree vs linear chain.

    ``top1_prob`` = P(target argmax equals the draft's top-1 child);
    ``coverage_prob`` = P(target argmax is among the ``branching``
    children).  Coverage must be >= top1 (the top-1 child is one of the
    children); for ``branching == 1`` they must be equal.
    Draft-generation cost and mask/KV overhead are NOT modelled here --
    see the manifest's honest negatives.
    """
    _require_enabled(enabled)
    if not _is_int(node_budget) or not 2 <= node_budget <= 100_000:
        raise SpeculativeTreeError("node_budget out of bounds")
    if not _is_int(branching) or not 1 <= branching <= MAX_BRANCHING:
        raise SpeculativeTreeError("branching out of bounds")
    for name, p in (("top1_prob", top1_prob), ("coverage_prob", coverage_prob)):
        if isinstance(p, bool) or not isinstance(p, (int, float)) \
                or not math.isfinite(p) or not 0.0 <= p <= 1.0:
            raise SpeculativeTreeError(f"{name} must be finite in [0, 1]")
    if coverage_prob < top1_prob:
        raise SpeculativeTreeError("coverage_prob must be >= top1_prob")
    if branching == 1 and coverage_prob != top1_prob:
        raise SpeculativeTreeError("branching=1 requires coverage == top1")
    tree_depth = 0
    while tree_depth < MAX_DEPTH and \
            balanced_node_count(branching, tree_depth + 1) <= node_budget:
        tree_depth += 1
    tree_nodes = balanced_node_count(branching, tree_depth)
    chain_depth = node_budget - 1
    tree_expected = expected_emitted(tree_depth, coverage_prob)
    chain_expected = expected_emitted(chain_depth, top1_prob)
    row_bytes = (tree_nodes + 7) // 8
    return {
        "kind": "hpsi_speculative_tree_comparison",
        "shadow": True,
        "downloaded_bytes": 0,
        "node_budget": node_budget,
        "branching": branching,
        "tree_depth": tree_depth,
        "tree_nodes": tree_nodes,
        "chain_depth": chain_depth,
        "tree_expected_emitted": tree_expected,
        "chain_expected_emitted": chain_expected,
        "winner": "tree" if tree_expected > chain_expected else
                  ("chain" if chain_expected > tree_expected else "tie"),
        "tree_mask_bytes_bitpacked": tree_nodes * row_bytes,
        "tree_mask_bytes_dense_bool": tree_nodes * tree_nodes,
        "chain_explicit_mask_bytes": 0,
    }
