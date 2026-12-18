"""Fail-closed release policy: dual-license scope and FINAL_GO gate.

This module records policy, it does not grant any license and it never
approves FINAL_GO by itself.  A measurement that meets every threshold
only becomes *eligible for an owner decision*; without a complete,
finite measurement the verdict stays BLOCKED.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# --- Licensing scope (own code only) ---------------------------------------
# Intended model for code authored by this project: dual licensing --
# a restrictive public license plus a paid commercial license.  No final
# LICENSE notice records the dual model; final public text pending
# legal validation, no broader rights granted until then.
DUAL_LICENSE_OWN_CODE_ONLY = True
PUBLIC_LICENSE_RESTRICTIVE = True
COMMERCIAL_LICENSE_PAID = True
FINAL_LICENSE_ADOPTED = False  # LICENSE notice present; final text pending legal validation
LICENSE_NOTICE_PRESENT = True
# Third-party material is never relicensed by this project.  In
# particular Qwen2.5-7B weights stay under Apache-2.0 and every
# dependency stays under its own license, with notices preserved.
THIRD_PARTY_RELICENSED = False
QWEN25_7B_WEIGHTS_LICENSE = "Apache-2.0"

# External code contributions are closed: only bug reports and ideas
# are accepted, so no outside code enters the dual-license pool.
EXTERNAL_CODE_CONTRIBUTIONS_OPEN = False
ACCEPTED_EXTERNAL_INPUT = ("bug_report", "idea")

# --- FINAL_GO thresholds (pre-registered, do not relax post hoc) ----------
MIN_COMPRESSION_RATIO = 3.40          # honest whole-model, incl. overhead
MAX_PPL_DEGRADATION = 0.05            # +5% perplexity vs. reference
MAX_MEASUREMENT_COST = 0.0            # zero paid compute / zero spend

FINAL_GO_BLOCKED = "BLOCKED"
FINAL_GO_ELIGIBLE = "ELIGIBLE_FOR_OWNER_DECISION"  # never auto-approved


@dataclass(frozen=True)
class Measurement:
    """One complete, reproducible gate measurement."""

    compression_ratio: float
    ppl_degradation: float  # relative, e.g. 0.05 == +5%
    cost: float = 0.0
    reproducible: bool = False
    honest_accounting: bool = False  # overhead/provenance bytes included
    hidden_dense_reconstruction: bool = True


@dataclass(frozen=True)
class Verdict:
    state: str
    reasons: tuple[str, ...] = field(default_factory=tuple)

    @property
    def blocked(self) -> bool:
        return self.state == FINAL_GO_BLOCKED


def evaluate_final_go(measurement: Measurement | None) -> Verdict:
    """Return BLOCKED unless a complete measurement passes every gate.

    Passing yields ELIGIBLE_FOR_OWNER_DECISION only: FINAL_GO itself
    still requires an explicit owner decision recorded separately.
    """
    if measurement is None:
        return Verdict(FINAL_GO_BLOCKED, ("no measurement recorded",))
    reasons: list[str] = []
    for name, value in (
        ("compression_ratio", measurement.compression_ratio),
        ("ppl_degradation", measurement.ppl_degradation),
        ("cost", measurement.cost),
    ):
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            reasons.append(f"{name} is not a finite number")
    if reasons:
        return Verdict(FINAL_GO_BLOCKED, tuple(reasons))
    if measurement.compression_ratio < MIN_COMPRESSION_RATIO:
        reasons.append(
            f"compression {measurement.compression_ratio:.4f}x "
            f"< {MIN_COMPRESSION_RATIO:.2f}x"
        )
    if measurement.ppl_degradation > MAX_PPL_DEGRADATION:
        reasons.append(
            f"PPL degradation {measurement.ppl_degradation:+.4%} "
            f"> +{MAX_PPL_DEGRADATION:.0%}"
        )
    if measurement.cost > MAX_MEASUREMENT_COST:
        reasons.append(f"cost {measurement.cost} > zero-cost limit")
    if not measurement.reproducible:
        reasons.append("measurement is not reproducible")
    if not measurement.honest_accounting:
        reasons.append("compression accounting is not honest/complete")
    if measurement.hidden_dense_reconstruction:
        reasons.append("hidden dense reconstruction on the primary path")
    if reasons:
        return Verdict(FINAL_GO_BLOCKED, tuple(reasons))
    return Verdict(FINAL_GO_ELIGIBLE, ("all thresholds met; owner decision still required",))


# --- Kill criteria ----------------------------------------------------------
# Any one trigger kills the FINAL_GO/release claim for this line of work
# (stop, pivot, or restart under a new pre-registration).  Thresholds are
# never relaxed after seeing results to escape a trigger.
KILL_CRITERIA = (
    "held-out measurement misses compression >= 3.40x at PPL <= +5% "
    "under the pre-registered protocol",
    "meeting the thresholds requires paid compute or any spend > 0",
    "legal validation rejects the dual-license model or third-party "
    "rights (e.g. Qwen2.5-7B Apache-2.0 weights, dependencies) cannot "
    "be kept cleanly separate from own code",
    "external code of unknown provenance enters the codebase, "
    "contaminating the dual-license pool",
    "the result is not reproducible, uses dishonest byte accounting, "
    "or hides dense reconstruction on the primary path",
)


def kill_criteria_triggered(
    measurement: Measurement | None,
    *,
    legal_validation_failed: bool = False,
    provenance_contaminated: bool = False,
) -> tuple[str, ...]:
    """Return the kill criteria triggered by the given evidence."""
    triggered: list[str] = []
    if measurement is not None:
        verdict = evaluate_final_go(measurement)
        if verdict.blocked:
            triggered.append(KILL_CRITERIA[0])
        if isinstance(measurement.cost, (int, float)) and measurement.cost > 0:
            triggered.append(KILL_CRITERIA[1])
        if (
            not measurement.reproducible
            or not measurement.honest_accounting
            or measurement.hidden_dense_reconstruction
        ):
            triggered.append(KILL_CRITERIA[4])
    if legal_validation_failed:
        triggered.append(KILL_CRITERIA[2])
    if provenance_contaminated:
        triggered.append(KILL_CRITERIA[3])
    return tuple(dict.fromkeys(triggered))
