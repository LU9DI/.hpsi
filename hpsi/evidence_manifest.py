"""evidence_manifest/v1: hard gate between measurement and any claim.

Adopted review rule: no evidence manifest, no claim.  A manifest is
validated fail-closed; anything missing, mistyped, or inconsistent is
BLOCKED.  Outcomes are kept strictly separate:

- ``PASS``                    thresholds met, no restrictions;
- ``PASS_WITH_RESTRICTIONS``  thresholds met, restrictions recorded
                              (e.g. legal validation still pending);
- ``BLOCKED``                 no/invalid measurement, missed
                              threshold, or a hard rule violated.

None of these is FINAL_GO: even PASS only feeds the owner decision in
``hpsi.release_policy``.  Without a measurement FINAL_GO stays blocked.

Licensing rule: the dual license (restrictive public + paid
commercial, own code only) must be *specified* -- recorded in the
manifest with a reference -- before any public artifact.  A public
artifact without a specified license is BLOCKED.  Specifying is not
granting: the final LICENSE text still waits for legal validation,
which until complete is recorded as a restriction, never silently
dropped.  Third-party weights (Qwen2.5-7B, Apache-2.0) and
dependencies are never relicensed.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .release_policy import (
    FINAL_GO_BLOCKED,
    FINAL_GO_ELIGIBLE,
    MAX_MEASUREMENT_COST,
    MAX_PPL_DEGRADATION,
    MIN_COMPRESSION_RATIO,
)

SCHEMA = "evidence_manifest/v1"

PASS = "PASS"
PASS_WITH_RESTRICTIONS = "PASS_WITH_RESTRICTIONS"
BLOCKED = "BLOCKED"

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ManifestVerdict:
    state: str
    reasons: tuple[str, ...] = field(default_factory=tuple)
    restrictions: tuple[str, ...] = field(default_factory=tuple)

    @property
    def blocked(self) -> bool:
        return self.state == BLOCKED

    @property
    def final_go_approved(self) -> bool:
        # A manifest verdict never approves FINAL_GO by itself.
        return False


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and math.isfinite(value)


def evaluate_evidence_manifest(manifest: object) -> ManifestVerdict:
    """Validate an evidence_manifest/v1 mapping, fail-closed."""
    if not isinstance(manifest, dict) or not manifest:
        return ManifestVerdict(BLOCKED, ("no evidence manifest recorded",))
    reasons: list[str] = []
    restrictions: list[str] = []

    if manifest.get("schema") != SCHEMA:
        reasons.append(f"schema must be {SCHEMA!r}")

    # --- measurement (absent measurement == blocked, never inferred) ---
    compression = manifest.get("compression_ratio")
    ppl = manifest.get("ppl_degradation")
    cost = manifest.get("cost")
    for name, value in (("compression_ratio", compression),
                        ("ppl_degradation", ppl), ("cost", cost)):
        if not _is_number(value):
            reasons.append(f"{name} missing or not a finite number")
    if _is_number(compression) and compression < MIN_COMPRESSION_RATIO:
        reasons.append(f"compression {compression:.4f}x < {MIN_COMPRESSION_RATIO:.2f}x")
    if _is_number(ppl) and ppl > MAX_PPL_DEGRADATION:
        reasons.append(f"PPL degradation {ppl:+.4%} > +{MAX_PPL_DEGRADATION:.0%}")
    if _is_number(cost) and cost > MAX_MEASUREMENT_COST:
        reasons.append(f"cost {cost} > zero-cost limit")
    if manifest.get("held_out") is not True:
        reasons.append("measurement is not held-out")
    if manifest.get("reproducible") is not True:
        reasons.append("measurement is not reproducible")
    if manifest.get("honest_accounting") is not True:
        reasons.append("compression accounting is not honest/complete")
    if manifest.get("hidden_dense_reconstruction") is not False:
        reasons.append("hidden dense reconstruction not ruled out")
    if not isinstance(manifest.get("protocol_id"), str) \
            or not manifest["protocol_id"].strip():
        reasons.append("protocol_id missing (pre-registration reference required)")
    sha = manifest.get("artifact_sha256")
    if not isinstance(sha, str) or not _SHA256.match(sha):
        reasons.append("artifact_sha256 missing or not a SHA-256 hex digest")

    # --- model / third-party license separation ---
    model = manifest.get("model")
    if not isinstance(model, dict) or not str(model.get("id", "")).strip():
        reasons.append("model.id missing")
    elif model.get("license") != "Apache-2.0":
        # The gated model line is Qwen2.5-7B (Apache-2.0); any other
        # claim must be re-registered, not silently substituted.
        reasons.append("model.license must record Apache-2.0 (not relicensed)")

    # --- dual license specified before any public artifact ---
    license_spec = manifest.get("license_spec")
    specified = isinstance(license_spec, dict) \
        and license_spec.get("dual_license_specified") is True \
        and bool(str(license_spec.get("spec_ref", "")).strip())
    public = manifest.get("public_artifact") is True
    if public and not specified:
        reasons.append(
            "public artifact without specified dual license "
            "(restrictive public + paid commercial, own code only)"
        )
    elif not specified:
        restrictions.append("dual license not yet specified; artifact must stay private")
    if isinstance(license_spec, dict) \
            and license_spec.get("legal_validation_complete") is not True:
        restrictions.append("final LICENSE pending legal validation; no rights granted yet")

    declared = manifest.get("restrictions", [])
    if declared is None:
        declared = []
    if not isinstance(declared, list) \
            or not all(isinstance(r, str) and r.strip() for r in declared):
        reasons.append("restrictions must be a list of non-empty strings")
    else:
        restrictions.extend(declared)

    if reasons:
        return ManifestVerdict(BLOCKED, tuple(reasons), tuple(restrictions))
    if restrictions:
        return ManifestVerdict(
            PASS_WITH_RESTRICTIONS,
            ("thresholds met with restrictions; FINAL_GO still requires owner decision",),
            tuple(dict.fromkeys(restrictions)),
        )
    return ManifestVerdict(
        PASS,
        ("thresholds met, no restrictions; FINAL_GO still requires owner decision",),
    )


def final_go_state(manifest: object) -> str:
    """FINAL_GO from a manifest: BLOCKED without a passing measurement.

    PASS and PASS_WITH_RESTRICTIONS only make FINAL_GO eligible for an
    explicit owner decision; they never approve it.
    """
    verdict = evaluate_evidence_manifest(manifest)
    if verdict.blocked:
        return FINAL_GO_BLOCKED
    return FINAL_GO_ELIGIBLE
