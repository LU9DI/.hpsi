"""Qwen2.5-7B shard-a-shard runner preflight: dry-run only, fail-closed.

This is the zero-cost gate *before* any real Qwen2.5-7B run (local or
Kaggle).  It validates a declared plan and nothing else:

- it never executes the model, never downloads weights
  (``downloaded_bytes`` is always 0), never creates an account, and
  never contracts paid compute -- a plan asking for any of those is
  BLOCKED, and even a ready plan authorizes dry-run only;
- a future download is not pre-approved here: the plan must already
  record source verification, a pinned revision, a SHA-256 per shard,
  safetensors-only format (no pickle), and a clean vulnerability scan,
  or the verdict is BLOCKED.  Those attestations still have to be
  checked against the official source before any download, which this
  runner does not perform;
- thresholds are pre-registered and cannot be relaxed below policy:
  honest compression >= 3.40x, PPL degradation <= +5%, plus declared
  RSS and latency budgets, with the shard-a-shard resident upper bound
  (largest shard + workspace, one shard open) inside the RSS budget;
- ``evidence_manifest/v1`` (PR #178) stays the hard gate for claims:
  without a held-out measurement manifest FINAL_GO is BLOCKED, and a
  ready preflight never approves FINAL_GO by itself.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from .evidence_manifest import evaluate_evidence_manifest, final_go_state
from .release_policy import (
    FINAL_GO_BLOCKED,
    MAX_MEASUREMENT_COST,
    MAX_PPL_DEGRADATION,
    MIN_COMPRESSION_RATIO,
)

SCHEMA = "qwen_runner_preflight/v1"
READY_DRY_RUN = "READY_DRY_RUN"
BLOCKED = "BLOCKED"
MODES = ("local", "kaggle")
MODEL_ID = "Qwen2.5-7B"
MODEL_LICENSE = "Apache-2.0"  # third-party weights, never relicensed

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_REVISION = re.compile(r"^[0-9a-f]{40}$")
_TOP_KEYS = {
    "schema", "mode", "execution", "model", "cost", "paid_compute",
    "requires_new_account", "requires_contract", "download", "shards",
    "max_open_shards", "resumable_checkpoint", "thresholds", "held_out",
    "evidence_manifest",
}


@dataclass(frozen=True)
class PreflightVerdict:
    state: str
    reasons: tuple[str, ...] = field(default_factory=tuple)
    restrictions: tuple[str, ...] = field(default_factory=tuple)
    shard_count: int = 0
    total_shard_bytes: int = 0
    largest_shard_bytes: int = 0
    peak_resident_upper_bound_bytes: int = 0
    downloaded_bytes: int = 0
    executed: bool = False
    execution_authorized: bool = False  # dry-run preflight only, ever
    evidence_state: str = BLOCKED
    final_go: str = FINAL_GO_BLOCKED

    @property
    def blocked(self) -> bool:
        return self.state == BLOCKED


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and math.isfinite(value)


def _is_positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def _nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def default_plan(mode: str = "local") -> dict:
    """Template with nothing verified yet: evaluates BLOCKED by design.

    No hashes, revision, or scan results are invented here; filling
    them in requires checking the official source first.
    """
    return {
        "schema": SCHEMA,
        "mode": mode,
        "execution": "dry_run",
        "model": {
            "id": MODEL_ID,
            "source": "",
            "revision": "",
            "license": MODEL_LICENSE,
            "format": "safetensors",
            "pickle_allowed": False,
            "source_verified": False,
            "vulnerability_scan": {"status": "", "scanner": "",
                                   "report_ref": ""},
        },
        "cost": 0,
        "paid_compute": False,
        "requires_new_account": False,
        "requires_contract": False,
        "download": {"allowed": False, "downloaded_bytes": 0},
        "shards": [],
        "max_open_shards": 1,
        "resumable_checkpoint": True,
        "thresholds": {
            "min_compression_ratio": MIN_COMPRESSION_RATIO,
            "max_ppl_degradation": MAX_PPL_DEGRADATION,
            "rss_budget_bytes": 0,
            "latency_budget_ms_per_token": 0,
            "workspace_bytes": 0,
        },
        "held_out": {"protocol_id": "", "disjoint_from_calibration": False,
                     "tokens": 0},
        "evidence_manifest": None,
    }


def evaluate_preflight(plan: object) -> PreflightVerdict:
    """Validate a preflight plan fail-closed; never executes anything."""
    if not isinstance(plan, dict) or not plan:
        return PreflightVerdict(BLOCKED, ("no preflight plan recorded",))
    reasons: list[str] = []
    restrictions: list[str] = [
        "dry-run/preflight only: no execution, no download, no account "
        "creation, no contracting is authorized by this verdict",
        "FINAL_GO requires a held-out evidence_manifest/v1 measurement "
        "and an explicit owner decision",
    ]

    unknown = sorted(set(plan) - _TOP_KEYS)
    if unknown:
        reasons.append(f"unknown plan keys rejected: {unknown}")
    if plan.get("schema") != SCHEMA:
        reasons.append(f"schema must be {SCHEMA!r}")
    mode = plan.get("mode")
    if mode not in MODES:
        reasons.append(f"mode must be one of {MODES}")
    elif mode == "kaggle":
        restrictions.append(
            "kaggle mode is a plan for a pre-existing free session only; "
            "this runner creates no account and contracts nothing")
    if plan.get("execution") != "dry_run":
        reasons.append("execution must be 'dry_run'; real execution is "
                       "not authorized by this runner")

    # --- zero cost / no account / no contract / no download ---
    cost = plan.get("cost")
    if not _is_number(cost) or cost > MAX_MEASUREMENT_COST:
        reasons.append("cost must be a finite number <= 0 (zero-cost gate)")
    if plan.get("paid_compute") is not False:
        reasons.append("paid_compute must be false")
    if plan.get("requires_new_account") is not False:
        reasons.append("requires_new_account must be false")
    if plan.get("requires_contract") is not False:
        reasons.append("requires_contract must be false")
    download = plan.get("download")
    if not isinstance(download, dict) \
            or download.get("allowed") is not False \
            or download.get("downloaded_bytes") != 0:
        reasons.append("download must be {allowed: false, downloaded_bytes: 0}")

    # --- model source / hash / vulnerability verification record ---
    model = plan.get("model")
    if not isinstance(model, dict):
        reasons.append("model record missing")
        model = {}
    if model.get("id") != MODEL_ID:
        reasons.append(f"model.id must be {MODEL_ID!r}")
    if model.get("license") != MODEL_LICENSE:
        reasons.append("model.license must record Apache-2.0 (not relicensed)")
    if not _nonempty_str(model.get("source")) \
            or model.get("source_verified") is not True:
        reasons.append("model source not verified against the official source")
    revision = model.get("revision")
    if not isinstance(revision, str) or not _REVISION.match(revision):
        reasons.append("model.revision must be a pinned 40-hex commit")
    if model.get("format") != "safetensors" \
            or model.get("pickle_allowed") is not False:
        reasons.append("weights must be safetensors-only, pickle forbidden")
    scan = model.get("vulnerability_scan")
    if not isinstance(scan, dict) or scan.get("status") != "clean" \
            or not _nonempty_str(scan.get("scanner")) \
            or not _nonempty_str(scan.get("report_ref")):
        reasons.append("vulnerability scan must be recorded clean with "
                       "scanner and report reference")

    # --- shard-a-shard layout ---
    shards = plan.get("shards")
    shard_count = total_bytes = largest = 0
    if not isinstance(shards, list) or not shards:
        reasons.append("shards must be a non-empty list")
    else:
        names: list[str] = []
        for shard in shards:
            if not isinstance(shard, dict):
                reasons.append("each shard must be an object")
                continue
            name = shard.get("name")
            if not _nonempty_str(name) \
                    or PurePosixPath(name).name != name \
                    or not name.endswith(".safetensors"):
                reasons.append(f"invalid shard name {name!r} "
                               "(basename *.safetensors only)")
            else:
                names.append(name)
            if not _is_positive_int(shard.get("bytes")):
                reasons.append(f"shard {name!r} bytes must be a positive int")
            else:
                total_bytes += shard["bytes"]
                largest = max(largest, shard["bytes"])
            sha = shard.get("sha256")
            if not isinstance(sha, str) or not _SHA256.match(sha):
                reasons.append(f"shard {name!r} sha256 missing or invalid")
        if len(names) != len(set(names)):
            reasons.append("shard names must be unique")
        shard_count = len(shards)
    if type(plan.get("max_open_shards")) is not int \
            or plan.get("max_open_shards") != 1:
        reasons.append("max_open_shards must be 1 (shard-a-shard residency)")
    if plan.get("resumable_checkpoint") is not True:
        reasons.append("resumable_checkpoint must be true")

    # --- pre-registered thresholds: compression, PPL, RSS, latency ---
    thresholds = plan.get("thresholds")
    if not isinstance(thresholds, dict):
        reasons.append("thresholds record missing")
        thresholds = {}
    min_ratio = thresholds.get("min_compression_ratio")
    if not _is_number(min_ratio) or min_ratio < MIN_COMPRESSION_RATIO:
        reasons.append(f"min_compression_ratio must be >= "
                       f"{MIN_COMPRESSION_RATIO:.2f}x (never relaxed)")
    max_ppl = thresholds.get("max_ppl_degradation")
    if not _is_number(max_ppl) or max_ppl > MAX_PPL_DEGRADATION \
            or max_ppl < 0:
        reasons.append(f"max_ppl_degradation must be within "
                       f"[0, +{MAX_PPL_DEGRADATION:.0%}] (never relaxed)")
    rss_budget = thresholds.get("rss_budget_bytes")
    if not _is_positive_int(rss_budget):
        reasons.append("rss_budget_bytes must be a positive int")
        rss_budget = 0
    latency = thresholds.get("latency_budget_ms_per_token")
    if not _is_number(latency) or latency <= 0:
        reasons.append("latency_budget_ms_per_token must be positive")
    workspace = thresholds.get("workspace_bytes")
    if type(workspace) is not int or workspace < 0:
        reasons.append("workspace_bytes must be a non-negative int")
        workspace = 0
    peak = largest + workspace if largest else 0
    if peak and rss_budget and peak > rss_budget:
        reasons.append(
            f"resident upper bound {peak} B (largest shard + workspace) "
            f"exceeds RSS budget {rss_budget} B")

    # --- held-out protocol declared before any measurement ---
    held_out = plan.get("held_out")
    if not isinstance(held_out, dict) \
            or not _nonempty_str(held_out.get("protocol_id")) \
            or held_out.get("disjoint_from_calibration") is not True \
            or not _is_positive_int(held_out.get("tokens")):
        reasons.append("held_out protocol_id, disjoint_from_calibration=true "
                       "and positive tokens are required")

    # --- evidence_manifest/v1 porteira (PR #178) ---
    manifest = plan.get("evidence_manifest")
    evidence = evaluate_evidence_manifest(manifest)
    final_go = final_go_state(manifest)
    if manifest is None:
        restrictions.append(
            "no held-out measurement yet: evidence BLOCKED, FINAL_GO BLOCKED")

    state = BLOCKED if reasons else READY_DRY_RUN
    return PreflightVerdict(
        state=state,
        reasons=tuple(dict.fromkeys(reasons)),
        restrictions=tuple(dict.fromkeys(restrictions)),
        shard_count=shard_count,
        total_shard_bytes=total_bytes,
        largest_shard_bytes=largest,
        peak_resident_upper_bound_bytes=peak,
        evidence_state=evidence.state,
        final_go=final_go,
    )
