"""Evidence manifest v1 validator (opt-in, stdlib only).

Recent slices (#169 gate/up fusion, #170 shard encode) each invented an
ad-hoc JSON shape in benchmarks/results/, so no machine check could tell a
complete, honest evidence record from one missing its gate, hashes, or
download disclosure. This module defines one fail-closed schema,
``hpsi-evidence-manifest/1``, for new evidence files. Legacy result files
are untouched and are *not* retroactively claimed valid: they fail v1
validation (missing ``schema``) until deliberately migrated.

Invariants enforced (all fail-closed, every violation reported):
- exact schema tag; no unknown top-level keys (typos cannot hide fields);
- ``slice`` non-empty string; ``verdict`` in {PASSOU, FALHOU};
- ``final_go`` must be ``BLOCKED`` and ``g9`` must be stated explicitly --
  a manifest can never smuggle a GO claim past the owner gates;
- ``synthetic_only`` is a real bool; ``downloaded_bytes`` a non-negative
  int (bool rejected); synthetic evidence must report 0 downloaded bytes;
- ``gate`` non-empty dict of str->finite-number/str/bool thresholds, and a
  PASSOU verdict requires it (no pass without a pre-declared gate);
- ``metrics`` non-empty dict of finite numbers (NaN/inf/bool rejected);
- ``sha256`` non-empty dict of 64-char lowercase hex digests;
- JSON loading rejects NaN/Infinity constants and duplicate keys.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

SCHEMA = "hpsi-evidence-manifest/1"
_REQUIRED = {
    "schema", "slice", "verdict", "final_go", "g9", "synthetic_only",
    "downloaded_bytes", "gate", "metrics", "sha256",
}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate_manifest(m: Any) -> list[str]:
    """Return all schema violations; empty list means valid."""
    if not isinstance(m, dict):
        return ["manifest must be a JSON object"]
    errors: list[str] = []
    for k in sorted(_REQUIRED - m.keys()):
        errors.append(f"missing required field: {k}")
    for k in sorted(m.keys() - _REQUIRED):
        errors.append(f"unknown field: {k}")
    if m.get("schema") != SCHEMA:
        errors.append(f"schema must be {SCHEMA!r}")
    if not (isinstance(m.get("slice"), str) and m["slice"].strip()):
        errors.append("slice must be a non-empty string")
    if m.get("verdict") not in ("PASSOU", "FALHOU"):
        errors.append("verdict must be PASSOU or FALHOU")
    if m.get("final_go") != "BLOCKED":
        errors.append("final_go must be BLOCKED (owner gate, no GO claim)")
    if not (isinstance(m.get("g9"), str) and m["g9"].strip()):
        errors.append("g9 must be stated explicitly as a non-empty string")
    synth = m.get("synthetic_only")
    if not isinstance(synth, bool):
        errors.append("synthetic_only must be a bool")
    dl = m.get("downloaded_bytes")
    if not (isinstance(dl, int) and not isinstance(dl, bool) and dl >= 0):
        errors.append("downloaded_bytes must be a non-negative int")
    elif synth is True and dl != 0:
        errors.append("synthetic_only evidence must report downloaded_bytes=0")
    gate = m.get("gate")
    if not (isinstance(gate, dict) and gate):
        errors.append("gate must be a non-empty object (pre-declared thresholds)")
    else:
        for k, v in gate.items():
            if not (_is_number(v) or isinstance(v, (str, bool))):
                errors.append(f"gate.{k} must be a finite number, string, or bool")
    metrics = m.get("metrics")
    if not (isinstance(metrics, dict) and metrics):
        errors.append("metrics must be a non-empty object")
    else:
        for k, v in metrics.items():
            if not _is_number(v):
                errors.append(f"metrics.{k} must be a finite number")
    hashes = m.get("sha256")
    if not (isinstance(hashes, dict) and hashes):
        errors.append("sha256 must be a non-empty object")
    else:
        for k, v in hashes.items():
            if not (isinstance(v, str) and _HEX64.match(v)):
                errors.append(f"sha256.{k} must be 64 lowercase hex chars")
    return errors


def assert_valid(m: Any) -> dict:
    errors = validate_manifest(m)
    if errors:
        raise ValueError("invalid evidence manifest: " + "; ".join(errors))
    return m


def _no_dupes(pairs: list[tuple[str, Any]]) -> dict:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"duplicate key in manifest JSON: {k}")
        obj[k] = v
    return obj


def load_and_validate(path: str | Path) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    data = json.loads(
        text,
        object_pairs_hook=_no_dupes,
        parse_constant=lambda c: (_ for _ in ()).throw(
            ValueError(f"non-finite constant in manifest JSON: {c}")),
    )
    return assert_valid(data)
