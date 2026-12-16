#!/usr/bin/env python3
"""Fail-closed validator for the machine-readable G9/GO status.

`docs/gates/g9-go-status.json` is the single machine-readable record
of: G9 reopened and not approved/executed, no final GO, CI not green
(0 checks; Workflows permission missing), and the canonical fixture
identity pinned by spec 024. This tool only *refuses* drift: it never
declares a GO, never downloads a fixture, and treats any malformed,
unknown, or internally inconsistent affirmative claim as an error.

A future final GO requires a new owner decision record plus CI green;
flipping `final_go` (or G9/CI status) in the JSON alone fails here,
because the pinned expectations below must be changed deliberately in
the same reviewed change as that record. Stdlib only, no network.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "docs" / "gates" / "g9-go-status.json"

# Canonical fixture identity, pinned from spec 024 (provenance there).
FIXTURE = {
    "model": "EleutherAI/pythia-70m-deduped",
    "revision": "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c",
    "file": "model.safetensors",
    "size_bytes": 166029852,
    "sha256": ("3da388330e4549156d76b58d6d268c63cd005e"
               "9336b4f4d2d378421e7b7a33fd"),
    "license": "Apache-2.0",
    "provenance": "specs/024-real-tensor-canonical-fixture/spec.md",
    "in_git": False,
    "presence_verified": False,
    "synthetic_is_evidence": False,
}
RECORD_PHRASES = ("r-2 is closed", "od-01 is ratified",
                  "g9 is reopened", "no final go",
                  "ci is still not green", "workflows permission")


class GateError(ValueError):
    pass


def _exact(obj, keys, where):
    if not isinstance(obj, dict) or set(obj) != set(keys):
        raise GateError(f"{where}: keys must be exactly {sorted(keys)}")


def _bool(obj, key, where):
    if not isinstance(obj[key], bool):
        raise GateError(f"{where}.{key}: must be a boolean")


def validate(data, root=ROOT):
    _exact(data, ("schema", "g9", "final_go", "ci",
                  "canonical_fixture"), "status")
    if data["schema"] != "hpsi-g9-go-status/1":
        raise GateError("schema: unknown version")
    if data["final_go"] is not False:
        raise GateError("final_go: must be false until an owner "
                        "decision record + CI green change this pin")
    g9 = data["g9"]
    _exact(g9, ("status", "approved", "executed", "decision_record"),
           "g9")
    if g9["status"] != "reopened_not_approved":
        raise GateError("g9.status: must be reopened_not_approved")
    for key in ("approved", "executed"):
        _bool(g9, key, "g9")
        if g9[key] is not False:
            raise GateError(f"g9.{key}: must be false")
    record = root / g9["decision_record"]
    if g9["decision_record"] != ("docs/decisions/"
                                 "2026-12-16-pr121-decisions.md"):
        raise GateError("g9.decision_record: unexpected record")
    if not record.is_file() or not record.stat().st_size:
        raise GateError("g9.decision_record: missing/empty")
    flat = " ".join(record.read_text(encoding="utf-8").split()).lower()
    for phrase in RECORD_PHRASES:
        if phrase not in flat:
            raise GateError(f"decision record missing: {phrase!r}")
    ci = data["ci"]
    _exact(ci, ("status", "check_runs_on_pr120_head",
                "statuses_on_pr120_head", "blocker",
                "workflow_source", "workflow_installed_path"), "ci")
    if ci["status"] != "not_green":
        raise GateError("ci.status: must be not_green (local != CI)")
    if type(ci["check_runs_on_pr120_head"]) is not int or \
            ci["check_runs_on_pr120_head"] != 2:
        raise GateError("ci.check_runs_on_pr120_head: must be int 2 "
                        "(2 unittest success on PR #120 head f1984f6)")
    if type(ci["statuses_on_pr120_head"]) is not int or \
            ci["statuses_on_pr120_head"] != 0:
        raise GateError("ci.statuses_on_pr120_head: must be int 0")
    if ci["blocker"] != "workflows_permission_missing":
        raise GateError("ci.blocker: unexpected blocker")
    if ci["workflow_source"] != "docs/ci/tests.yml" or \
            not (root / ci["workflow_source"]).is_file():
        raise GateError("ci.workflow_source: missing workflow source")
    if ci["workflow_installed_path"] != ".github/workflows/tests.yml":
        raise GateError("ci.workflow_installed_path: workflow installed "
                        "by owner on experiment/alloc81-83; path pinned")
    fixture = data["canonical_fixture"]
    _exact(fixture, tuple(FIXTURE), "canonical_fixture")
    if fixture != FIXTURE:
        raise GateError("canonical_fixture: drift from spec 024 pin")
    if not re.fullmatch(r"[0-9a-f]{64}", fixture["sha256"]):
        raise GateError("canonical_fixture.sha256: malformed")
    provenance = root / fixture["provenance"]
    if not provenance.is_file() or not provenance.stat().st_size:
        raise GateError("canonical_fixture.provenance: missing/empty")
    return data


def check_fixture_file(path):
    """Verify a local file is the canonical fixture; never download."""
    path = Path(path)
    if not path.is_file():
        raise GateError(f"fixture file missing: {path}")
    if path.stat().st_size != FIXTURE["size_bytes"]:
        raise GateError("fixture size mismatch: refusing before hash")
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != FIXTURE["sha256"]:
        raise GateError("fixture sha256 mismatch: refusing")
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", default=str(STATUS))
    parser.add_argument("--check-fixture-file", metavar="PATH",
                        help="verify a local canonical fixture file "
                             "(size + SHA-256); never downloads")
    args = parser.parse_args(argv)
    try:
        data = json.loads(Path(args.status).read_text(encoding="utf-8"))
        validate(data)
        if args.check_fixture_file:
            check_fixture_file(args.check_fixture_file)
    except (GateError, OSError, ValueError) as exc:
        print(f"g9_gate: FAIL CLOSED: {exc}", file=sys.stderr)
        return 2
    print("g9_gate: OK (G9 reopened_not_approved, final_go=false, "
          "CI not_green, fixture pin matches spec 024)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
