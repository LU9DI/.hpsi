#!/usr/bin/env python3
"""Fail-closed verifier for the G9 evidence manifest.

`docs/gates/g9-evidence-manifest.json` binds each required G9 evidence
artifact to its exact path, size, and SHA-256. This tool refuses --
never repairs, never declares a GO -- when evidence is missing,
extra, duplicated, reordered, symlinked, resized, or hash-divergent,
and when the manifest or the pinned status record claims a final GO
or green CI. Updating evidence requires updating the manifest in the
same reviewed change; the manifest is an integrity pin, not a
signature, so the no-GO / CI-not-green expectations are also pinned
in code here and in `tools/g9_gate.py`. Stdlib only, no network.

Repo provenance (not invented backlog): generalizes the G9 package's
"Verifiable state snapshot" with "SHA-256 of decision inputs"
(`docs/decisions/2026-12-15-g9-decision-package-consolidated.md`)
and the ideas inventory's Feature 024 pattern (manifest regenerated
byte-identical, digests checked; `docs/ideas-inventory-2026-12-11.md`),
combined with the Gemini/GPT fail-closed gate direction of PR #123.
This is an evidence manifest, not the deferred format manifest v3.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs" / "gates" / "g9-evidence-manifest.json"

# Required evidence set: id -> (path, kind). Anything else fails.
REQUIRED = {
    "canonical-fixture-spec": (
        "specs/024-real-tensor-canonical-fixture/spec.md", "spec"),
    "ci-workflow-source": ("docs/ci/tests.yml", "workflow_source"),
    "decision-record": (
        "docs/decisions/2026-12-16-pr121-decisions.md",
        "decision_record"),
    "evidence-verifier": ("tools/g9_evidence.py", "verifier"),
    "g9-gate-verifier": ("tools/g9_gate.py", "verifier"),
    "g9-go-status": ("docs/gates/g9-go-status.json", "status"),
}
RECORD_PHRASES = ("g9 is reopened", "no final go",
                  "ci is still not green", "workflows permission")


class EvidenceError(ValueError):
    pass


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_status(root):
    try:
        data = json.loads(
            (root / REQUIRED["g9-go-status"][0]).read_text(
                encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EvidenceError(f"g9-go-status unreadable: {exc}")
    if not isinstance(data, dict) or data.get("final_go") is not False:
        raise EvidenceError("status final_go must be false (no GO)")
    g9 = data.get("g9") or {}
    if g9.get("status") != "reopened_not_approved" or \
            g9.get("approved") is not False or \
            g9.get("executed") is not False:
        raise EvidenceError("status G9 must stay reopened_not_approved")
    if (data.get("ci") or {}).get("status") != "not_green":
        raise EvidenceError("status CI must stay not_green (local != CI)")
    fixture = data.get("canonical_fixture") or {}
    if fixture.get("presence_verified") is not False or \
            fixture.get("synthetic_is_evidence") is not False:
        raise EvidenceError("fixture must not claim verified/synthetic "
                            "evidence")


def validate(manifest, root=ROOT):
    root = Path(root)
    if not isinstance(manifest, dict) or set(manifest) != {
            "schema", "gate", "final_go", "ci_status", "entries"}:
        raise EvidenceError("manifest: exact keys required")
    if manifest["schema"] != "hpsi-g9-evidence-manifest/1":
        raise EvidenceError("schema: unknown version")
    if manifest["gate"] != "G9":
        raise EvidenceError("gate: must be G9")
    if manifest["final_go"] is not False:
        raise EvidenceError("final_go: must be false; a manifest "
                            "cannot declare GO")
    if manifest["ci_status"] != "not_green":
        raise EvidenceError("ci_status: must be not_green until CI "
                            "actually runs green")
    entries = manifest["entries"]
    if not isinstance(entries, list):
        raise EvidenceError("entries: must be a list")
    ids = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {
                "id", "path", "kind", "size_bytes", "sha256"}:
            raise EvidenceError("entry: exact keys required")
        ids.append(entry["id"])
    if ids != sorted(REQUIRED):
        raise EvidenceError(
            "entries: must be exactly the required ids, sorted, "
            f"no missing/extra/duplicate; got {ids}")
    for entry in entries:
        path, kind = REQUIRED[entry["id"]]
        if entry["path"] != path or entry["kind"] != kind:
            raise EvidenceError(f"{entry['id']}: path/kind drift")
        if type(entry["size_bytes"]) is not int or \
                entry["size_bytes"] <= 0:
            raise EvidenceError(f"{entry['id']}: size_bytes must be "
                                "a positive int")
        if not isinstance(entry["sha256"], str) or not re.fullmatch(
                r"[0-9a-f]{64}", entry["sha256"]):
            raise EvidenceError(f"{entry['id']}: sha256 malformed")
        target = root / path
        cursor = root
        for part in Path(path).parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise EvidenceError(f"{entry['id']}: symlink refused")
        if not target.is_file():
            raise EvidenceError(f"{entry['id']}: evidence missing")
        if target.stat().st_size != entry["size_bytes"]:
            raise EvidenceError(f"{entry['id']}: size divergent "
                                "(tampered or stale manifest)")
        if _sha256(target) != entry["sha256"]:
            raise EvidenceError(f"{entry['id']}: sha256 divergent "
                                "(tampered or stale manifest)")
    _check_status(root)
    record = (root / REQUIRED["decision-record"][0]).read_text(
        encoding="utf-8")
    flat = " ".join(record.split()).lower()
    for phrase in RECORD_PHRASES:
        if phrase not in flat:
            raise EvidenceError(f"decision record missing: {phrase!r}")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(MANIFEST))
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(
            Path(args.manifest).read_text(encoding="utf-8"))
        validate(manifest, root=Path(args.root))
    except (EvidenceError, OSError, ValueError) as exc:
        print(f"g9_evidence: FAIL CLOSED: {exc}", file=sys.stderr)
        return 2
    print("g9_evidence: OK (all required evidence present and "
          "hash-pinned; final_go=false, CI not_green; no GO declared)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
