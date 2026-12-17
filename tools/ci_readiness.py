#!/usr/bin/env python3
"""Fail-closed CI-installation readiness verifier (never CI green).

The central G9 blocker is CI: 0 check runs because the automation
GitHub App lacks the Workflows permission, so `.github/workflows/`
cannot be pushed; the reviewed workflow source lives at
`docs/ci/tests.yml` for a one-step manual install by the owner
(`docs/ci/README.md`). This tool makes that unblock step verifiable
and drift-proof, without declaring anything green:

- the workflow source must match its pinned size/SHA-256 and its
  exact reviewed lines (pinned actions, Python 3.12, numpy+cryptography pins, the
  single exact test command); extra steps, secrets, write
  permissions, `pull_request_target`, unpinned actions, or
  `continue-on-error` are refused;
- if `.github/workflows/tests.yml` exists it must be byte-identical
  to the source (a pasted copy that drifted is refused);
- `docs/gates/g9-go-status.json`, `docs/gates/ci-readiness.json`,
  and the filesystem must agree: installed file present while the
  records still say not-installed (or vice versa) is drift and is
  refused, so the records can only move together in one reviewed
  change;
- the only states are NOT-INSTALLED and READY-LOCAL. READY-LOCAL
  means the installed bytes are the reviewed bytes; it is not CI
  green, which only a passing GitHub check can establish, and it
  is not a G9 GO.

Repo provenance (not invented backlog): the ideas inventory lists
"CI/Workflows (permissao)" among the owner decisions/blockers
(`docs/ideas-inventory-2026-12-11.md`), `docs/ci/README.md` defines
the manual install, and PRs #123/#124 pin the CI-not-green status
and workflow-source digest this tool cross-checks. Stdlib only,
no network, never repairs anything.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "docs/ci/tests.yml"
INSTALLED = ".github/workflows/tests.yml"
STATUS = "docs/gates/g9-go-status.json"
RECORD = "docs/gates/ci-readiness.json"
# Pin from docs/gates/g9-evidence-manifest.json (ci-workflow-source).
SOURCE_SIZE = 351
SOURCE_SHA256 = (
    "6d184c5645ebd5c9c2c0e0ffab58c3a308ab6096892ffa7e89f60c404abdc2ee")
REQUIRED_LINES = (
    "name: tests",
    "on: [push, pull_request]",
    "jobs:",
    "  unittest:",
    "    runs-on: ubuntu-latest",
    "    timeout-minutes: 60",
    "    steps:",
    "      - uses: actions/checkout@v4",
    "      - uses: actions/setup-python@v5",
    "        with:",
    '          python-version: "3.12"',
    '      - run: pip install "numpy>=1.26,<3" "cryptography>=51,<52"',
    "      - run: python -m unittest discover -s tests",
)
FORBIDDEN = (
    "secrets.", "permissions:", "write", "curl", "wget", "sudo",
    "pull_request_target", "@main", "@master", "continue-on-error",
    "workflow_dispatch", "schedule:",
)
STATES = ("NOT-INSTALLED", "READY-LOCAL")


class ReadinessError(ValueError):
    pass


def _read_exact(root, rel):
    path = root / rel
    if path.is_symlink() or not path.is_file():
        raise ReadinessError(f"missing or symlinked: {rel}")
    return path.read_bytes()


def _check_workflow_bytes(data, rel):
    if len(data) != SOURCE_SIZE:
        raise ReadinessError(f"{rel}: size {len(data)} != {SOURCE_SIZE}")
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ReadinessError(f"{rel}: sha256 diverges from pin")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ReadinessError(f"{rel}: not utf-8") from exc
    if tuple(text.splitlines()) != REQUIRED_LINES:
        raise ReadinessError(f"{rel}: lines diverge from reviewed set")
    lowered = text.lower()
    for token in FORBIDDEN:
        if token in lowered:
            raise ReadinessError(f"{rel}: forbidden token {token!r}")


def _load_json(root, rel):
    try:
        data = json.loads(_read_exact(root, rel).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReadinessError(f"{rel}: invalid json") from exc
    if not isinstance(data, dict):
        raise ReadinessError(f"{rel}: top level must be an object")
    return data


def validate(root=ROOT):
    """Return readiness dict; raise ReadinessError on any drift."""
    root = Path(root)
    _check_workflow_bytes(_read_exact(root, SOURCE), SOURCE)

    installed_path = root / INSTALLED
    installed = installed_path.exists() or installed_path.is_symlink()
    if installed:
        _check_workflow_bytes(_read_exact(root, INSTALLED), INSTALLED)
    state = "READY-LOCAL" if installed else "NOT-INSTALLED"

    status = _load_json(root, STATUS)
    if status.get("final_go") is not False:
        raise ReadinessError("status: final_go must stay false here")
    ci = status.get("ci")
    if not isinstance(ci, dict):
        raise ReadinessError("status: ci block missing")
    if ci.get("status") != "not_green":
        raise ReadinessError("status: ci.status must stay not_green "
                             "until a GitHub check passes")
    if ci.get("blocker") != "workflows_permission_missing":
        raise ReadinessError("status: ci.blocker diverges")
    if ci.get("workflow_source") != SOURCE:
        raise ReadinessError("status: ci.workflow_source diverges")
    expected_installed = INSTALLED if installed else None
    if ci.get("workflow_installed_path") != expected_installed:
        raise ReadinessError(
            "drift: status workflow_installed_path="
            f"{ci.get('workflow_installed_path')!r} but installed "
            f"file {'present' if installed else 'absent'}; update "
            "status, readiness record, and workflow together")

    record = _load_json(root, RECORD)
    expected_record = {
        "schema": "hpsi-ci-readiness/1",
        "state": state,
        "ci_green": False,
        "final_go": False,
        "workflow_source": SOURCE,
        "workflow_installed_path": expected_installed,
        "workflow_size_bytes": SOURCE_SIZE,
        "workflow_sha256": SOURCE_SHA256,
        "blocker": "workflows_permission_missing",
    }
    if record != expected_record:
        raise ReadinessError(
            f"record diverges from computed state {state}: {record!r}")
    return {"state": state, "ci_green": False, "final_go": False,
            "workflow_installed_path": expected_installed}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args(argv)
    try:
        result = validate(Path(args.root))
    except ReadinessError as exc:
        print(f"ci-readiness: REFUSED: {exc}", file=sys.stderr)
        return 1
    print(f"ci-readiness: {result['state']} "
          "(local bytes only; CI green: NO -- requires a passing "
          "GitHub check; G9 final GO: NO)")
    return 0 if result["state"] == "READY-LOCAL" else 2


if __name__ == "__main__":
    sys.exit(main())
