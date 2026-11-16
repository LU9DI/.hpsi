"""Rust and Python must agree on which manifest documents are acceptable.

The P0-4I corpus (`fuzz/regressions/manifests/`) holds one document per semantic
state: a complete version 2 manifest, the same manifest with a contradiction, with
only `unknown` roles, with no payload hashes, plus one broken variant per rule
(duplicate name, broken grouping, bad hash, unknown field, wrong shape, missing
slot, truncated JSON, deep nesting) and a legacy version 1 document.

Both implementations parse that corpus here. The assertion is deliberately about
*acceptance*, not about message text: the two auditors own their own wording, and
freezing it would make every improvement a test failure. What must never diverge
is the verdict, because a document one auditor accepts and the other refuses is a
document whose meaning depends on which tool was run.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import audit_hpsi_container as hpsi  # noqa: E402

CORPUS = REPO_ROOT / "fuzz" / "regressions" / "manifests"
# A committed, tiny container: manifest acceptance does not depend on it, and the
# audit only needs something well formed to run against.
CONTAINER = REPO_ROOT / "fuzz" / "regressions" / "fuzz_ops_audit" / "seed_valid_provenance.hpsi"
RUST_CLI = next(
    (
        candidate
        for candidate in (
            REPO_ROOT / "target" / "debug" / "hpsi.exe",
            REPO_ROOT / "target" / "debug" / "hpsi",
        )
        if candidate.exists()
    ),
    None,
)

SEEDS = sorted(CORPUS.glob("*.json"))


def rust_verdict(seed: Path) -> bool:
    """True when the Rust auditor loaded the manifest (and so audited with it)."""
    completed = subprocess.run(
        [str(RUST_CLI), "inspect", str(CONTAINER), "--architecture", str(seed)],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    # The summary line is printed only after a manifest was accepted, so its
    # presence answers the question directly.
    return "role resolution summary:" in completed.stdout


def python_verdict(seed: Path) -> bool:
    try:
        hpsi.ArchitectureOracle.load(seed)
    except hpsi.HpsiFormatError:
        return False
    return True


skip_without_cli = pytest.mark.skipif(
    RUST_CLI is None or not CONTAINER.exists(),
    reason="the Rust CLI or the shared container is not built",
)


@skip_without_cli
@pytest.mark.parametrize("seed", SEEDS, ids=[path.name for path in SEEDS])
def test_both_auditors_reach_the_same_verdict(seed: Path) -> None:
    rust = rust_verdict(seed)
    python = python_verdict(seed)
    assert rust == python, (
        f"{seed.name}: Rust {'accepts' if rust else 'rejects'} the document while "
        f"Python {'accepts' if python else 'rejects'} it"
    )


@skip_without_cli
def test_the_corpus_exercises_both_verdicts() -> None:
    # A corpus that everything rejects (or everything accepts) would make the
    # parity test above vacuous.
    verdicts = {python_verdict(seed) for seed in SEEDS}
    assert verdicts == {True, False}


def test_the_corpus_is_present_and_readable() -> None:
    assert len(SEEDS) >= 15, [path.name for path in SEEDS]
    for seed in SEEDS:
        assert seed.stat().st_size > 0, seed.name
