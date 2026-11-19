"""Container mode: the Python mirror is checked against the Rust implementation.

`tools/manifest_v3.py` and `crates/hpsi-ops/src/orientation/manifest_v3/` are two
readers of the same contract (P0-4Q §3-§5, §9). Before B1 the Python mirror only
knew Safetensors sources, so container mode had exactly one implementation and
the 74 golden lines could not detect a divergence in it. This file closes that
hole: every committed container fixture is verified by both implementations in
both binding modes, and the two reports must be equal line for line, including
the two summary lines of §9.4 and the exit code.

Nothing here decides whether a container is valid; the contract does. What it
decides is that the two readers agree, which is the only property a mirror can
promise.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / "tests" / "fixtures" / "manifest_v3" / "container"

sys.path.insert(0, str(REPO / "tools"))
import manifest_v3  # noqa: E402

RUST_CLI = next(
    (
        candidate
        for candidate in (
            REPO / "target" / "debug" / "hpsi.exe",
            REPO / "target" / "debug" / "hpsi",
        )
        if candidate.exists()
    ),
    None,
)

DOCUMENTS = sorted((FIXTURES / "documents").glob("*.json")) if FIXTURES.exists() else []
CONTAINERS = sorted((FIXTURES / "containers").glob("*.hpsi")) if FIXTURES.exists() else []
CONFIG = FIXTURES / "documents" / "config.json"
MODES = ("optional", "required")

# §10: the fifteen codes P0-4Q added to the frozen catalogue of 56.
CONTAINER_CODES = [
    "v3.binding.undeclared",
    "v3.binding.required",
    "v3.binding.declaration",
    "v3.binding.manifest_bytes",
    "v3.binding.manifest_sha256",
    "v3.binding.fingerprint",
    "v3.binding.schema_version",
    "v3.binding.metadata_duplicate",
    "v3.binding.metadata_orphan",
    "v3.binding.class_rank",
    "v3.binding.class_conflict",
    "v3.binding.role_conflict",
    "v3.source.codec_unsupported",
    "v3.source.disposition_incompatible",
    "v3.source.sha256_unverifiable",
]

pytestmark = pytest.mark.skipif(
    RUST_CLI is None, reason="the Rust binary is not built"
)


def rust(document: Path, container: Path, mode: str) -> tuple[int, list[str]]:
    result = subprocess.run(
        [
            str(RUST_CLI),
            "manifest-verify",
            str(document),
            "--container",
            str(container),
            "--config",
            str(CONFIG),
            "--binding",
            mode,
        ],
        capture_output=True,
        text=True,
    )
    return result.returncode, [line for line in result.stdout.splitlines() if line]


def python(document: Path, container: Path, mode: str) -> tuple[int, list[str]]:
    report = manifest_v3.verify(
        document.read_bytes(),
        manifest_v3.ContainerSource(str(container)),
        CONFIG.read_bytes(),
        mode,
    )
    return report.exit_code(), report.render()


def cases():
    for document in DOCUMENTS:
        for container in CONTAINERS:
            for mode in MODES:
                yield pytest.param(document, container, mode, id=f"{document.stem}-{container.stem}-{mode}")


@pytest.mark.parametrize(("document", "container", "mode"), list(cases()))
def test_python_and_rust_report_the_same_lines(document: Path, container: Path, mode: str) -> None:
    expected_code, expected_lines = rust(document, container, mode)
    observed_code, observed_lines = python(document, container, mode)
    assert observed_lines == expected_lines
    assert observed_code == expected_code


def produced_codes() -> set[str]:
    codes = set()
    for container in CONTAINERS:
        for mode in MODES:
            _, lines = python(FIXTURES / "documents" / "manifest-clean.json", container, mode)
            for line in lines:
                if line.startswith(("violacao ", "achado ")):
                    codes.add(line.split(" ", 1)[1].split(":", 1)[0])
    return codes


def test_the_container_catalogue_has_no_untested_code() -> None:
    # `v3.source.sha256_unverifiable` and the rest appear in the run above; the
    # assertion is that the Python mirror reaches all fifteen, which is what makes
    # it a mirror and not a stub that only parses the declaration.
    produced = produced_codes()
    missing = [code for code in CONTAINER_CODES if code not in produced]
    assert missing == []
    assert produced <= {entry[0] for entry in manifest_v3.CODES}


def test_both_modes_are_exercised() -> None:
    # `required` differs from `optional` in exactly one decision; if the fixture
    # set stopped covering it, the parity sweep above would silently shrink.
    _, optional = python(FIXTURES / "documents" / "manifest-clean.json", FIXTURES / "containers" / "legacy.hpsi", "optional")
    _, required = python(FIXTURES / "documents" / "manifest-clean.json", FIXTURES / "containers" / "legacy.hpsi", "required")
    assert any("undeclared" in line for line in optional)
    assert any("binding.required" in line for line in required)
    assert set(optional) != set(required)


def test_the_python_mirror_reads_the_declaration_the_same_way() -> None:
    container = manifest_v3.ContainerSource(str(FIXTURES / "containers" / "bound.hpsi"))
    assert container.declaration_state == "present"
    declaration = container.declaration
    assert set(declaration) == {"fingerprint", "schema_version", "manifest_bytes", "manifest_sha256"}
    assert manifest_v3.is_lower_sha256(declaration["manifest_sha256"])
    assert declaration["manifest_bytes"] == (FIXTURES / "documents" / "manifest-clean.json").stat().st_size
    assert declaration["manifest_sha256"] == __import__("hashlib").sha256(
        (FIXTURES / "documents" / "manifest-clean.json").read_bytes()
    ).hexdigest()
    assert json.loads(json.dumps(declaration)) == declaration
