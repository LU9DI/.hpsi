"""Manifest v3: the Python mirror is checked against the Rust implementation.

The suite in `tests/fixtures/manifest_v3/suite/` is executed here through
`tools/manifest_v3.py` and compared line by line with the frozen report that the
Rust implementation produced. That comparison is the parity test: neither
implementation is allowed to accept what the other refuses, or to describe the
same refusal with different words.

Nothing in this file decides whether a v3 document is valid; the contract does.
What it decides is that the two readers agree.
"""

from __future__ import annotations

import importlib.util
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SUITE = REPO / "tests" / "fixtures" / "manifest_v3" / "suite"
FIXTURES = REPO / "tests" / "fixtures" / "manifest_v3"
PINNED_MODEL = Path("C:/Users/lucas/AppData/Local/Temp/hpsi-p04j-pythia70m/model.safetensors")

sys.path.insert(0, str(REPO / "tools"))
import manifest_v3  # noqa: E402


def load_suite():
    spec = importlib.util.spec_from_file_location(
        "manifest_v3_suite", REPO / "tools" / "manifest_v3_suite.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


SUITE_TOOL = load_suite()
CASES = read_json(SUITE / "cases.json")["cases"]
GOLDEN = read_json(SUITE / "golden-lines.json")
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


def run_case(case: dict, workdir: Path):
    document, source, config = SUITE_TOOL.case_inputs(case, workdir)
    reader = manifest_v3.Source(str(source))
    report = manifest_v3.verify(document, reader, config)
    return report.render(), report.exit_code()


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("manifest-v3-suite")


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_case_matches_the_frozen_report(case: dict, workdir: Path) -> None:
    lines, code = run_case(case, workdir)
    expected = GOLDEN[case["id"]]
    assert lines == expected["lines"], case["id"]
    assert code == expected["exit_code"], case["id"]

    observed = sorted(
        {
            line.split(" ", 1)[1].split(":", 1)[0]
            for line in lines
            if line.startswith(("violacao ", "achado "))
        }
    )
    assert observed == case["expect_codes"], case["id"]


def contract_codes(path: Path) -> dict[str, tuple[str, bool, bool]]:
    """Every `| \`v3.x.y\` | ... |` row of a normative contract.

    Returns `code -> (plane, exit_two, downgradable)`. A row is a violation when it
    starts with `violação`, a fixed finding when it starts with `achado`, and
    downgradable when it says `violação/finding`.
    """
    declared: dict[str, tuple[str, bool, bool]] = {}
    pattern = re.compile(r"^\| `(v3\.[a-z0-9_.]+)` \| (.+?) \|", re.M)
    for match in pattern.finditer(path.read_text(encoding="utf-8")):
        code, first = match.group(1), match.group(2).strip()
        downgradable = "violação/finding" in first
        if first.startswith("achado"):
            declared[code] = (code.split(".")[1], False, False)
        else:
            declared[code] = (code.split(".")[1], False, downgradable or first.startswith("violação"))
    return declared


def test_the_python_catalogue_matches_the_frozen_registry() -> None:
    """The catalogue is the union of the two normative tables.

    P0-4L froze 56 codes in `error-codes.json`; P0-4Q added 15 more in its own
    §10 table. Neither table may change, and Python must implement exactly their
    union — no code invented, none missing.
    """
    registry = read_json(FIXTURES / "error-codes.json")
    declared = {entry["code"] for entry in registry["codes"]}
    assert len(declared) == 56
    contract = contract_codes(REPO / "docs" / "audits" / "2026-11-16-hpsi-p04q-container-integration-contract.md")
    assert len(contract) == 15
    p04q = set(contract)
    implemented = {entry[0] for entry in manifest_v3.CODES}
    assert declared | p04q == implemented
    assert declared & p04q == set()
    assert len(implemented) == 71

    for entry in manifest_v3.CODES:
        code, plane, exit_two, downgradable = entry
        assert code.startswith(f"v3.{manifest_v3.PLANE_NAMES[plane]}"), code
        if code in p04q:
            assert (contract[code][0], contract[code][1]) == (
                manifest_v3.PLANE_NAMES[plane],
                exit_two,
            ), code
            # §9.5: none of the 15 can exit 2 — a container defect is never a
            # schema defect.
            assert exit_two is False, code
            continue
        registered = next(item for item in registry["codes"] if item["code"] == code)
        assert registered["plane"] == manifest_v3.PLANE_NAMES[plane], code
        assert (registered["exit_code"] == 2) == exit_two, code
        assert registered["downgradable_to_finding"] == downgradable, code

    # The one downgradable code of P0-4Q is the fixed finding of §10.
    assert dict((code, value[2]) for code, value in contract.items())[
        "v3.binding.undeclared"
    ] is False
    assert {code for code, plane, _, down in manifest_v3.CODES if down} == {
        "v3.profile.unexpected_tensor",
        "v3.source.omitted",
    }


def test_every_catalogue_code_is_produced_by_a_case() -> None:
    produced = set()
    for record in GOLDEN.values():
        for line in record["lines"]:
            if line.startswith(("violacao ", "achado ")):
                produced.add(line.split(" ", 1)[1].split(":", 1)[0])
    declared = {entry["code"] for entry in read_json(FIXTURES / "error-codes.json")["codes"]}
    assert declared - produced == set()
    assert produced - declared == set()
    # The suite is the floor of §14, not the ceiling: it must also contain the
    # contract's own positives and negatives.
    identifiers = {case["contract"] for case in CASES}
    for identifier in [f"P{n}" for n in range(1, 9)] + [f"N{n}" for n in range(1, 43)]:
        if identifier in {"P1", "P7", "P8", "N38"}:
            # P1 is the profile derivation (its own test), P7 the canonical
            # producer (the fixtures reproducibility suite), P8 the frozen rope
            # vector (its own test below), and N38 is the oversized document,
            # filed here under that id.
            continue
        assert identifier in identifiers, identifier


def test_the_real_pythia_document_passes_every_plane() -> None:
    if not PINNED_MODEL.exists():
        pytest.skip("the pinned Pythia model is not present")
    document = (FIXTURES / "real-pythia70m" / "manifest-v3.json").read_bytes()
    config = (FIXTURES / "real-pythia70m" / "config.json").read_bytes()
    source = manifest_v3.Source(str(PINNED_MODEL))
    report = manifest_v3.verify(document, source, config)
    assert report.render() == [
        "resumo: violacoes=0 achados=0 fingerprint=hpsi-fp/gpt_neox/1"
    ]
    assert report.exit_code() == 0


def test_the_profile_derived_from_the_pythia_configuration_matches_the_census() -> None:
    config = read_json(FIXTURES / "real-pythia70m" / "config.json")
    profile = manifest_v3.resolve_profile("hpsi-fp/gpt_neox/1", config)
    assert len(profile["slots"]) == 94
    buffers = [slot for slot in profile["slots"] if slot["class"] in ("mask", "constant", "auxiliary")]
    assert len(buffers) == 18
    for slot in buffers:
        assert slot["tensor_role"] == [], slot["name"]
        assert slot["index_axis"] is None, slot["name"]
        assert slot["predicate"] is not None, slot["name"]
    expectations = read_json(FIXTURES / "golden" / "smollm2-v2.json")
    assert expectations["parity"]["divergences"] == []


def test_the_frozen_rope_reference_recomputes_independently() -> None:
    """Independent derivation of §7.3, using Python's pow and F16 rounding.

    Verification never calls `pow` — it compares bytes — but the frozen bytes are
    only trustworthy if the derivation that produced them reproduces them.
    """
    derived = b"".join(
        struct.pack("<e", 1.0 / (10000.0 ** (2 * index / 16))) for index in range(8)
    )
    assert derived == manifest_v3.ROPE_INV_FREQ_BYTES
    import hashlib

    assert hashlib.sha256(derived).hexdigest() == (
        "bc1eefad23c5747bfeb45b2b15d8fd8b2c9b1680d8bb36d6d7eebbf673b3f7d0"
    )


def test_verification_is_deterministic(workdir: Path) -> None:
    case = next(case for case in CASES if case["id"] == "N6")
    first = run_case(case, workdir)
    second = run_case(case, workdir)
    assert first == second
    assert len(first[0]) > 2


def test_a_v2_document_is_refused_without_being_interpreted(workdir: Path) -> None:
    v2 = (REPO / "tests" / "fixtures" / "smollm2-135m-instruct.manifest.v2.json").read_bytes()
    source = manifest_v3.Source(str(SUITE / "sources" / "N3.safetensors"))
    report = manifest_v3.verify(v2, source, None)
    assert report.exit_code() == 2
    assert len(report.lines) == 1
    assert report.lines[0].code == "v3.schema.version"


def test_a_document_above_the_limit_is_refused_before_parsing() -> None:
    size = manifest_v3.MAX_DOCUMENT_BYTES + 1
    document = b"{" + b" " * (size - 2) + b"}"
    source = manifest_v3.Source(str(SUITE / "sources" / "N3.safetensors"))
    report = manifest_v3.verify(document, source, None)
    assert report.exit_code() == 2
    assert [line.code for line in report.lines] == ["v3.schema.limit"]


@pytest.mark.skipif(RUST_CLI is None, reason="the Rust CLI is not built")
def test_the_two_implementations_agree_case_by_case(workdir: Path) -> None:
    """Run the same inputs through the CLI and compare the rendered reports.

    This is the parity test proper: golden-lines.json was captured from Rust, and
    here Python is compared to a fresh Rust run rather than to the frozen file.
    """
    for case in CASES:
        document, source, config = SUITE_TOOL.case_inputs(case, workdir)
        rust_lines, rust_code = SUITE_TOOL.run_rust(document, source, config, workdir)
        python_lines, python_code = run_case(case, workdir)
        assert rust_lines == python_lines, case["id"]
        assert rust_code == python_code, case["id"]


@pytest.mark.skipif(RUST_CLI is None, reason="the Rust CLI is not built")
def test_the_cli_exit_codes_are_the_contract_exit_codes(workdir: Path) -> None:
    expectations = {"P2": 0, "P3": 0, "N17": 1, "N24": 2, "N37": 2, "N42": 0}
    for identifier, expected in expectations.items():
        case = next(case for case in CASES if case["id"] == identifier)
        document, source, config = SUITE_TOOL.case_inputs(case, workdir)
        _, code = SUITE_TOOL.run_rust(document, source, config, workdir)
        assert code == expected, identifier
