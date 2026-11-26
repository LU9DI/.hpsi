"""B2.2 differential validation of the CPU lookup kernel.

Three independent opinions are compared for every case:

1. the Rust kernel (`LookupExecutor::lookup_rows` and `VqMatrixView::decode_rows`),
   driven through `examples/lookup_cases.rs`;
2. the reference decoder below, written from the contract with numpy `float32`
   arithmetic, so every addition is rounded to f32 exactly as the hardware would;
3. the existing `matvec` with a one-hot input, where the case allows it.

Comparisons are bitwise (`to_bits`), not approximate. The tolerances section explains
where exact equality is the right criterion and where it is not.

    python -m pytest tests/test_lookup_b22_differential.py -q
"""

from __future__ import annotations

import json
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
GROUP = 8
CODEBOOK_SIZE = 16

# ---------------------------------------------------------------------------
# Reference decoder


def selector_code(selectors: bytes, group: int, codebooks: int, stage: int) -> int:
    index = group * codebooks + stage
    packed = selectors[index // 2]
    return packed & 0x0F if index % 2 == 0 else packed >> 4


def reference_row(
    codebook: np.ndarray, codebooks: int, selectors: bytes, cols: int
) -> np.ndarray:
    """Decode one row: coluna a coluna, estágios somados em ordem, arredondando em f32."""
    row = np.zeros(cols, dtype=np.float32)
    for column in range(cols):
        group = column // GROUP
        dimension = column % GROUP
        value = np.float32(0.0)
        for stage in range(codebooks):
            code = selector_code(selectors, group, codebooks, stage)
            offset = (stage * CODEBOOK_SIZE + code) * GROUP + dimension
            centroid = np.float32(codebook[offset])
            # Stage 0 assigns; later stages add. Both operands are f32, so numpy
            # performs the addition in f32 and rounds once, like the hardware.
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                value = centroid if stage == 0 else np.float32(value + centroid)
        row[column] = value
    return row


def row_bits(values: np.ndarray) -> list[int]:
    return [int(raw) for raw in values.view(np.uint32)]


def bits_to_floats(bits: list[int]) -> np.ndarray:
    return np.array([struct.unpack("<f", struct.pack("<I", value))[0] for value in bits], dtype=np.float32)


# ---------------------------------------------------------------------------
# Harness


@pytest.fixture(scope="module")
def evidence(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Run the case matrix once and return the kernel's records."""
    from test_lookup_b22_cases import CASES  # noqa: PLC0415  (sibling module)

    directory = tmp_path_factory.mktemp("b22")
    cases_path = directory / "cases.json"
    output_path = directory / "evidence.json"
    cases_path.write_text(json.dumps({"cases": CASES}), encoding="utf-8")
    result = subprocess.run(
        [
            "cargo",
            "run",
            "--release",
            "-q",
            "-p",
            "hpsi-ops",
            "--example",
            "lookup_cases",
            "--",
            "--cases",
            str(cases_path),
            "--out",
            str(output_path),
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        pytest.fail(f"the case dump failed: {result.stderr[-2000:]}")
    return json.loads(output_path.read_text(encoding="utf-8"))


def record(evidence: dict, name: str) -> dict:
    for case in evidence["cases"]:
        if case["name"] == name:
            return case
    raise AssertionError(f"case `{name}` is missing from the evidence")


def compare_with_reference(case: dict) -> None:
    """Decode the same bytes independently and require bitwise equality."""
    codebook = bits_to_floats(case["codebook_bits"])
    selectors = bytes.fromhex(case["selectors_hex"])
    ids = case["ids"]
    cols = case["cols"]
    codebooks = case["codebooks"]
    bytes_per_row = case["bytes_per_row"]

    assert len(selectors) == case["rows"] * bytes_per_row, "selector stream length"
    assert len(codebook) == codebooks * CODEBOOK_SIZE * GROUP, "codebook length"

    actual = bits_to_floats(case["output_bits"])
    for position, row_id in enumerate(ids):
        expected = reference_row(
            codebook, codebooks, selectors[row_id * bytes_per_row : (row_id + 1) * bytes_per_row], cols
        )
        got = actual[position * cols : (position + 1) * cols]
        assert row_bits(got) == row_bits(expected), (
            f"row {row_id}: kernel {row_bits(got)[:4]} vs reference {row_bits(expected)[:4]}"
        )


# ---------------------------------------------------------------------------
# 4. Differential cases


@pytest.mark.parametrize(
    "name",
    [
        "codebooks-1-cols-16",
        "codebooks-2-cols-64",
        "codebooks-3-cols-48",
        "codebooks-4-cols-128",
        "cols-512-codebooks-1",
        "cols-1024-codebooks-2",
        "cols-2048-codebooks-1",
        "batch-1",
        "batch-2",
        "batch-3-odd",
        "batch-7",
        "batch-64",
        "batch-512",
        "batch-4096",
        "first-and-last-id",
        "repeated-ids",
        "sparse-codes-code-0",
        "sparse-codes-code-15",
        "all-codes-dense",
        "container-block-boundary",
        "container-block-rows-1",
        "container-wide-batch",
    ],
)
def test_kernel_matches_the_python_reference_bit_for_bit(evidence: dict, name: str) -> None:
    case = record(evidence, name)
    assert case["error"] is None, f"case `{name}` was refused: {case['error']}"
    compare_with_reference(case)


@pytest.mark.parametrize(
    "name",
    [
        "codebooks-2-cols-64",
        "codebooks-3-cols-48",
        "codebooks-4-cols-128",
        "cols-512-codebooks-1",
        "all-codes-dense",
    ],
)
def test_one_hot_matvec_agrees_apart_from_the_sign_of_zero(evidence: dict, name: str) -> None:
    """The third opinion: `matvec` with a one-hot input selects one column."""
    case = record(evidence, name)
    assert case["error"] is None
    cols = case["cols"]
    rows = case["rows"]
    column = case["matvec_column"]
    matvec = bits_to_floats(case["matvec_one_hot_bits"])
    lookup = bits_to_floats(case["output_bits"])
    ids = case["ids"]

    assert len(matvec) == rows
    for position, row_id in enumerate(ids):
        got = lookup[position * cols + column]
        expected = matvec[row_id]
        if got == 0.0 and expected == 0.0:
            # Documented and legitimate: `matvec` accumulates into +0.0, so it can
            # return +0.0 where the lookup preserves a -0.0 from stage 0.
            continue
        assert row_bits(np.array([got])) == row_bits(np.array([expected])), (
            f"row {row_id}: lookup {got!r} vs matvec one-hot {expected!r}"
        )


@pytest.mark.parametrize(
    "name, expected_message",
    [
        ("refused-odd-selectors-per-row", "not row aligned"),
        ("refused-cols-not-multiple-of-8", "columns or codebook count are invalid"),
        ("refused-codebook-count-0", "columns or codebook count are invalid"),
        ("refused-codebook-count-5", "columns or codebook count are invalid"),
        ("refused-id-equals-rows", "outside"),
        ("refused-id-u32-max", "outside"),
        ("refused-codebook-too-short", "codebook shape or values"),
        ("refused-codebook-too-long", "codebook shape or values"),
        ("refused-selectors-truncated", "index stream"),
    ],
)
def test_refused_cases_are_refused_with_a_stable_message(
    evidence: dict, name: str, expected_message: str
) -> None:
    case = record(evidence, name)
    assert case["error"] is not None, f"case `{name}` should have been refused"
    assert expected_message in case["error"], case["error"]
    assert "panicked" not in case["error"]


def test_the_matrix_actually_covers_the_required_axes(evidence: dict) -> None:
    accepted = [case for case in evidence["cases"] if case["error"] is None]
    assert {case["codebooks"] for case in accepted} == {1, 2, 3, 4}
    assert len({case["cols"] for case in accepted}) >= 6
    assert len({len(case["ids"]) for case in accepted}) >= 6
    assert max(len(case["ids"]) for case in accepted) >= 4096
    assert any(case["kind"] == "container" for case in accepted)
    assert len([case for case in evidence["cases"] if case["error"]]) >= 9


# ---------------------------------------------------------------------------
# 5. Precision


def test_no_case_produced_a_nan(evidence: dict) -> None:
    for case in evidence["cases"]:
        if case["error"] is not None:
            continue
        for value in bits_to_floats(case["output_bits"]):
            assert not np.isnan(value), f"case {case['name']} produced a NaN"


@pytest.mark.parametrize(
    "name",
    [
        "precision-association-order",
        "precision-subnormal-sum",
        "precision-subnormal-underflow",
        "precision-negative-zero-single",
        "precision-negative-zero-then-additive",
        "precision-magnitude-extremes",
        "precision-tiny-and-huge",
        "precision-exact-powers-of-two",
    ],
)
def test_precision_cases_match_the_reference_and_the_recorded_expectation(
    evidence: dict, name: str
) -> None:
    from test_lookup_b22_cases import EXPECTED_BITS  # noqa: PLC0415

    case = record(evidence, name)
    assert case["error"] is None, case["error"]
    compare_with_reference(case)

    expected_bits = EXPECTED_BITS.get(name)
    assert expected_bits is not None, f"case `{name}` has no recorded expectation"
    assert case["output_bits"] == expected_bits, (
        f"case `{name}` produced {case['output_bits'][:6]} but the hand computation says "
        f"{expected_bits[:6]}"
    )


def test_the_association_case_would_fail_under_a_different_summing_order(evidence: dict) -> None:
    """A guard against a vacuous precision test.

    The case sums `1.0 + 2^-24 + 2^-24`. Summed left to right the result is exactly
    `1.0`; summed as `1.0 + (2^-24 + 2^-24)` it would be `1.0 + 2^-23`. If the kernel
    ever changed its association, the recorded expectation would catch it; this test
    proves the two associations really do differ in f32, so the expectation is not
    accidentally satisfied by both.
    """
    left_to_right = np.float32(np.float32(np.float32(1.0) + np.float32(2.0**-24)) + np.float32(2.0**-24))
    right_to_left = np.float32(np.float32(1.0) + np.float32(np.float32(2.0**-24) + np.float32(2.0**-24)))
    assert row_bits(np.array([left_to_right])) != row_bits(np.array([right_to_left]))

    case = record(evidence, "precision-association-order")
    assert case["output_bits"][0] == row_bits(np.array([left_to_right]))[0], (
        "the kernel must sum stages left to right, starting from stage 0"
    )
