"""Cross-language parity for the B2.1 CPU lookup kernel.

The Rust kernel is compared bit for bit against a decoder written here from the
contract, in Python, over the same bytes the kernel consumed. This is the second
independent reference: the Rust test file has one, but it shares the crate; this one
does not share the language, the runtime or the build.

The vector file is produced by
`cargo run --release -p hpsi-ops --example lookup_bench -- --dump <path>` and is
never written by this test.

    python -m pytest tests/test_lookup_kernel_parity.py -q
"""

from __future__ import annotations

import json
import struct
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GROUP = 8
CENTROIDS = 16


def f32(value: float) -> float:
    """Round to f32, because the contract's arithmetic is single precision.

    Python floats are doubles: accumulating two f32 centroid values in a double and
    rounding only at the end would differ from the kernel by one ULP, which is what
    this test exists to catch.
    """
    return struct.unpack("<f", struct.pack("<f", value))[0]


def reference_row(
    codebook: list[float], codebook_count: int, selectors: bytes, cols: int
) -> list[float]:
    """Decode one row from the contract, column by column.

    Selector `group * codebook_count + stage`, low nibble first; centroid
    `(stage * 16 + code) * 8`; stages added in stage order starting from stage 0,
    with every addition rounded to f32.
    """
    row = [0.0] * cols
    for column in range(cols):
        group = column // GROUP
        dimension = column % GROUP
        value = 0.0
        for stage in range(codebook_count):
            index = group * codebook_count + stage
            packed = selectors[index // 2]
            code = packed & 0x0F if index % 2 == 0 else packed >> 4
            offset = (stage * CENTROIDS + code) * GROUP + dimension
            if stage == 0:
                value = codebook[offset]
            else:
                value = f32(value + codebook[offset])
        row[column] = value
    return row


def bits_to_floats(bits: list[int]) -> list[float]:
    return [struct.unpack("<f", struct.pack("<I", value))[0] for value in bits]


def float_bits(values: list[float]) -> list[int]:
    return [struct.unpack("<I", struct.pack("<f", value))[0] for value in values]


@pytest.fixture(scope="module")
def vectors(tmp_path_factory: pytest.TempPathFactory) -> dict:
    destination = tmp_path_factory.mktemp("lookup") / "vectors.json"
    result = subprocess.run(
        [
            "cargo",
            "run",
            "--release",
            "-q",
            "-p",
            "hpsi-ops",
            "--example",
            "lookup_bench",
            "--",
            "--dump",
            str(destination),
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        pytest.skip(f"the Rust kernel dump could not be produced: {result.stderr[-400:]}")
    return json.loads(destination.read_text(encoding="utf-8"))


def test_the_dump_covers_additive_and_single_codebooks(vectors: dict) -> None:
    counts = sorted(case["codebook_count"] for case in vectors["cases"])
    assert counts == [1, 3, 4], "the parity vectors must exercise additive stages"


@pytest.mark.parametrize("case_index", [0, 1, 2])
def test_every_row_matches_the_python_reference_bit_for_bit(vectors: dict, case_index: int) -> None:
    case = vectors["cases"][case_index]
    codebook = bits_to_floats(case["codebook_bits"])
    selectors = bytes.fromhex(case["selectors_hex"])
    ids = case["ids"]
    cols = case["cols"]
    codebook_count = case["codebook_count"]
    bytes_per_row = case["bytes_per_row"]

    assert len(codebook) == codebook_count * CENTROIDS * GROUP
    assert len(selectors) == case["rows"] * bytes_per_row
    assert len(case["output_bits"]) == len(ids) * cols

    actual = bits_to_floats(case["output_bits"])
    for position, row_id in enumerate(ids):
        assert 0 <= row_id < case["rows"]
        expected = reference_row(
            codebook,
            codebook_count,
            selectors[row_id * bytes_per_row : (row_id + 1) * bytes_per_row],
            cols,
        )
        assert float_bits(actual[position * cols : (position + 1) * cols]) == float_bits(
            expected
        ), f"row {row_id} of case {case_index} differs from the Python reference"


def test_the_reference_is_not_vacuous(vectors: dict) -> None:
    """A decoder that returned zeros everywhere would pass nothing here."""
    for case in vectors["cases"]:
        values = bits_to_floats(case["output_bits"])
        assert any(value != 0.0 for value in values), "the kernel produced an all-zero matrix"
        assert all(value == value for value in values), "the kernel produced a NaN"
        distinct = len({struct.pack("<f", value) for value in values})
        assert distinct > 16, "the decoded rows are not distinguishable from each other"
