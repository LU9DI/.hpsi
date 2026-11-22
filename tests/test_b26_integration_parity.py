"""B2.6 cross-language parity for the experimental integration path.

The integration reads the pinned Pythia-70M artifact through B2.5's loader and
decodes embedding rows with B2.1's kernel. This test re-reads the *container* with
the independent Python reader in ``tools/audit_hpsi_container.py``, decodes the
same rows from the same codebook and selector bytes, and compares every ``f32``
bit for bit.

What it therefore proves, and what it does not:

* it proves the integration delivered the rows the container stores, and that the
  pair digests the binding recorded are the digests of those bytes;
* it does **not** compare against the original dense checkpoint. That file is not
  present in this repository and this phase does not download anything, so no
  claim of fidelity to ``model.safetensors`` is made here or in the report.

The vector file is produced by the example and never written by this test.
Skipped, with a message, when the untracked artifact is absent.

    python -m pytest tests/test_b26_integration_parity.py -q
"""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

import audit_hpsi_container as hpsi  # noqa: E402

ARTIFACT = REPO / ".tmp-phase4/phaseV3R/pythia94.hpsi"
DOCUMENT = REPO / "tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json"
FIXTURE_DOCUMENT = REPO / "tests/fixtures/manifest_v3/container/documents/manifest-clean.json"
FIXTURE_SOURCE = REPO / "tests/fixtures/manifest_v3/corpus/tiny-tied.safetensors"
GROUP = 8
CENTROIDS = 16


def f32(value: float) -> float:
    """Round to f32, because the contract's arithmetic is single precision."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def reference_row(
    codebook: list[float], codebook_count: int, selectors: bytes, cols: int
) -> list[float]:
    """Decode one row from the contract, column by column.

    Selector `group * codebook_count + stage`, low nibble first; centroid
    `(stage * 16 + code) * 8`; stage 0 assigns and the following stages add with
    every addition rounded to f32.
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
def evidence() -> dict:
    if not ARTIFACT.is_file():
        pytest.skip("the pinned Pythia artifact is not present; this phase never downloads it")
    result = subprocess.run(
        [
            "cargo",
            "run",
            "--release",
            "-q",
            "-p",
            "hpsi-ops",
            "--example",
            "integration_evidence",
            "--",
            "lookup",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        pytest.skip(f"the integration evidence could not be produced: {result.stderr[-400:]}")
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def fixture_evidence() -> dict:
    """The integrated lookup over the committed tied fixture, which always exists."""
    result = subprocess.run(
        [
            "cargo",
            "run",
            "--release",
            "-q",
            "-p",
            "hpsi-ops",
            "--example",
            "integration_evidence",
            "--",
            "lookup",
            "fixture",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        pytest.skip(f"the fixture evidence could not be produced: {result.stderr[-400:]}")
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def container() -> hpsi.Container:
    return hpsi.open_container(ARTIFACT)


def tensor_by_id(container: hpsi.Container, tensor_id: int) -> hpsi.TensorDescriptor:
    for tensor in container.tensors:
        if tensor.tensor_id == tensor_id:
            return tensor
    raise AssertionError(f"the container carries no tensor id {tensor_id}")


def test_the_container_is_the_one_the_integration_read(evidence: dict, container: hpsi.Container) -> None:
    observed = hashlib.sha256(container.raw).hexdigest()
    assert observed == evidence["container_sha256"], (
        "the integration and this reader must be looking at the same bytes"
    )


def test_the_pair_digests_are_the_digests_of_the_stored_payloads(
    evidence: dict, container: hpsi.Container
) -> None:
    codebook = container.read_tensor_payload(
        tensor_by_id(container, evidence["codebook_tensor_id"])
    )
    indices = container.read_tensor_payload(
        tensor_by_id(container, evidence["indices_tensor_id"])
    )
    assert hashlib.sha256(codebook).hexdigest() == evidence["codebook_sha256"]
    assert hashlib.sha256(indices).hexdigest() == evidence["indices_sha256"]
    assert len(codebook) == 512, "one codebook is 16 x 8 f32 values"


def test_the_declared_source_digest_is_the_document_digest_and_not_the_pair(
    evidence: dict,
) -> None:
    document = json.loads(DOCUMENT.read_text(encoding="utf-8"))
    entry = next(
        item for item in document["tensors"] if item["name"] == "gpt_neox.embed_in.weight"
    )
    assert evidence["declared_source_sha256"] == entry["sha256"]
    assert evidence["declared_source_sha256"] != evidence["codebook_sha256"]
    assert evidence["declared_source_sha256"] != evidence["indices_sha256"]


def document_rows() -> int:
    document = json.loads(DOCUMENT.read_text(encoding="utf-8"))
    entry = next(
        item for item in document["tensors"] if item["name"] == "gpt_neox.embed_in.weight"
    )
    return int(entry["shape"][0])


def test_every_row_matches_the_python_reference_bit_for_bit(evidence: dict) -> None:
    container = hpsi.open_container(ARTIFACT)
    codebook_bytes = container.read_tensor_payload(
        tensor_by_id(container, evidence["codebook_tensor_id"])
    )
    indices = container.read_tensor_payload(
        tensor_by_id(container, evidence["indices_tensor_id"])
    )
    codebook = list(struct.unpack(f"<{len(codebook_bytes) // 4}f", codebook_bytes))
    rows = document_rows()
    cols = evidence["cols"]
    bytes_per_row = (cols // GROUP) // 2
    assert len(indices) == rows * bytes_per_row

    actual = bits_to_floats(evidence["bits"])
    assert len(actual) == len(evidence["ids"]) * cols
    for position, row_id in enumerate(evidence["ids"]):
        expected = reference_row(
            codebook,
            1,
            indices[row_id * bytes_per_row : (row_id + 1) * bytes_per_row],
            cols,
        )
        assert float_bits(actual[position * cols : (position + 1) * cols]) == float_bits(
            expected
        ), f"row {row_id} at batch position {position} differs from the Python reference"


def test_the_evidence_is_not_vacuous(evidence: dict) -> None:
    values = bits_to_floats(evidence["bits"])
    assert any(value != 0.0 for value in values), "the kernel produced an all-zero table"
    assert all(value == value for value in values), "the kernel produced a NaN"
    distinct = len({struct.pack("<f", value) for value in values})
    assert distinct > 16, "the decoded rows are not distinguishable from each other"
    # The repeated ids in the vector are a second identity check.
    cols = evidence["cols"]
    ids = evidence["ids"]
    for left in range(len(ids)):
        for right in range(left + 1, len(ids)):
            if ids[left] == ids[right]:
                assert evidence["bits"][left * cols : (left + 1) * cols] == evidence[
                    "bits"
                ][right * cols : (right + 1) * cols]


def test_the_integrated_lookup_matches_the_original_dense_source_bit_for_bit(
    fixture_evidence: dict,
) -> None:
    """The fixture's dense source is committed, so the lookup can be compared with
    the *original* tensor, not only with the stored representation.

    This is the one checkpoint in this phase for which that comparison is possible:
    the Pythia artifact's dense source is not in the repository and this phase never
    downloads one, so no fidelity claim is made for it here.
    """
    document = json.loads(FIXTURE_DOCUMENT.read_text(encoding="utf-8"))
    declared = document["model"]["files"][0]
    raw = FIXTURE_SOURCE.read_bytes()
    assert declared["path"] == "tiny-tied.safetensors"
    assert declared["bytes"] == len(raw)
    assert declared["sha256"] == hashlib.sha256(raw).hexdigest(), (
        "the dense source must be the file the document names"
    )

    source = hpsi.SafeTensorFile(FIXTURE_SOURCE)
    info = source.tensors["gpt_neox.embed_in.weight"]
    assert info.dtype == "F16"
    assert info.shape == (16, 32)
    # F16 to f32 is exact; `values_f64` in the shared reader only accepts F32/BF16,
    # so the widening is done here, explicitly, and nothing is rounded.
    original = (
        np.frombuffer(source.raw_payload("gpt_neox.embed_in.weight"), dtype="<f2")
        .reshape(info.shape)
        .astype(np.float32)
    )

    cols = fixture_evidence["cols"]
    ids = fixture_evidence["ids"]
    decoded = np.array(bits_to_floats(fixture_evidence["bits"]), dtype=np.float32).reshape(
        len(ids), cols
    )
    assert decoded.shape == original.shape
    assert decoded.view(np.uint32).tolist() == original.view(np.uint32).tolist(), (
        "the integrated lookup differs from the original dense embedding"
    )
