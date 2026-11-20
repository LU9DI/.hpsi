"""B2.3/B2.4 — cross-language parity for causal mask validation and windowed reads.

The Rust side is driven through `examples/mask_evidence.rs`, which calls the same
entry point a consumer must call: `MaskSet::verify`, i.e. the complete four-plane
verification followed by the mask-specific structural, semantic, identity and
`shared_group` checks. This file then:

1. rebuilds each mask payload from the container bytes with an independent reader
   and compares SHA-256, population count, triangle and window bytes;
2. checks that the six identities are preserved rather than deduplicated — six
   tensor ids, six block ranges, six payload spans, one digest;
3. builds negative artifacts whose every CRC32C record is refreshed, so `hpsi
   verify` accepts them, and requires the mask layer to refuse them anyway.

B2.4 scope of this file. The mirrored contract is the **bytes**: a window is the
payload rows it claims to be, and the set's resident snapshot is exactly the mask
payloads and nothing else. What B2.4 adds on the Rust side — that the set owns an
immutable snapshot and that a modification, a truncation or a concurrent writer
cannot reach a consumer — is *not* mirrored here, because Python has no ownership
or borrowing model to mirror it with: a dict of `bytes` in CPython is immutable by
convention at a different level from an `Arc<[u8]>` in Rust, and this driver only
sees the JSON the Rust example emits. The difference is recorded in §7 of
`docs/audits/2026-11-19-hpsi-b24-toctou-immutability.md` instead of being faked.

The real Pythia-70M artifact is an untracked pinned input. Tests that need it are
skipped, with a message, when it is absent; nothing here downloads or writes it.

    python -m pytest tests/test_attention_mask_parity.py -q
"""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

import manifest_v3_container_mutate as containers  # noqa: E402

FIXTURES = REPO / "tests/fixtures/manifest_v3/container"
BASE_CONTAINER = FIXTURES / "containers/bound.hpsi"
BASE_DOCUMENT = FIXTURES / "documents/manifest-clean.json"
BASE_CONFIG = FIXTURES / "documents/config.json"

PYTHIA_ARTIFACT = REPO / ".tmp-phase4/phaseV3R/pythia94.hpsi"
PYTHIA_DOCUMENT = REPO / "tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json"
PYTHIA_CONFIG = REPO / "tests/fixtures/manifest_v3/real-pythia70m/config.json"

MASK_GROUP = "causal_mask"
MASK_LAYER_0 = "gpt_neox.layers.0.attention.bias"


# ---------------------------------------------------------------------------
# Independent container reference reader


def tensor_blocks(container: containers.Container, name: str) -> tuple[int, int]:
    names = container.tensor_names()
    index = names.index(name)
    entry = container.tensor_entries[index]
    first_block = struct.unpack_from("<Q", entry, 16)[0]
    block_count = struct.unpack_from("<I", entry, 12)[0]
    return first_block, block_count


def tensor_payload(container: containers.Container, name: str) -> bytes:
    """Rebuild a tensor's logical payload from its blocks, in block order."""
    first, count = tensor_blocks(container, name)
    chunks = []
    for offset in range(count):
        block = container.block_entries[first + offset]
        payload_offset, payload_length = struct.unpack_from("<QQ", block, 32)
        relative = payload_offset - container.payload_offset
        chunks.append(container.payload[relative : relative + payload_length])
    return b"".join(chunks)


def rewrite_payload(container: containers.Container, name: str, mutate) -> None:
    """Rewrite every logical byte of one tensor and refresh each block CRC32C."""
    first, count = tensor_blocks(container, name)
    data = bytearray(container.payload)
    logical = 0
    for offset in range(count):
        block = container.block_entries[first + offset]
        payload_offset, payload_length = struct.unpack_from("<QQ", block, 32)
        relative = payload_offset - container.payload_offset
        for index in range(payload_length):
            data[relative + index] = mutate(logical + index, data[relative + index])
        checksum = containers.crc32c(bytes(data[relative : relative + payload_length]))
        checksum_index = struct.unpack_from("<I", block, 56)[0]
        struct.pack_into("<I", container.integrity_entries[checksum_index], 12, checksum)
        logical += payload_length
    container.payload = bytes(data)


def crc_records_ok(container: containers.Container) -> bool:
    """Recompute every integrity record, exactly as `hpsi verify` does."""
    if not container.integrity_entries:
        return False
    for record in container.integrity_entries:
        kind, index = struct.unpack_from("<II", record, 0)
        declared = struct.unpack_from("<I", record, 12)[0]
        if kind == 1:
            span = container.metadata_bytes
        elif kind == 2:
            block = container.block_entries[index]
            payload_offset, payload_length = struct.unpack_from("<QQ", block, 32)
            relative = payload_offset - container.payload_offset
            span = container.payload[relative : relative + payload_length]
        else:
            return False
        if containers.crc32c(span) != declared:
            return False
    return True


def triangular(payload: bytes, side: int) -> bool:
    """The reference definition of the mask: lower triangle, diagonal included."""
    if len(payload) != side * side:
        return False
    for row in range(side):
        line = payload[row * side : (row + 1) * side]
        if any(byte != (1 if column <= row else 0) for column, byte in enumerate(line)):
            return False
    return True


# ---------------------------------------------------------------------------
# Pairs: document + container, rebound when the document changes


def rebind(document: dict, container: containers.Container, stem: str, directory: Path) -> tuple[Path, Path]:
    """Write a document and a container whose declaration matches it.

    Rebinding is what makes a document-level negative interesting: without it the
    `binding` plane would refuse the pair before any plane the test wants to
    reach. The payloads are untouched here.
    """
    data = json.dumps(document, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    container.metadata["model"]["architecture"]["manifest_sha256"] = hashlib.sha256(data).hexdigest()
    container.metadata["model"]["architecture"]["manifest_bytes"] = len(data)
    document_path = directory / f"{stem}.json"
    container_path = directory / f"{stem}.hpsi"
    document_path.write_bytes(data)
    container.save(container_path)
    return document_path, container_path


def evidence(document: Path, container: Path, config: Path | None, expected: int | None, out: Path) -> dict:
    command = [
        "cargo",
        "run",
        "--release",
        "-q",
        "-p",
        "hpsi-ops",
        "--example",
        "mask_evidence",
        "--",
        "--document",
        str(document),
        "--container",
        str(container),
        "--out",
        str(out),
    ]
    if config is not None:
        command += ["--config", str(config)]
    if expected is not None:
        command += ["--expected", str(expected)]
    result = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
    if result.returncode != 0:
        pytest.fail(f"mask_evidence failed: {result.stderr[-2000:]}")
    return json.loads(out.read_text(encoding="utf-8"))


def fixture_evidence(tmp_path: Path, expected: int | None = 2) -> dict:
    return evidence(BASE_DOCUMENT, BASE_CONTAINER, BASE_CONFIG, expected, tmp_path / "evidence.json")


def fixture_pair(tmp_path: Path, stem: str, mutate_document=None, mutate_container=None) -> tuple[Path, Path]:
    document = json.loads(BASE_DOCUMENT.read_text(encoding="utf-8"))
    if mutate_document is not None:
        mutate_document(document)
    container = containers.load(BASE_CONTAINER)
    if mutate_container is not None:
        mutate_container(container)
    return rebind(document, container, stem, tmp_path)


def masks_of(document: dict) -> list[dict]:
    return [entry for entry in document["tensors"] if entry.get("shared_group") == MASK_GROUP]


# ---------------------------------------------------------------------------
# Positive parity


@pytest.fixture(scope="module")
def committed(tmp_path_factory: pytest.TempPathFactory) -> dict:
    return fixture_evidence(tmp_path_factory.mktemp("b23-fixture"))


def test_the_committed_pair_verifies_and_the_windows_reproduce_the_payload(committed: dict) -> None:
    assert committed["verified"] is True
    assert committed["v3_exit"] == 0
    assert committed["side"] == 8
    assert len(committed["masks"]) == 2
    assert len({mask["tensor_id"] for mask in committed["masks"]}) == 2
    assert len({mask["first_block"] for mask in committed["masks"]}) == 2
    assert len({mask["payload_start"] for mask in committed["masks"]}) == 2
    assert len({mask["sha256"] for mask in committed["masks"]}) == 1

    document = json.loads(BASE_DOCUMENT.read_text(encoding="utf-8"))
    declared = {entry["sha256"] for entry in masks_of(document)}
    assert {mask["sha256"] for mask in committed["masks"]} == declared

    container = containers.load(BASE_CONTAINER)
    raw = BASE_CONTAINER.read_bytes()
    payloads = []
    for mask in committed["masks"]:
        payload = tensor_payload(container, mask["name"])
        assert hashlib.sha256(payload).hexdigest() == mask["sha256"]
        assert raw[mask["payload_start"] : mask["payload_end"]] == payload
        assert len(payload) == mask["payload_bytes"] == 64
        assert payload.count(1) == mask["ones"] == 36
        assert triangular(payload, 8)
        payloads.append(payload)
    assert payloads[0] == payloads[1], "the shared group is byte-identical"

    # B2.4: a window is served from the immutable snapshot the verified set
    # owns, so it costs zero container reads. The mirrored contract is unchanged
    # — the window bytes are still the payload bytes at those rows, checked
    # above — and the origin is now measured separately.
    assert committed["window_payload_bytes_read"] == 0, "windows must not read the container"
    assert committed["snapshot_payload_bytes"] == sum(mask["payload_bytes"] for mask in committed["masks"])
    for window in committed["windows"]:
        expected = payloads[window["mask"]][window["start_row"] * 8 : (window["start_row"] + window["rows"]) * 8]
        assert window["hex"] == expected.hex(), f"mask {window['mask']} row {window['start_row']}"


def test_the_window_origin_is_the_snapshot_and_not_the_container(committed: dict) -> None:
    """B2.4: the set owns its bytes, so a window reads no container bytes.

    The mirrored statement is the count, not the mechanism: the Rust set
    materialises the payloads once during verification and serves windows from
    them, so `window_payload_bytes_read` is zero while the window bytes still
    equal the container payload. Ownership and concurrency are Rust-only and are
    not asserted here.
    """
    assert committed["verified"] is True
    assert committed["window_payload_bytes_read"] == 0
    total = sum(mask["payload_bytes"] for mask in committed["masks"])
    assert committed["snapshot_payload_bytes"] == total
    # The bytes are still the container's, re-derived here by an independent
    # reader: parity is on bytes, never on storage.
    container = containers.load(BASE_CONTAINER)
    for mask in committed["masks"]:
        payload = tensor_payload(container, mask["name"])
        assert hashlib.sha256(payload).hexdigest() == mask["sha256"]
        assert len(payload) == mask["payload_bytes"]


def test_windows_cover_the_first_middle_and_last_rows(committed: dict) -> None:
    starts = {window["start_row"] for window in committed["windows"]}
    assert {0, 4, 6} <= starts
    for window in committed["windows"]:
        assert window["rows"] >= 1
        assert window["start_row"] + window["rows"] <= 8


@pytest.mark.skipif(not PYTHIA_ARTIFACT.is_file(), reason="pinned Pythia-70M artifact is not present")
def test_the_six_real_masks_verify_and_stay_six(tmp_path: Path) -> None:
    record = evidence(PYTHIA_DOCUMENT, PYTHIA_ARTIFACT, PYTHIA_CONFIG, 6, tmp_path / "pythia.json")
    assert record["verified"] is True
    assert record["v3_exit"] == 0
    assert record["side"] == 2048
    assert len(record["masks"]) == 6

    masks = record["masks"]
    assert [mask["layer_index"] for mask in masks] == [0, 1, 2, 3, 4, 5]
    assert [mask["first_block"] for mask in masks] == [790, 904, 1018, 1132, 1246, 1360]
    assert len({mask["tensor_id"] for mask in masks}) == 6
    assert len({mask["payload_start"] for mask in masks}) == 6
    assert len({mask["sha256"] for mask in masks}) == 1
    assert masks[0]["sha256"] == "83dd5f1a5a07912d2e7dbb73b75edeb2ce4c1f1d6ec48144a887bd4a4f72325b"
    assert all(mask["ones"] == 2048 * 2049 // 2 for mask in masks)
    assert all(mask["block_count"] == 64 and mask["payload_bytes"] == 2048 * 2048 for mask in masks)

    container = containers.load(PYTHIA_ARTIFACT)
    document = json.loads(PYTHIA_DOCUMENT.read_text(encoding="utf-8"))
    declared = {entry["sha256"] for entry in masks_of(document)}
    assert declared == {masks[0]["sha256"]}

    raw = PYTHIA_ARTIFACT.read_bytes()
    first = None
    for mask in masks:
        payload = tensor_payload(container, mask["name"])
        assert hashlib.sha256(payload).hexdigest() == mask["sha256"]
        assert raw[mask["payload_start"] : mask["payload_end"]] == payload
        assert payload.count(1) == mask["ones"]
        if first is None:
            first = payload
            assert triangular(payload, 2048)
        else:
            assert payload == first, "the six payloads are byte-identical and still six tensors"

    # B2.4: 24 MiB of immutable snapshot, and no container read per window.
    assert record["window_payload_bytes_read"] == 0
    assert record["snapshot_payload_bytes"] == 6 * 2048 * 2048
    for window in record["windows"]:
        payload = tensor_payload(container, window["name"])
        start = window["start_row"] * 2048
        expected = payload[start : start + window["rows"] * 2048]
        assert window["hex"] == expected.hex()


# ---------------------------------------------------------------------------
# Negative parity: semantic corruption with every CRC refreshed


def assert_crc_valid_and_refused(tmp_path: Path, pair: tuple[Path, Path], stem: str) -> dict:
    document, container = pair
    assert crc_records_ok(containers.load(container)), "the mutated container must carry valid CRC32C"
    record = evidence(document, container, BASE_CONFIG, 2, tmp_path / f"{stem}-evidence.json")
    assert record["verified"] is False
    assert record["v3_exit"] != 0
    return record


def test_a_leaked_upper_triangle_cell_is_refused_despite_a_valid_crc(tmp_path: Path) -> None:
    def leak(container: containers.Container) -> None:
        side = 8
        rewrite_payload(
            container,
            MASK_LAYER_0,
            lambda offset, byte: 1 if offset == 3 * side + 6 else byte,
        )

    pair = fixture_pair(tmp_path, "leak", mutate_container=leak)
    record = assert_crc_valid_and_refused(tmp_path, pair, "leak")
    assert record["failure"] == "manifest-unverified"
    assert "v3.content.predicate" in " ".join(record["v3_violations"])


def test_an_inverted_mask_is_refused_despite_a_valid_crc(tmp_path: Path) -> None:
    pair = fixture_pair(
        tmp_path,
        "inverted",
        mutate_container=lambda container: rewrite_payload(
            container, MASK_LAYER_0, lambda _, byte: 1 - byte
        ),
    )
    record = assert_crc_valid_and_refused(tmp_path, pair, "inverted")
    assert record["failure"] == "manifest-unverified"


def test_a_byte_outside_the_domain_is_refused_despite_a_valid_crc(tmp_path: Path) -> None:
    pair = fixture_pair(
        tmp_path,
        "domain",
        mutate_container=lambda container: rewrite_payload(
            container, MASK_LAYER_0, lambda offset, byte: 3 if offset == 5 * 8 + 3 else byte
        ),
    )
    record = assert_crc_valid_and_refused(tmp_path, pair, "domain")
    assert record["failure"] == "manifest-unverified"


def test_a_removed_diagonal_cell_is_refused_despite_a_valid_crc(tmp_path: Path) -> None:
    pair = fixture_pair(
        tmp_path,
        "diagonal",
        mutate_container=lambda container: rewrite_payload(
            container, MASK_LAYER_0, lambda offset, byte: 0 if offset == 7 * 8 + 7 else byte
        ),
    )
    record = assert_crc_valid_and_refused(tmp_path, pair, "diagonal")
    assert record["failure"] == "manifest-unverified"


def test_a_divergent_shared_group_member_is_refused(tmp_path: Path) -> None:
    # Break only the second mask: the first keeps the declared digest, so the
    # group comparison has one honest member against one corrupted one.
    pair = fixture_pair(
        tmp_path,
        "group",
        mutate_container=lambda container: rewrite_payload(
            container, "gpt_neox.layers.1.attention.bias", lambda offset, byte: 0 if offset == 0 else byte
        ),
    )
    record = assert_crc_valid_and_refused(tmp_path, pair, "group")
    assert record["failure"] == "manifest-unverified"


# ---------------------------------------------------------------------------
# Negative parity: document-level deviations, rebound so binding passes


def test_a_declared_digest_mismatch_is_refused(tmp_path: Path) -> None:
    def mutate(document: dict) -> None:
        masks_of(document)[1]["sha256"] = "0" * 64

    pair = fixture_pair(tmp_path, "sha", mutate_document=mutate)
    record = evidence(*pair, BASE_CONFIG, 2, tmp_path / "sha-evidence.json")
    assert record["verified"] is False
    assert record["v3_exit"] != 0


@pytest.mark.parametrize(
    ("stem", "shape"),
    [
        ("dims", [1, 1, 4, 4]),
        ("rank3", [1, 8, 8]),
        ("rank2", [8, 8]),
    ],
)
def test_a_mask_of_the_wrong_shape_or_rank_is_refused(tmp_path: Path, stem: str, shape: list[int]) -> None:
    def mutate(document: dict) -> None:
        masks_of(document)[1]["shape"] = shape

    pair = fixture_pair(tmp_path, stem, mutate_document=mutate)
    record = evidence(*pair, BASE_CONFIG, 2, tmp_path / f"{stem}-evidence.json")
    assert record["verified"] is False
    assert record["v3_exit"] != 0


def test_a_mask_of_the_wrong_dtype_is_refused(tmp_path: Path) -> None:
    def mutate(document: dict) -> None:
        masks_of(document)[1]["dtype"] = "F32"

    pair = fixture_pair(tmp_path, "dtype", mutate_document=mutate)
    record = evidence(*pair, BASE_CONFIG, 2, tmp_path / "dtype-evidence.json")
    assert record["verified"] is False
    assert record["v3_exit"] != 0


def test_a_duplicated_mask_entry_is_refused(tmp_path: Path) -> None:
    def mutate(document: dict) -> None:
        document["tensors"].append(dict(masks_of(document)[0]))

    pair = fixture_pair(tmp_path, "duplicate", mutate_document=mutate)
    record = evidence(*pair, BASE_CONFIG, 2, tmp_path / "duplicate-evidence.json")
    assert record["verified"] is False
    assert record["v3_exit"] != 0


def test_a_duplicated_layer_index_is_refused(tmp_path: Path) -> None:
    def mutate(document: dict) -> None:
        masks_of(document)[1]["layer"]["index"] = 0

    pair = fixture_pair(tmp_path, "layer", mutate_document=mutate)
    record = evidence(*pair, BASE_CONFIG, 2, tmp_path / "layer-evidence.json")
    assert record["verified"] is False
    assert record["v3_exit"] != 0


def test_a_mask_without_a_shared_group_is_refused(tmp_path: Path) -> None:
    def mutate(document: dict) -> None:
        for entry in masks_of(document):
            entry.pop("shared_group", None)

    pair = fixture_pair(tmp_path, "nogroup", mutate_document=mutate)
    record = evidence(*pair, BASE_CONFIG, 2, tmp_path / "nogroup-evidence.json")
    assert record["verified"] is False
    assert record["v3_exit"] != 0


def test_an_invalid_manifest_is_refused_before_anything_is_read(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text('{"format": "hpsi", "version": 3', encoding="utf-8")
    record = evidence(broken, BASE_CONTAINER, BASE_CONFIG, 2, tmp_path / "broken-evidence.json")
    assert record["verified"] is False
    assert record["failure"] == "manifest-invalid"


def test_a_verified_pair_can_still_fail_the_model_layer_count(tmp_path: Path) -> None:
    # This is the one refusal v3 cannot make: the profile describes two masks, and
    # only the model definition knows that six layers exist.
    record = fixture_evidence(tmp_path, expected=6)
    assert record["v3_exit"] == 0, "v3 has no opinion about how many layers the runtime expects"
    assert record["verified"] is False
    assert record["failure"] == "mask-absent"
    assert "requires 6" in record["detail"]


@pytest.mark.skipif(not PYTHIA_ARTIFACT.is_file(), reason="pinned Pythia-70M artifact is not present")
def test_the_six_real_masks_fail_the_layer_count_when_one_is_missing(tmp_path: Path) -> None:
    record = evidence(PYTHIA_DOCUMENT, PYTHIA_ARTIFACT, PYTHIA_CONFIG, 7, tmp_path / "seven.json")
    assert record["v3_exit"] == 0
    assert record["verified"] is False
    assert record["failure"] == "mask-absent"
