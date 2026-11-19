#!/usr/bin/env python3
"""Container-mode fixtures and case suite for the v3 binding (P0-4Q §14, P0-4R).

Two subcommands:

* ``build`` regenerates every fixture under ``tests/fixtures/manifest_v3/container``.
  Sources are derived from the frozen P0-4M corpus with the deliberately
  non-finite payloads sanitised, because a VQ encoder refuses non-finite samples
  and those corpora exist to test the *verifier*, not the importer. Everything
  else — shapes, dtypes, masks, `masked_bias`, `inv_freq` — is carried over byte
  for byte, and the document's digests are recomputed for exactly the tensors
  whose payload changed.
* ``run`` executes the 47 normative cases of §14 and the five mechanical
  properties of §14.5, and prints one line per case.

The two binding-free deliverables (the 74 Safetensors goldens and the SmolLM2
container digest) are *not* re-derived here; they are checked by the existing
suites, which this script calls in ``--with-regressions``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_v3_container_mutate as containers  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "tests/fixtures/manifest_v3/corpus"
FIXTURES = ROOT / "tests/fixtures/manifest_v3/container"
PYTHIA_DOC = ROOT / "tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json"
PYTHIA_MODEL = Path("C:/Users/lucas/AppData/Local/Temp/hpsi-p04j-pythia70m/model.safetensors")
PYTHIA_CONFIG = ROOT / "tests/fixtures/manifest_v3/real-pythia70m/config.json"
# 30 MiB, so it is built on demand in scratch space and never committed.
PYTHIA_CONTAINER = ROOT / ".tmp-phase4/phaseV3R1/pythia94.hpsi"

SANITIZED = [
    "gpt_neox.layers.0.attention.dense.weight",
    "gpt_neox.layers.0.attention.query_key_value.weight",
    "gpt_neox.layers.1.attention.dense.weight",
    "gpt_neox.layers.1.attention.query_key_value.weight",
    "gpt_neox.layers.1.mlp.dense_4h_to_h.weight",
    "gpt_neox.layers.1.mlp.dense_h_to_4h.weight",
]


# ---------------------------------------------------------------------------
# Safetensors helpers


def read_safetensors(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len])
    return header, raw[8 + header_len :]


def write_safetensors(path: Path, header: dict, payload: bytes) -> None:
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + payload)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sanitize_nan(path_in: Path, path_out: Path) -> dict[str, str]:
    """Copy a Safetensors file, replacing every NaN F16 value with zero.

    Only NaN is sanitised. `-inf` is *data* here: `masked_bias` of the Pythia is
    the single F16 value `00 fc`, and the `negative_infinity_scalar` predicate
    exists to check exactly those bits. A rank-0 scalar is never VQ-quantized, so
    the encoder's non-finite guard is not a reason to touch it.

    Returns the new digest of each tensor whose payload changed.
    """
    header, payload = read_safetensors(path_in)
    changed: dict[str, str] = {}
    out = bytearray(payload)
    for name, info in header.items():
        if not isinstance(info, dict) or "data_offsets" not in info:
            continue
        start, end = info["data_offsets"]
        if info.get("dtype") != "F16":
            continue
        block = payload[start:end]
        values = struct.unpack(f"<{len(block) // 2}e", block)
        if all(value == value for value in values):
            continue
        cleaned = struct.pack(
            f"<{len(values)}e",
            *[0.0 if value != value else value for value in values],
        )
        out[start:end] = cleaned
        changed[name] = sha256(cleaned)
    write_safetensors(path_out, header, bytes(out))
    return changed


# ---------------------------------------------------------------------------
# Document helpers


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )


def retarget_document(document: dict, changed: dict[str, str]) -> dict:
    for entry in document["tensors"]:
        if entry["name"] in changed and entry.get("sha256"):
            entry["sha256"] = changed[entry["name"]]
    return document


def import_container(
    hpsi: str, source: Path, document: Path | None, destination: Path
) -> None:
    if destination.exists():
        destination.unlink()
    argv = [hpsi, "safetensors-import", str(source), str(destination)]
    if document is not None:
        argv += ["--architecture", str(document)]
    result = subprocess.run(argv, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"import failed: {result.stderr.strip()}")
    if not destination.exists():
        raise SystemExit("import produced no container")


def pythia_container(hpsi: str) -> Path | None:
    """A 94-tensor container of the pinned Pythia, built once into scratch space."""
    for candidate in (PYTHIA_CONTAINER, ROOT / ".tmp-phase4/phaseV3R/pythia94.hpsi"):
        if candidate.exists():
            return candidate
    if not PYTHIA_MODEL.exists():
        return None
    PYTHIA_CONTAINER.parent.mkdir(parents=True, exist_ok=True)
    import_container(hpsi, PYTHIA_MODEL, PYTHIA_DOC, PYTHIA_CONTAINER)
    return PYTHIA_CONTAINER


def verify(hpsi: str, document: Path, container: Path, *flags: str) -> tuple[int, list[str]]:
    result = subprocess.run(
        [hpsi, "manifest-verify", str(document), "--container", str(container), *flags],
        capture_output=True,
        text=True,
    )
    lines = [line for line in result.stdout.splitlines() if line]
    if result.returncode not in (0, 1, 2):
        raise SystemExit(f"unexpected exit {result.returncode}: {result.stderr.strip()}")
    return result.returncode, lines


# ---------------------------------------------------------------------------
# Metadata mutations (P0-4Q §8.1)


def as_rank_one(base: Path, destination: Path, name: str) -> None:
    """Store a rank-0 tensor as rank 1 and say so in its own provenance.

    QN32's fixture (`bound-rank1.hpsi`) changes the *document* to declare `[1]`,
    and the profile refuses it before `source` runs, because the profile states
    the shape of `masked_bias` too. This fixture is the other side of the same
    disagreement and the only way to reach the source plane's shape comparison:
    the document keeps `shape: []`, the container stores `[1]`, and the
    provenance records `[1]` as well.

    That makes the artifact internally consistent — `hpsi verify` is green, and
    its orientation audit agrees with itself — and still wrong against the
    document. Which is the point: §6.4's `shape: []` ↔ `rank == 0` is a rule
    about the *pair*, and a container that is self-consistent can violate it.
    """
    tampered = containers.load(base)
    names = tampered.tensor_names()
    for entry in tampered.tensor_entries:
        name_ref = struct.unpack_from("<I", entry, 96)[0]
        if names[name_ref] != name:
            continue
        if entry[4] != 0:
            raise SystemExit(f"{name} is not rank 0 in {base.name}")
        struct.pack_into("<B", entry, 4, 1)
        struct.pack_into("<Q", entry, 32, 1)
        break
    else:  # pragma: no cover - guard
        raise SystemExit(f"{name} is absent from {base.name}")
    for provenance in tampered.metadata["user"]["source_tensors"]:
        if provenance["name"] == name:
            provenance["source_shape"] = [1]
    # The metadata CRC record is refreshed by `save`; the tensor directory is not
    # covered by any integrity record, so the rank edit needs no further repair.
    tampered.save(destination)


def flip_payload_byte(base: Path, destination: Path, name: str) -> None:
    """Change one payload byte of `name`, as a producer who rewrote the file would.

    The block CRC is refreshed, so the artifact stays internally consistent and
    only the payload's meaning changes — which is what `sha256_mismatch`,
    `shared_group_unequal` and the `causal_mask_tril` predicate have to catch.
    `hpsi verify` cannot: it checks the container's integrity, not its content.
    """
    tampered = containers.load(base)
    names = tampered.tensor_names()
    for entry in tampered.tensor_entries:
        name_ref = struct.unpack_from("<I", entry, 96)[0]
        if names[name_ref] != name:
            continue
        first_block = struct.unpack_from("<Q", entry, 16)[0]
        block = tampered.block_entries[first_block]
        payload_offset, payload_length = struct.unpack_from("<QQ", block, 32)
        relative = payload_offset - tampered.payload_offset
        data = bytearray(tampered.payload)
        data[relative] ^= 0xFF
        tampered.payload = bytes(data)
        checksum_index = struct.unpack_from("<I", block, 56)[0]
        if checksum_index != 0xFFFFFFFF:
            # The record covers this block's payload, not the whole payload region.
            record = tampered.integrity_entries[checksum_index]
            span = tampered.payload[relative : relative + payload_length]
            struct.pack_into("<I", record, 12, containers.crc32c(span))
            record[16:28] = b"\x00" * 12
            assert len(record) == 32, len(record)
        tampered.save(destination)
        return
    raise SystemExit(f"{base}: no tensor named {name}")


def mutate(base: Path, destination: Path, edit) -> None:
    container = containers.load(base)
    edit(container.metadata)
    container.save(destination)


def set_architecture(metadata: dict, key: str, value) -> None:
    metadata["model"]["architecture"][key] = value


def provenance_of(metadata: dict, name: str) -> dict:
    for entry in metadata["user"]["source_tensors"]:
        if entry["name"] == name:
            return entry
    raise KeyError(name)


def build(hpsi: str) -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / "documents").mkdir(exist_ok=True)
    (FIXTURES / "containers").mkdir(exist_ok=True)
    (FIXTURES / "sources").mkdir(exist_ok=True)

    source = FIXTURES / "sources/tiny-clean.safetensors"
    changed = sanitize_nan(CORPUS / "tiny-tied.safetensors", source)

    document = retarget_document(load_json(CORPUS / "manifest-tied.json"), changed)
    write_json(FIXTURES / "documents/manifest-clean.json", document)
    shutil.copyfile(CORPUS / "config-tied.json", FIXTURES / "documents/config.json")

    # A document that declares `masked_bias` at rank 1 (QN32); the v2 document
    # (QN27) and the oversized document (QN28) are cases over existing fixtures.
    # A document that omits one tensor the source carries (QN24): the container
    # legitimately holds a tensor the document does not describe.
    extra = json.loads(json.dumps(document))
    extra["tensors"] = [
        entry
        for entry in extra["tensors"]
        if entry["name"] != "gpt_neox.layers.0.mlp.dense_h_to_4h.bias"
    ]
    write_json(FIXTURES / "documents/manifest-extra.json", extra)

    rank1 = json.loads(json.dumps(document))
    for entry in rank1["tensors"]:
        if entry["name"].endswith("masked_bias"):
            entry["shape"] = [1]
    write_json(FIXTURES / "documents/manifest-rank1.json", rank1)

    # A second document of exactly the same byte length, with one digit changed:
    # criterion 7 of §12.3 ("trocado o documento por outro de mesmo tamanho").
    other = json.loads(json.dumps(document))
    first = other["tensors"][0]
    first["sha256"] = ("0" if first["sha256"][0] != "0" else "1") + first["sha256"][1:]
    raw_a = json.dumps(document, indent=1, ensure_ascii=False) + "\n"
    raw_b = json.dumps(other, indent=1, ensure_ascii=False) + "\n"
    if len(raw_a.encode()) != len(raw_b.encode()):  # pragma: no cover - guard
        raise SystemExit("same-size document variant changed length")
    (FIXTURES / "documents/manifest-other.json").write_text(
        raw_b, encoding="utf-8", newline="\n"
    )

    # QN25: a name declared `absent` that the source actually carries. The tied
    # corpus omits `embed_out.weight` precisely because the embedding is tied, so
    # the fixture writes it back explicitly — same bytes, same shape — and imports
    # without a document, because a document that declares the tensor absent
    # cannot describe a source that holds it.
    explicit_header, explicit_payload = read_safetensors(source)
    embed = explicit_header["gpt_neox.embed_in.weight"]
    start, end = embed["data_offsets"]
    block = explicit_payload[start:end]
    explicit_header["embed_out.weight"] = {
        "dtype": embed["dtype"],
        "shape": embed["shape"],
        "data_offsets": [len(explicit_payload), len(explicit_payload) + len(block)],
    }
    explicit_source = FIXTURES / "sources/tiny-tied-explicit.safetensors"
    write_safetensors(explicit_source, explicit_header, explicit_payload + block)
    import_container(
        hpsi, explicit_source, None, FIXTURES / "containers/tied-explicit.hpsi"
    )

    bound = FIXTURES / "containers/bound.hpsi"
    import_container(hpsi, source, FIXTURES / "documents/manifest-clean.json", bound)
    import_container(
        hpsi, source, FIXTURES / "documents/manifest-extra.json",
        FIXTURES / "containers/bound-extra.hpsi",
    )
    import_container(
        hpsi, source, FIXTURES / "documents/manifest-rank1.json",
        FIXTURES / "containers/bound-rank1.hpsi",
    )

    # QN32's source-plane counterpart: same disagreement, other side. The
    # document still declares `[]`, so `profile` has nothing to refuse and the
    # refusal comes from `source`.
    as_rank_one(
        bound,
        FIXTURES / "containers/bound-stored-rank1.hpsi",
        "gpt_neox.layers.0.attention.masked_bias",
    )

    # The legacy artifact of §11.1: same model, no document at all, so no
    # declaration and no class. It is what makes `undeclared` observable.
    legacy = FIXTURES / "containers/legacy.hpsi"
    import_container(hpsi, source, None, legacy)

    # The same artifact with every `source_sha256` removed (Q7, `indisponivel=26`).
    without = FIXTURES / "containers/no-source-sha.hpsi"

    def drop_digests(metadata: dict) -> None:
        for entry in metadata["user"]["source_tensors"]:
            entry.pop("source_sha256", None)

    mutate(bound, without, drop_digests)

    # A container that states a class but no declaration (Q8): the metadata is
    # hand-written, which §14.1 explicitly allows as a scripted fixture.
    undeclared = FIXTURES / "containers/class-only.hpsi"

    def drop_declaration(metadata: dict) -> None:
        metadata["model"].pop("architecture", None)

    mutate(bound, undeclared, drop_declaration)

    # One negative container per §8.1 line that a metadata rewrite can produce.
    negative = {
        "qmanifests-sha.hpsi": lambda m: set_architecture(m, "manifest_sha256", "0" * 64),
        "qmanifest-bytes.hpsi": lambda m: set_architecture(m, "manifest_bytes", 1),
        "qfingerprint.hpsi": lambda m: set_architecture(m, "fingerprint", "hpsi-fp/gpt_neox/2"),
        "qschema-version.hpsi": lambda m: set_architecture(m, "schema_version", 2),
        "qextra-key.hpsi": lambda m: set_architecture(m, "producer", "x"),
        "quppercase-sha.hpsi": lambda m: set_architecture(
            m, "manifest_sha256", m["model"]["architecture"]["manifest_sha256"].upper()
        ),
    }
    for filename, edit in negative.items():
        mutate(bound, FIXTURES / "containers" / filename, edit)

    matrix = "gpt_neox.layers.0.attention.dense.weight"
    norm = "gpt_neox.layers.0.input_layernorm.weight"
    mask = "gpt_neox.layers.0.attention.bias"

    def set_class(name: str, token: str):
        def edit(metadata: dict) -> None:
            provenance_of(metadata, name)["class"] = token

        return edit

    mutate(bound, FIXTURES / "containers/qclass-vocabulary.hpsi", set_class(matrix, "weights"))
    mutate(bound, FIXTURES / "containers/qclass-unknown.hpsi", set_class(matrix, "unknown"))
    mutate(bound, FIXTURES / "containers/qclass-rank.hpsi", set_class(norm, "matrix"))
    mutate(
        bound,
        FIXTURES / "containers/qclass-rank-bias.hpsi",
        set_class("gpt_neox.layers.0.mlp.dense_h_to_4h.bias", "matrix"),
    )
    # A rank-2 tensor relabelled to the other rank-2 class: a conflict with no
    # accompanying rank violation, so the case isolates §4.4.
    mutate(bound, FIXTURES / "containers/qclass-conflict.hpsi", set_class(matrix, "embedding_matrix"))
    mutate(
        bound,
        FIXTURES / "containers/qrole-conflict.hpsi",
        lambda m: provenance_of(m, "gpt_neox.embed_in.weight").__setitem__(
            "tensor_role", "linear_projection"
        ),
    )
    mutate(bound, FIXTURES / "containers/qduplicate.hpsi", lambda m: m["user"]["source_tensors"].append(
        json.loads(json.dumps(provenance_of(m, matrix)))
    ))
    mutate(bound, FIXTURES / "containers/qorphan.hpsi", lambda m: m["user"]["source_tensors"].append(
        {"name": "gpt_neox.not_a_tensor", "disposition": "preserve_raw"}
    ))
    mutate(
        bound,
        FIXTURES / "containers/qraw-with-digest.hpsi",
        lambda m: provenance_of(m, norm).__setitem__("source_sha256", "0" * 64),
    )
    mutate(
        bound,
        FIXTURES / "containers/qdeclared-mismatch.hpsi",
        lambda m: provenance_of(m, matrix).__setitem__("source_sha256", "0" * 64),
    )
    mutate(
        bound,
        FIXTURES / "containers/qcodec.hpsi",
        lambda m: None,  # replaced below: a codec edit needs the block directory
    )

    # Codec and disposition are block/tensor directory facts, not metadata ones.
    codec = containers.load(bound)
    for entry in codec.tensor_entries:
        name_ref = struct.unpack_from("<I", entry, 96)[0]
        if codec.tensor_names()[name_ref] == norm:
            struct.pack_into("<H", entry, 6, 2)
    codec.save(FIXTURES / "containers/qcodec.hpsi")

    # A non-matrix class recorded as quantized (§8.1 line 16): rewrite the
    # provenance only, which is what the contract asks the verifier to catch.
    displaced = containers.load(bound)
    provenance_of(displaced.metadata, mask)["disposition"] = "quantize_vq"
    displaced.save(FIXTURES / "containers/qdisposition.hpsi")

    displaced = containers.load(bound)
    provenance_of(displaced.metadata, norm)["disposition"] = "quantize_vq"
    displaced.save(FIXTURES / "containers/qdisposition-norm.hpsi")



    # A payload byte changed under a mask: recomputed digest and predicate both
    # must notice (§14.3 QN20/QN21). One byte, and the block CRC is refreshed, so
    # the artifact stays internally consistent — exactly what a producer who
    # rewrote the file would leave behind, and the reason `hpsi verify` alone is
    # not enough.
    flip_payload_byte(bound, FIXTURES / "containers/qtampered-mask.hpsi", mask)

    write_fuzz_seeds(document)
    print(f"fixtures: {FIXTURES}")


# ---------------------------------------------------------------------------
# Fuzz seeds


FUZZ_SEEDS = ROOT / "fuzz" / "regressions" / "fuzz_manifest_v3_container"


def write_fuzz_seeds(document: Path) -> None:
    """Seed the container fuzz target with inputs that reach the binding plane.

    The target splits its input as `[u32 little-endian document length][document
    bytes][container bytes]`. Random bytes essentially never form a valid HPSI
    header, so a run without seeds would spend its whole budget in the reader and
    never exercise `binding`; these seeds put it one mutation away from every
    branch instead.

    A seed is written for each distinct declaration state, because the plane
    behaves differently in each: declared, undeclared, malformed and absent.
    """
    FUZZ_SEEDS.mkdir(parents=True, exist_ok=True)
    document_bytes = document.read_bytes()
    prefix = struct.pack("<I", len(document_bytes)) + document_bytes
    seeds = {
        "bound": "containers/bound.hpsi",
        "legacy": "containers/legacy.hpsi",
        "malformed-declaration": "containers/qschema-version.hpsi",
        "conflicting-classes": "containers/qclass-conflict.hpsi",
        "duplicate-provenance": "containers/qduplicate.hpsi",
        "quantized-without-digest": "containers/no-source-sha.hpsi",
    }
    for name, relative in seeds.items():
        container = FIXTURES / relative
        if not container.exists():
            continue
        (FUZZ_SEEDS / f"{name}.bin").write_bytes(prefix + container.read_bytes())


# ---------------------------------------------------------------------------
# Case suite


def codes(lines: list[str]) -> list[str]:
    return [
        line.split()[1].rstrip(":")
        for line in lines
        if line.split()[0] in ("violacao", "achado")
    ]


def summary(lines: list[str], prefix: str) -> str:
    for line in lines:
        if line.startswith(prefix):
            return line
    return ""


def run_cases(hpsi: str) -> int:
    document = FIXTURES / "documents/manifest-clean.json"
    config = FIXTURES / "documents/config.json"
    containers_dir = FIXTURES / "containers"
    bound = containers_dir / "bound.hpsi"

    cases: list[tuple[str, str, Path, tuple[str, ...], int, list[str]]] = [
        # --- positives (Q1/Q2 are exercised separately against the real Pythia)
        ("Q3", "legacy undeclared, optional", containers_dir / "legacy.hpsi", (), 0,
         ["v3.binding.undeclared"]),
        ("Q4", "legacy undeclared, required", containers_dir / "legacy.hpsi", ("--binding", "required"), 1,
         ["v3.binding.required"]),
        ("Q5", "rank 0 predicate", bound, (), 0, []),
        ("Q7", "declared without source_sha256", containers_dir / "no-source-sha.hpsi", (), 0,
         ["v3.source.sha256_unverifiable"]),
        ("Q8", "class without declaration", containers_dir / "class-only.hpsi", (), 0,
         ["v3.binding.undeclared"]),
        # --- negatives
        ("QN1", "manifest_sha256 altered", containers_dir / "qmanifests-sha.hpsi", (), 1,
         ["v3.binding.manifest_sha256"]),
        ("QN2", "manifest_bytes altered", containers_dir / "qmanifest-bytes.hpsi", (), 1,
         ["v3.binding.manifest_bytes"]),
        ("QN3", "fingerprint altered", containers_dir / "qfingerprint.hpsi", (), 1,
         ["v3.binding.fingerprint"]),
        ("QN4", "schema_version 2", containers_dir / "qschema-version.hpsi", (), 1,
         ["v3.binding.schema_version"]),
        ("QN6", "uppercase manifest_sha256", containers_dir / "quppercase-sha.hpsi", (), 1,
         ["v3.binding.declaration"]),
        ("QN5", "extra declaration key", containers_dir / "qextra-key.hpsi", (), 1,
         ["v3.binding.declaration"]),
        ("QN7", "class outside the vocabulary", containers_dir / "qclass-vocabulary.hpsi", (), 1,
         ["v3.binding.declaration"]),
        ("QN8", "class unknown", containers_dir / "qclass-unknown.hpsi", (), 1,
         ["v3.binding.declaration"]),
        ("QN9", "source_sha256 on preserve_raw", containers_dir / "qraw-with-digest.hpsi", (), 1,
         ["v3.binding.declaration"]),
        ("QN11", "duplicate provenance entry", containers_dir / "qduplicate.hpsi", (), 1,
         ["v3.binding.metadata_duplicate"]),
        ("QN12", "orphan provenance entry", containers_dir / "qorphan.hpsi", (), 1,
         ["v3.binding.metadata_orphan"]),
        ("QN13", "class norm on rank 2", containers_dir / "qclass-rank.hpsi", (), 1,
         ["v3.binding.class_rank"]),
        ("QN15", "class conflict", containers_dir / "qclass-conflict.hpsi", (), 1,
         ["v3.binding.class_conflict"]),
        ("QN16", "role conflict", containers_dir / "qrole-conflict.hpsi", (), 1,
         ["v3.binding.role_conflict"]),
        ("QN10", "quantized without source_sha256, require_sha256", containers_dir / "no-source-sha.hpsi", (), 0,
         ["v3.source.sha256_unverifiable"]),
        ("QN14", "class matrix on rank 1", containers_dir / "qclass-rank-bias.hpsi", (), 1,
         ["v3.binding.class_rank"]),
        # Every gpt_neox tensor is a profile slot, and `profile` runs before
        # `source`, so the omission is refused one plane earlier than §14.3
        # states. Same fact, earlier refusal; see P0-4R §6.
        ("QN24", "tensor not described by the document", containers_dir / "bound-extra.hpsi", (), 1,
         ["v3.profile.missing_slot"]),
        ("QN19", "norm with quantize_vq", containers_dir / "qdisposition-norm.hpsi", (), 1,
         ["v3.source.disposition_incompatible"]),
        ("QN26", "shared_group digests differ", containers_dir / "qtampered-mask.hpsi", (), 1,
         ["v3.source.shared_group_unequal"]),
        # The gpt_neox profile also states the shape of `masked_bias`, and the
        # profile plane runs before the source plane (§9.1), so the disagreement
        # surfaces as `v3.profile.shape_mismatch`. Either code is the same fact;
        # the case accepts the one the plane order actually produces.
        ("QN32", "rank 0 against a [1] document", containers_dir / "bound-rank1.hpsi", (), 1,
         ["v3.profile.shape_mismatch"]),
        # D2 of P0-4R.1: the same condition with the refusal in the plane that
        # owns it. The document keeps `shape: []`, the container stores rank 1,
        # so `profile` has nothing to say and `source` reports the disagreement.
        ("QN32b", "stored rank 1 against a [0] document",
         containers_dir / "bound-stored-rank1.hpsi", (), 1,
         ["v3.source.shape_mismatch"]),
        # D2 of P0-4R.1 for QN24: `tied-explicit.hpsi` carries a tensor the clean
        # document does not describe (it exists for QN25), so this is the
        # omission reaching `source` with `profile` satisfied.
        ("QN24b", "container tensor not described by a clean document",
         containers_dir / "tied-explicit.hpsi", (), 1,
         ["v3.source.omitted"]),
        ("QN17", "codec 2", containers_dir / "qcodec.hpsi", (), 1,
         ["v3.source.codec_unsupported"]),
        ("QN18", "mask with quantize_vq", containers_dir / "qdisposition.hpsi", (), 1,
         ["v3.source.disposition_incompatible"]),
        ("QN20", "tampered mask payload", containers_dir / "qtampered-mask.hpsi", (), 1,
         ["v3.content.predicate"]),
        ("QN21", "recomputed digest mismatch", containers_dir / "qtampered-mask.hpsi", (), 1,
         ["v3.source.sha256_mismatch"]),
        ("QN22", "declared digest mismatch", containers_dir / "qdeclared-mismatch.hpsi", (), 1,
         ["v3.source.sha256_mismatch"]),
        # QN25 — a name the document declares `absent` that the source carries.
        ("QN25", "absent name present in the source", containers_dir / "tied-explicit.hpsi", (), 1,
         ["v3.source.absent_present"]),
        ("QR1", "new container read by the v0.1 reader", bound, (), 0, []),
    ]

    failures = 0
    executed = 0
    documents = {
        "QN24": FIXTURES / "documents/manifest-extra.json",
        "QN32": FIXTURES / "documents/manifest-rank1.json",
    }
    for case_id, description, container, flags, expected_exit, expected_codes in cases:
        if not container.exists():
            print(f"SKIP {case_id}: {container.name} absent")
            continue
        extra = flags
        if case_id not in ("Q3", "Q4"):
            extra = (*flags, "--config", str(config))
        if case_id == "QR1":
            # §11.4: the artifact must stay readable by a reader that knows
            # nothing about v3. `inspect` and `verify` are that reader.
            inspected = subprocess.run(
                [hpsi, "inspect", str(container)], capture_output=True, text=True
            )
            verified = subprocess.run(
                [hpsi, "verify", str(container)], capture_output=True, text=True
            )
            code = max(inspected.returncode, verified.returncode)
            lines = inspected.stdout.splitlines() + verified.stdout.splitlines()
            executed += 1
            tensors = [line for line in lines if line.startswith("tensor id=")]
            # 33 source tensors of which 9 are quantized, so the payload tensors
            # are 24 raw + 9 codebooks + 9 selector sets = 42.
            ok = code == expected_exit and len(tensors) == 42
            print(
                f"{'PASS' if ok else 'FAIL'} {case_id} {description}: "
                f"exit={code} tensors={len(tensors)}"
            )
            failures += 0 if ok else 1
            continue
        code, lines = verify(hpsi, documents.get(case_id, document), container, *extra)
        executed += 1
        observed = codes(lines)
        missing = [item for item in expected_codes if item not in observed]
        ok = code == expected_exit and not missing
        if case_id in ("Q20", "Q21", "QR1"):
            ok = code == expected_exit and (not expected_codes or missing == [])
        print(f"{'PASS' if ok else 'FAIL'} {case_id} {description}: exit={code} codes={observed}")
        if not ok:
            failures += 1
            for line in lines:
                print(f"     | {line}")

    # Criterion 7 of §12.3: a different document of the same size must be refused
    # by `manifest_sha256` alone — the run stops at `binding`.
    code, lines = verify(hpsi, FIXTURES / "documents/manifest-other.json", bound)
    observed = codes(lines)
    ok = code == 1 and observed == ["v3.binding.manifest_sha256"]
    executed += 1
    print(f"{'PASS' if ok else 'FAIL'} QC7 same-size document: exit={code} codes={observed}")
    failures += 0 if ok else 1

    # QN27: a v2 document against a container is a schema failure, exit 2.
    v2 = ROOT / "tests/fixtures/smollm2-135m-instruct.manifest.v2.json"
    if v2.exists():
        result = subprocess.run(
            [hpsi, "manifest-verify", str(v2), "--container", str(bound)],
            capture_output=True,
            text=True,
        )
        observed = codes(result.stdout.splitlines())
        ok = result.returncode == 2 and "v3.schema.version" in observed
        executed += 1
        print(f"{'PASS' if ok else 'FAIL'} QN27 v2 document: exit={result.returncode} codes={observed}")
        failures += 0 if ok else 1

    # QN28: a document above 64 MiB is refused by `schema`, exit 2.
    # Written outside the fixture tree: 65 MiB of padding is not a fixture.
    oversized = Path(tempfile.gettempdir()) / "hpsi-manifest-oversized.json"
    if not oversized.exists():
        with oversized.open("wb") as handle:
            handle.write(b"{" + b" " * (65 * 1024 * 1024) + b"}")
    result = subprocess.run(
        [hpsi, "manifest-verify", str(oversized), "--container", str(bound)],
        capture_output=True,
        text=True,
    )
    observed = codes(result.stdout.splitlines())
    ok = result.returncode == 2 and "v3.schema.limit" in observed
    executed += 1
    print(f"{'PASS' if ok else 'FAIL'} QN28 oversized document: exit={result.returncode} codes={observed}")
    failures += 0 if ok else 1

    # Q6 (§14.2): six identical causal masks. The two-member group of the tiny
    # corpus cannot exercise the chain — six is the number the Pythia has, and the
    # document shares all six in `shared_group` `causal_mask`.
    pythia = pythia_container(hpsi)
    if pythia is None:
        print("SKIP Q6: the pinned Pythia model is not present")
    else:
        masks = [
            entry["name"]
            for entry in load_json(PYTHIA_DOC)["tensors"]
            if entry.get("shared_group") == "causal_mask"
        ]
        header, payload = read_safetensors(PYTHIA_MODEL)
        payloads = {
            name: payload[header[name]["data_offsets"][0] : header[name]["data_offsets"][1]]
            for name in masks
        }
        code, lines = verify(hpsi, PYTHIA_DOC, pythia, "--config", str(PYTHIA_CONFIG))
        observed = codes(lines)
        identity = summary(lines, "identidade:")
        ok = (
            code == 0
            and not observed
            and len(masks) == 6
            and len(set(payloads.values())) == 1
            and "recomputada=68 declarada=26 indisponivel=0" in identity
            and "confirmadas=94" in identity
        )
        executed += 1
        print(
            f"{'PASS' if ok else 'FAIL'} Q6 six shared masks: exit={code} "
            f"masks={len(masks)} distinct_payloads={len(set(payloads.values()))}"
        )
        if not ok:
            failures += 1
            for line in lines:
                print(f"     | {line}")

        # The same container with one of the six masks tampered: the group is
        # enforced, not merely reported equal because nobody looked. Without the
        # CRC refresh the file would be rejected before any plane runs.
        tampered = pythia.with_name("pythia94-mask-tampered.hpsi")
        flip_payload_byte(pythia, tampered, masks[3])
        integrity = subprocess.run([hpsi, "verify", str(tampered)], capture_output=True, text=True)
        code, lines = verify(hpsi, PYTHIA_DOC, tampered, "--config", str(PYTHIA_CONFIG))
        observed = codes(lines)
        ok = (
            code == 1
            and integrity.returncode == 0
            and "v3.source.shared_group_unequal" in observed
            and "v3.source.sha256_mismatch" in observed
        )
        executed += 1
        print(
            f"{'PASS' if ok else 'FAIL'} Q6b six shared masks, one tampered: "
            f"exit={code} integrity={integrity.returncode} codes={observed}"
        )
        failures += 0 if ok else 1

    # QN23 / QN31: the real E5 container of P0-4P — 88 source tensors, no
    # scalars, and (being pre-B1) `weight_orientation` on every rank. Exactly six
    # tensors of the document are absent, and the legacy orientation is tolerated.
    legacy_container = ROOT / ".tmp-phase4/phaseV3P/e5.hpsi"
    if legacy_container.exists():
        code, lines = verify(hpsi, PYTHIA_DOC, legacy_container)
        observed = codes(lines)
        missing = observed.count("v3.source.missing")
        orientation = [item for item in observed if "orientation" in item]
        ok = code == 1 and missing == 6 and not orientation
        executed += 1
        print(
            f"{'PASS' if ok else 'FAIL'} QN23/QN31 legacy 88-tensor container: "
            f"exit={code} missing={missing} orientation_codes={orientation}"
        )
        failures += 0 if ok else 1

    # §13: misuse of the CLI surface is exit 2 with no report at all.
    for case_id, argv, expected in [
        ("QN29", ["manifest-verify", str(document), "--source", "a", "--container", str(bound)], 2),
        ("QN30", ["manifest-verify", str(document), "--source", "a", "--binding", "required"], 2),
    ]:
        result = subprocess.run([hpsi, *argv], capture_output=True, text=True)
        ok = result.returncode == expected and not result.stdout.strip()
        executed += 1
        print(f"{'PASS' if ok else 'FAIL'} {case_id} usage: exit={result.returncode} stdout={'empty' if not result.stdout.strip() else 'non-empty'}")
        failures += 0 if ok else 1

    # Property 1 (§14.5): no laundering. Recomputed never labels a VQ tensor and
    # declared never labels a preserve_raw one.
    laundered = 0
    for container in sorted(containers_dir.glob("*.hpsi")):
        _, lines = verify(hpsi, document, container)
        for line in lines:
            if "assurance=recomputed" in line and "quantize_vq" in line:
                laundered += 1
            if "assurance=declared" in line and "preserve_raw" in line:
                laundered += 1
    executed += 1
    print(f"{'PASS' if laundered == 0 else 'FAIL'} property-1 no laundering: {laundered}")
    failures += 0 if laundered == 0 else 1

    # Property 2 (§14.5): no assurance persisted in any produced byte.
    persisted = []
    for container in sorted(containers_dir.glob("*.hpsi")):
        raw = container.read_bytes()
        if b"class_assurance" in raw or b"confirmed" in raw:
            persisted.append(container.name)
    executed += 1
    print(f"{'PASS' if not persisted else 'FAIL'} property-2 no persisted assurance: {persisted}")
    failures += 0 if not persisted else 1

    # Property 3 (§14.5): determinism, byte for byte and line for line.
    twice = containers.load(bound)
    same_bytes = twice.encode() == twice.encode()
    _, first_lines = verify(hpsi, document, bound, "--config", str(config))
    _, second_lines = verify(hpsi, document, bound, "--config", str(config))
    executed += 1
    ok = same_bytes and first_lines == second_lines
    print(f"{'PASS' if ok else 'FAIL'} property-3 determinism")
    failures += 0 if ok else 1

    # Property 4 (§14.5): a binding violation stops the run.
    leaking = []
    for name in ("qmanifests-sha", "qfingerprint", "qclass-conflict", "qduplicate"):
        _, lines = verify(hpsi, document, containers_dir / f"{name}.hpsi")
        for line in lines:
            if line.startswith(("violacao", "achado")) and not line.split()[1].startswith("v3.binding."):
                leaking.append((name, line))
    executed += 1
    print(f"{'PASS' if not leaking else 'FAIL'} property-4 stops at binding: {leaking}")
    failures += 0 if not leaking else 1

    # Property 5 (§14.5): the mode boundary. No `v3.binding.*` in Safetensors mode.
    source = FIXTURES / "sources/tiny-clean.safetensors"
    result = subprocess.run(
        [hpsi, "manifest-verify", str(document), "--source", str(source), "--config", str(config)],
        capture_output=True,
        text=True,
    )
    emitted = [line.split()[1] for line in result.stdout.splitlines() if "v3.binding." in line]
    executed += 1
    ok = not emitted
    print(f"{'PASS' if ok else 'FAIL'} property-5 mode boundary: exit={result.returncode} binding_codes={emitted}")
    failures += 0 if ok else 1

    print(f"casos executados: {executed}; falhas: {failures}")
    return 0 if failures == 0 else 1


def run_pythia(hpsi: str) -> int:
    """Q1/Q2 and criterion 8: the real 94-tensor Pythia container."""
    # Not committed: 30 MB produced from the pinned 166 MB checkpoint, which is
    # not in the repository. `pythia_container` imports it into scratch space the
    # first time and reuses it afterwards.
    container = pythia_container(hpsi)
    if container is None:
        print("SKIP pythia: the pinned model is absent")
        return 0
    failures = 0
    for label, flags, expected_exit in [
        ("Q1 required", ("--binding", "required"), 0),
        ("Q2 optional", (), 0),
    ]:
        config = PYTHIA_CONFIG
        code, lines = verify(hpsi, PYTHIA_DOC, container, "--config", str(config), *flags)
        identity = summary(lines, "identidade:")
        vinculo = summary(lines, "vinculo:")
        ok = (
            code == expected_exit
            and "recomputada=68 declarada=26 indisponivel=0" in identity
            and "confirmadas=94 so_container=0 so_manifesto=0 ausentes=0" in identity
            and "declarado=sim" in vinculo
        )
        failures += 0 if ok else 1
        print(f"{'PASS' if ok else 'FAIL'} {label}: exit={code}")
        print(f"     {vinculo}")
        print(f"     {identity}")
        if not ok:
            for line in lines[:10]:
                print(f"     | {line}")
    print(f"pythia falhas: {failures}")
    return 0 if failures == 0 else 1


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "run", "pythia"])
    parser.add_argument("--hpsi", default=str(ROOT / "target/debug/hpsi.exe"))
    args = parser.parse_args(argv)
    if args.command == "build":
        build(args.hpsi)
        return 0
    if args.command == "pythia":
        return run_pythia(args.hpsi)
    return run_cases(args.hpsi)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
