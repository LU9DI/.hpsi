"""Reproduction and integrity of the manifest v3 reference fixtures.

These tests answer one question: can everything frozen before the version 3
implementation be produced again from what is committed here? They never decide
whether a v3 document is *semantically* valid - that is the implementation's job
and the contract's subject. What they do check is that the frozen artifacts
reproduce byte for byte, that their recorded hashes are true, that the error-code
registry still matches the contract it claims to encode, and that the corpus
patches apply to the documents they name.

The corpus is a synthetic two-layer GPT-NeoX, so every byte here is reproducible
without a model download. The real Pythia document is reproducible from its
pinned configuration plus a table of per-tensor payload digests; when the pinned
166 MB Safetensors file happens to be present, the table is re-derived from it and
the document must come out identical.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / "tests" / "fixtures" / "manifest_v3"
CONTRACT = REPO / "docs" / "audits" / "2026-11-16-hpsi-p04l-manifest-v3-contract.md"
SMOLLM2_MANIFEST = REPO / "tests" / "fixtures" / "smollm2-135m-instruct.manifest.v2.json"
SEEDS = REPO / "fuzz" / "regressions" / "manifests"
SEED_CONTAINER = REPO / "fuzz" / "regressions" / "fuzz_ops_audit" / "seed_valid_provenance.hpsi"
PINNED_MODEL = Path("C:/Users/lucas/AppData/Local/Temp/hpsi-p04j-pythia70m/model.safetensors")

sys.path.insert(0, str(REPO / "tools"))
import audit_hpsi_container as hpsi  # noqa: E402


def load_generator():
    spec = importlib.util.spec_from_file_location(
        "manifest_v3_fixtures", REPO / "tools" / "manifest_v3_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# The synthetic corpus reproduces from the repository alone
# --------------------------------------------------------------------------


def test_the_synthetic_corpus_reproduces_byte_for_byte(tmp_path: Path, monkeypatch) -> None:
    module = load_generator()
    output = tmp_path / "corpus"
    output.mkdir()
    # cases.json é dado autorado (os códigos esperados são obrigação do contrato);
    # copiá-lo deixa o gerador atualizar apenas os hashes dos arquivos que ele produz.
    (output / "cases.json").write_bytes((FIXTURES / "corpus" / "cases.json").read_bytes())
    monkeypatch.setattr(module, "CORPUS", output)
    module.emit_synthetic()

    committed = sorted(path.name for path in (FIXTURES / "corpus").iterdir())
    produced = sorted(path.name for path in output.iterdir())
    assert produced == committed

    for name in committed:
        assert (output / name).read_bytes() == (FIXTURES / "corpus" / name).read_bytes(), name


def test_the_synthetic_documents_are_canonical(tmp_path: Path, monkeypatch) -> None:
    module = load_generator()
    for suffix in ("untied", "tied"):
        committed = (FIXTURES / "corpus" / f"manifest-{suffix}.json").read_bytes()
        document = json.loads(committed.decode("utf-8"))
        # Contract §12: indent one space, ASCII escapes, LF, no trailing newline.
        assert committed == json.dumps(document, indent=1, ensure_ascii=True).encode("utf-8")
        assert not committed.endswith(b"\n")


def test_the_tied_and_untied_documents_differ_where_the_policy_says() -> None:
    untied = read_json(FIXTURES / "corpus" / "manifest-untied.json")
    tied = read_json(FIXTURES / "corpus" / "manifest-tied.json")

    assert untied["absent"] == []
    assert tied["absent"] == [{"name": "embed_out.weight", "reason": "tied_embedding"}]

    untied_names = {item["name"] for item in untied["tensors"]}
    tied_names = {item["name"] for item in tied["tensors"]}
    assert "embed_out.weight" in untied_names
    assert "embed_out.weight" not in tied_names
    assert len(untied_names) == len(tied_names) + 1

    heads = [item for item in untied["tensors"] if item["name"] == "embed_out.weight"]
    assert heads[0]["tensor_role"] == ["output_embedding"]


# --------------------------------------------------------------------------
# The real document reproduces from the pinned configuration and digest table
# --------------------------------------------------------------------------


def test_the_real_document_reproduces_from_the_digest_table(tmp_path: Path, monkeypatch) -> None:
    module = load_generator()
    output = tmp_path / "real"
    output.mkdir()
    for name in ("config.json", "payload-digests.json"):
        (output / name).write_bytes((FIXTURES / "real-pythia70m" / name).read_bytes())
    monkeypatch.setattr(module, "REAL", output)
    module.emit_real(None)

    produced = (output / "manifest-v3.json").read_bytes()
    committed = (FIXTURES / "real-pythia70m" / "manifest-v3.json").read_bytes()
    assert produced == committed


@pytest.mark.skipif(not PINNED_MODEL.exists(), reason="the pinned Pythia model is not present")
def test_the_real_document_matches_the_pinned_model(tmp_path: Path, monkeypatch) -> None:
    module = load_generator()
    assert module.sha256_file(PINNED_MODEL) == module.MODEL_SHA256

    output = tmp_path / "real"
    output.mkdir()
    for name in ("config.json", "payload-digests.json"):
        (output / name).write_bytes((FIXTURES / "real-pythia70m" / name).read_bytes())
    monkeypatch.setattr(module, "REAL", output)
    # emit_real recomputes every digest from the model and refuses on any mismatch.
    module.emit_real(PINNED_MODEL)

    assert (output / "manifest-v3.json").read_bytes() == (
        FIXTURES / "real-pythia70m" / "manifest-v3.json"
    ).read_bytes()


def test_the_real_document_describes_the_census_and_carries_no_weights() -> None:
    document = read_json(FIXTURES / "real-pythia70m" / "manifest-v3.json")
    entries = document["tensors"]

    assert document["version"] == 3
    assert document["architecture"]["fingerprint"] == "hpsi-fp/gpt_neox/1"
    assert len(entries) == 94
    assert sum(1 for item in entries if item["class"] == "mask") == 6
    assert sum(1 for item in entries if item["class"] == "constant") == 12
    assert sum(1 for item in entries if item["class"] == "bias") == 24
    assert sum(1 for item in entries if item["class"] == "norm") == 26
    assert sum(1 for item in entries if item["class"] == "matrix") == 24
    assert sum(1 for item in entries if item["class"] == "embedding_matrix") == 2

    # No weights: shapes are integer lists, identity is a digest, and the whole
    # document is smaller than a single 4 MiB mask payload.
    for item in entries:
        assert isinstance(item["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", item["sha256"])
        for dimension in item["shape"]:
            assert isinstance(dimension, int)
        assert "data" not in item and "payload" not in item
    assert (FIXTURES / "real-pythia70m" / "manifest-v3.json").stat().st_size < 64 * 1024

    table = read_json(FIXTURES / "real-pythia70m" / "payload-digests.json")
    assert sorted(table["digests"]) == sorted(item["name"] for item in entries)
    assert {item["name"]: item["sha256"] for item in entries} == table["digests"]


def test_the_real_document_records_the_pinned_provenance() -> None:
    document = read_json(FIXTURES / "real-pythia70m" / "manifest-v3.json")
    model = document["model"]
    assert model["id"] == "EleutherAI/pythia-70m-deduped"
    assert model["revision"] == "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"
    assert model["files"][0]["sha256"] == (
        "3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd"
    )
    assert model["files"][0]["bytes"] == 166_029_852
    config_file = document["architecture"]["config_file"]
    assert config_file["sha256"] == digest(FIXTURES / "real-pythia70m" / "config.json")
    assert config_file["bytes"] == 567


# --------------------------------------------------------------------------
# The fixtures agree with the contract they claim to implement
# --------------------------------------------------------------------------


def contract_text() -> str:
    return CONTRACT.read_text(encoding="utf-8")


def test_the_error_code_registry_matches_the_contract() -> None:
    text = contract_text()
    declared = {}
    for match in re.finditer(r"^\| `(v3\.[a-z0-9_.]+)` \| (.+?) \|", text, re.M):
        code, first = match.group(1), match.group(2).strip()
        plane = code.split(".")[1]
        declared[code] = (plane, first)

    registry = read_json(FIXTURES / "error-codes.json")
    registered = {item["code"]: item for item in registry["codes"]}

    assert sorted(registered) == sorted(declared), "the registry and the contract disagree on codes"
    assert registry["total"] == len(declared) == 56

    for code, (plane, first) in declared.items():
        entry = registered[code]
        assert entry["plane"] == plane
        assert entry["test_id"] == f"T/{code}"
        if plane == "schema":
            assert entry["severity"] == "violation"
            assert entry["exit_code"] == 2
        elif "violação/finding" in first:
            assert entry["severity"] == "violation", code
            assert entry["downgradable_to_finding"] is True, code
        elif "achado" in first:
            assert entry["severity"] == "finding", code
            assert entry["exit_code"] == 0, code
        else:
            assert entry["severity"] == "violation", code

    assert sum(1 for item in registry["codes"] if item["downgradable_to_finding"]) == 2
    assert len({item["test_id"] for item in registry["codes"]}) == len(registered)


def test_the_documents_use_only_the_vocabulary_the_contract_defines() -> None:
    text = contract_text()
    root_keys = {"format", "version", "model", "architecture", "rules", "provenance", "absent", "tensors"}
    assert all(f"| `{key}` |" in text for key in root_keys)

    section = text.split("### 4.1 `class`", 1)[1].split("### 4.2", 1)[0]
    classes = set(re.findall(r"^\| `([a-z_]+)` \|", section, re.M))
    assert classes == {
        "matrix", "embedding_matrix", "norm", "bias", "mask", "constant", "auxiliary", "unknown"
    }, sorted(classes)
    assert "reservado" in section
    predicates = {"causal_mask_tril", "negative_infinity_scalar", "rope_inv_freq"}
    assert all(f"`{name}`" in text for name in predicates)

    for path in (
        FIXTURES / "real-pythia70m" / "manifest-v3.json",
        FIXTURES / "corpus" / "manifest-untied.json",
        FIXTURES / "corpus" / "manifest-tied.json",
    ):
        document = read_json(path)
        assert set(document) == root_keys, path.name
        assert set(document["architecture"]) == {
            "class", "model_type", "fingerprint", "config", "config_file"
        }, path.name
        assert document["rules"]["require_predicates"] is True, path.name
        for item in document["tensors"]:
            assert item["class"] in classes, f"{path.name}: {item['name']}"
            if "predicate" in item:
                assert item["predicate"]["kind"] in predicates, f"{path.name}: {item['name']}"


def test_the_frozen_predicate_references_match_the_document() -> None:
    """The document and the contract were written independently; the constants agree.

    The contract freezes the reference bytes of each predicate so that verification
    never has to call ``pow`` or a float library (P0-4L §7.2). Checking the manifest
    against those frozen bytes is therefore a real content check, not a shape check,
    and it needs no validator: it is arithmetic on two committed artifacts.
    """
    text = contract_text()
    document = read_json(FIXTURES / "real-pythia70m" / "manifest-v3.json")
    entries = {item["name"]: item for item in document["tensors"]}

    # rope_inv_freq: base 10000, dim 16, eight F16 values.
    block = re.search(
        r"bytes  = ((?:[0-9a-f]{2} ){15}[0-9a-f]{2})\s*\nsha256 = ([0-9a-f]{64})", text
    )
    assert block, "the contract no longer records the frozen rope reference"
    frozen_bytes = bytes.fromhex(block.group(1).replace(" ", ""))
    frozen_sha = block.group(2)
    assert hashlib.sha256(frozen_bytes).hexdigest() == frozen_sha
    assert len(frozen_bytes) == 8 * 2

    inv_freq = [item for name, item in entries.items() if name.endswith("rotary_emb.inv_freq")]
    assert len(inv_freq) == 6
    for item in inv_freq:
        assert item["predicate"] == {"kind": "rope_inv_freq", "base": 10000.0, "dim": 16}
        assert item["dtype"] == "F16" and item["shape"] == [8]
        assert item["sha256"] == frozen_sha

    # negative_infinity_scalar: the exact F16 bits, not a computed value.
    assert "F16` `0xFC00`" in text
    negative_infinity = hashlib.sha256(bytes.fromhex("00fc")).hexdigest()
    masked_bias = [item for name, item in entries.items() if name.endswith("masked_bias")]
    assert len(masked_bias) == 6
    for item in masked_bias:
        assert item["predicate"] == {"kind": "negative_infinity_scalar"}
        assert item["dtype"] == "F16" and item["shape"] == []
        assert item["sha256"] == negative_infinity

    # causal_mask_tril: one digest over six byte-identical copies.
    assert "83dd5f1a" in text
    masks = [item for item in document["tensors"] if item["class"] == "mask"]
    assert len(masks) == 6
    assert len({item["sha256"] for item in masks}) == 1
    assert masks[0]["sha256"].startswith("83dd5f1a")
    assert masks[0]["shape"] == [1, 1, 2048, 2048] and masks[0]["dtype"] == "U8"


# --------------------------------------------------------------------------
# The corpus patches apply to the documents they name
# --------------------------------------------------------------------------

ORDER_FOR_PATCH = {"replace": 0, "remove": 1, "add": 2}


def apply_patch(document: dict, patch: list, placeholders: dict, source: Path) -> dict:
    """RFC 6902 subset: replace, remove, add. Enough for the frozen corpus."""
    document = copy.deepcopy(document)

    def source_digest(named: str) -> str:
        name = placeholders[named]
        header_len = int.from_bytes(source.read_bytes()[:8], "little")
        raw = source.read_bytes()
        header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
        begin, end = header[name]["data_offsets"]
        return hashlib.sha256(raw[8 + header_len + begin : 8 + header_len + end]).hexdigest()

    def resolve(value, path: str):
        if isinstance(value, str):
            if value == "<recompute-from-source>":
                named = re.search(r"<([a-z_]+)>", path).group(1)
                return source_digest(f"<{named}>")
            match = re.fullmatch(r"<copy-of-(.+)>", value)
            if match:
                target = placeholders[f"<{match.group(1)}>"]
                return copy.deepcopy(next(i for i in document["tensors"] if i["name"] == target))
            return placeholders.get(value, value)
        if isinstance(value, dict):
            return {key: resolve(item, path) for key, item in value.items()}
        if isinstance(value, list):
            return [resolve(item, path) for item in value]
        return value

    for operation in sorted(patch, key=lambda item: ORDER_FOR_PATCH[item["op"]]):
        path = operation["path"]
        declared_path = path
        for placeholder, name in placeholders.items():
            if placeholder in path:
                index = next(
                    position
                    for position, item in enumerate(document["tensors"])
                    if item["name"] == name
                )
                path = path.replace(f"tensors/{placeholder}", f"tensors/{index}")
        parts = [part for part in path.split("/") if part]
        node = document
        for part in parts[:-1]:
            node = node[int(part)] if isinstance(node, list) else node[part]
        key = parts[-1]
        value = resolve(operation.get("value"), declared_path)
        if operation["op"] == "replace":
            if isinstance(node, list):
                node[int(key)] = value
            else:
                node[key] = value
        elif operation["op"] == "remove":
            if isinstance(node, list):
                del node[int(key)]
            else:
                node.pop(key)
        else:
            if isinstance(node, list) and key == "-":
                node.append(value)
            elif isinstance(node, list):
                node.insert(int(key), value)
            else:
                node[key] = value
    return document


def test_every_corpus_patch_applies_to_its_base_document() -> None:
    cases = read_json(FIXTURES / "corpus" / "cases.json")
    placeholders = cases["placeholders"]
    assert len(cases["cases"]) == 16
    assert sorted(cases["summary"]["distinct_codes"]) == cases["summary"]["distinct_codes"]
    assert len(cases["summary"]["distinct_codes"]) == 14

    for case in cases["cases"]:
        base = read_json(FIXTURES / case["base_document"])
        source = FIXTURES / case["source"]
        assert source.exists(), case["id"]
        if case["mutation"] is None:
            continue
        mutated = apply_patch(base, case["mutation"], placeholders, source)
        assert mutated != base, case["id"]
        # A patch must never invent a tensor name: the identity of an entry is its
        # name, and the profile would attribute the invention to the architecture.
        base_names = {item["name"] for item in base["tensors"]}
        assert {item["name"] for item in mutated["tensors"]} <= base_names, case["id"]


def test_the_corpus_case_hashes_match_the_files_they_name() -> None:
    cases = read_json(FIXTURES / "corpus" / "cases.json")
    for section in ("sources", "documents"):
        for name, record in cases[section].items():
            target = FIXTURES / "corpus" / name
            assert record["bytes"] == target.stat().st_size, name
            assert record["sha256"] == digest(target), name


def test_the_byte_hashed_fixtures_are_pinned_to_lf() -> None:
    """A fixture whose digest is over file bytes must not depend on the checkout.

    P0-4H lost an afternoon to a manifest whose digest changed between blob and
    working tree. The rule that prevents it is an attribute, so the attribute is
    tested here rather than trusted: every file whose digest is recorded anywhere
    in this directory must be declared ``text eol=lf`` (or ``-text``) first.
    """
    inventory = read_json(FIXTURES / "inventory.json")
    paths = [record["path"] for record in inventory["fixtures"]]
    cases = read_json(FIXTURES / "corpus" / "cases.json")
    paths += [f"tests/fixtures/manifest_v3/corpus/{name}" for name in cases["sources"]]
    paths += [f"tests/fixtures/manifest_v3/corpus/{name}" for name in cases["documents"]]
    paths += [f"fuzz/regressions/manifests/{seed['name']}" for seed in
              read_json(FIXTURES / "golden" / "manifest-seeds.json")["seeds"]]
    paths += ["tests/fixtures/smollm2-135m-instruct.manifest.v2.json",
              "tests/fixtures/manifest_rules_cases.json"]
    paths = sorted(set(paths))

    if not (REPO / ".git" ).exists():
        pytest.skip("not a git checkout")
    result = subprocess.run(
        ["git", "check-attr", "--stdin", "text", "eol"],
        # bytes, não texto: no Windows o subprocess converte nova-linha em CR-LF no
        # stdin e o git passaria a ver caminhos com CR, que não casam com padrão nenhum.
        input=("\n".join(paths)).encode("utf-8"), capture_output=True, cwd=str(REPO),
    )
    if result.returncode != 0:
        pytest.skip("git check-attr is unavailable")

    attributes = {}
    for line in result.stdout.decode("utf-8").splitlines():
        name, attribute, value = line.rsplit(": ", 2)
        attributes.setdefault(name, {})[attribute] = value

    for path in paths:
        declared = attributes.get(path, {})
        pinned = declared.get("eol") == "lf" or declared.get("text") == "unset"
        assert pinned, f"{path}: {declared}"


# --------------------------------------------------------------------------
# The golden baselines still reproduce
# --------------------------------------------------------------------------


def test_the_fixture_inventory_is_true() -> None:
    inventory = read_json(FIXTURES / "inventory.json")
    assert inventory["fixtures"], "the inventory is empty"
    for record in inventory["fixtures"]:
        path = REPO / record["path"]
        assert path.exists(), record["path"]
        assert record["bytes"] == path.stat().st_size, record["path"]
        assert record["sha256"] == digest(path), record["path"]

    listed = {record["path"] for record in inventory["fixtures"]}
    present = {
        str(path.relative_to(REPO)).replace("\\", "/")
        for path in FIXTURES.rglob("*")
        if path.is_file() and path.name != "inventory.json"
    }
    assert listed == present, "the inventory does not describe every fixture exactly once"


def test_the_smollm2_expectations_still_reproduce() -> None:
    golden = read_json(FIXTURES / "golden" / "smollm2-v2.json")
    oracle = hpsi.ArchitectureOracle.load(SMOLLM2_MANIFEST)

    expected = golden["python_oracle"]["expectations"]
    assert len(expected) == 211
    assert sorted(oracle.expectations) == sorted(expected)
    for name, record in expected.items():
        observed = oracle.expectations[name]
        assert list(observed.get("tensor_roles") or []) == record["roles"], name
        assert observed.get("effective_orientation") == record["effective_orientation"], name
        assert observed.get("index_axis") == record["index_axis"], name
        shape = record["source_shape"]
        assert list(observed.get("source_shape") or []) == list(shape), name

    assert golden["parity"]["divergences"] == []
    assert golden["inputs"]["manifest"]["head_blob_sha256"] == digest(
        SMOLLM2_MANIFEST
    ) or golden["inputs"]["manifest"]["worktree_differs_from_head"]


def test_the_rules_cases_match_the_golden_capture() -> None:
    golden = read_json(FIXTURES / "golden" / "manifest-rules-cases.json")
    fixture = read_json(REPO / "tests" / "fixtures" / "manifest_rules_cases.json")
    assert golden["cases"] == fixture["cases"]
    assert golden["summary"]["cases"] == len(fixture["cases"]) == 18
    assert golden["summary"]["severities"] == ["finding", "violation"]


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


@pytest.mark.skipif(RUST_CLI is None or not SEED_CONTAINER.exists(), reason="Rust CLI not built")
def test_the_seed_verdicts_still_reproduce() -> None:
    golden = read_json(FIXTURES / "golden" / "manifest-seeds.json")
    assert len(golden["seeds"]) == 15

    for seed in golden["seeds"]:
        path = SEEDS / seed["name"]
        assert path.exists(), seed["name"]
        # O golden registra as duas formas (árvore de trabalho e blob em LF) porque
        # a conversão de fim de linha do checkout não é conteúdo; `.gitattributes`
        # fixa LF como forma canônica e o digest canônico é o que vale fora do Windows.
        raw = path.read_bytes()
        canonical = raw.replace(b"\r\n", b"\n")
        assert hashlib.sha256(canonical).hexdigest() == seed["head_blob_sha256"], seed["name"]
        assert {hashlib.sha256(raw).hexdigest(), hashlib.sha256(canonical).hexdigest()} == {
            seed["sha256"], seed["head_blob_sha256"]
        }, seed["name"]

        rust = subprocess.run(
            [str(RUST_CLI), "inspect", str(SEED_CONTAINER), "--architecture", str(path)],
            capture_output=True,
            text=True,
            cwd=str(REPO),
        )
        accepted = "role resolution summary:" in rust.stdout
        assert accepted == seed["rust"]["accepted"], seed["name"]

        try:
            hpsi.ArchitectureOracle.load(path)
            python_accepted = True
        except hpsi.HpsiFormatError:
            python_accepted = False
        assert python_accepted == seed["python"]["accepted"], seed["name"]
        assert seed["verdict_parity"] is True, seed["name"]

    assert golden["summary"]["accepted"] == 6
    assert golden["summary"]["rejected"] == 9
