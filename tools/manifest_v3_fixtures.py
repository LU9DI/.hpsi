#!/usr/bin/env python3
"""Deterministic producer of the manifest v3 reference fixtures.

This tool exists so that everything frozen before the version 3 implementation is
reproducible from the repository, not from a scratch directory. It produces only
documents and payloads; it deliberately contains **no validator**. Whether a
document means what it claims is decided by the contract (docs/audits/
2026-11-16-hpsi-p04l-manifest-v3-contract.md) and, later, by the implementation.

What it emits:

* ``real-pythia70m/`` — the version 3 document for EleutherAI/pythia-70m-deduped
  at revision e93a9faa, from the pinned ``config.json`` (567 bytes) and a table of
  per-tensor payload digests (94 SHA-256 values, no weights). When the 166 MB
  Safetensors file happens to be present, the digests are recomputed from it and
  the tool refuses to continue if they differ from the table.
* ``corpus/`` — a synthetic two-layer GPT-NeoX: two configurations, four
  Safetensors files (two honest, two deliberately forged) and two documents, in
  the canonical form of contract §12.
* ``inventory.json`` — size and SHA-256 of every fixture.

Canonical form (contract §12): UTF-8, LF, no trailing newline, ASCII escapes,
``json.dumps(indent=1)`` layout, fixed key order, tensors sorted by name bytes.

Usage::

    python tools/manifest_v3_fixtures.py real       # needs the digest table
    python tools/manifest_v3_fixtures.py synthetic
    python tools/manifest_v3_fixtures.py inventory
    python tools/manifest_v3_fixtures.py all
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / "tests" / "fixtures" / "manifest_v3"
REAL = FIXTURES / "real-pythia70m"
CORPUS = FIXTURES / "corpus"

FINGERPRINT = "hpsi-fp/gpt_neox/1"

# Order fixed by contract §12.4.
ROOT_KEYS = ("format", "version", "model", "architecture", "rules", "provenance", "absent", "tensors")
MODEL_KEYS = ("id", "revision", "license", "files")
FILE_KEYS = ("path", "bytes", "sha256")
ARCHITECTURE_KEYS = ("class", "model_type", "fingerprint", "config", "config_file")
RULES_KEYS = ("unknown_tensors", "require_sha256", "require_all_source_tensors", "require_predicates")
PROVENANCE_KEYS = ("generator", "derived_from")
ENTRY_KEYS = (
    "name",
    "aliases",
    "shape",
    "dtype",
    "sha256",
    "class",
    "tensor_role",
    "orientation",
    "index_axis",
    "layer",
    "grouping",
    "fusion",
    "norm_component",
    "shared_group",
    "predicate",
)

# Classes that are not trainable: contract §4.1.
BUFFER_CLASSES = frozenset({"mask", "constant", "auxiliary"})


class FixtureError(RuntimeError):
    """The fixtures cannot be produced as specified."""


# --------------------------------------------------------------------------
# Canonical serialization (contract §12)
# --------------------------------------------------------------------------


def ordered(mapping: dict, keys) -> dict:
    """Rebuild an object with exactly ``keys`` present, in that order."""
    return {key: mapping[key] for key in keys if key in mapping}


def canonical(document: dict) -> bytes:
    return json.dumps(document, indent=1, ensure_ascii=True).encode("utf-8")


def write_canonical(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical(document))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------
# The GPT-NeoX fingerprint, derived from config.json
# --------------------------------------------------------------------------


def expected_slots(config: dict) -> list:
    """Every slot the profile expects, derived from the configuration alone."""
    hidden = config["hidden_size"]
    inter = config["intermediate_size"]
    layers = config["num_hidden_layers"]
    vocab = config["vocab_size"]
    heads = config["num_attention_heads"]
    positions = config["max_position_embeddings"]
    tied = config["tie_word_embeddings"]
    head_dim = hidden // heads
    rotary_dim = int(head_dim * config.get("rotary_pct", 1.0))
    if rotary_dim < 2 or rotary_dim % 2:
        raise FixtureError(f"rotary dimension {rotary_dim} must be even and at least 2")

    slots = [
        slot("input_embedding", "gpt_neox.embed_in.weight", "embedding_matrix",
             [vocab, hidden], role=("embedding_table",), index_axis=0),
        slot("output_head", "embed_out.weight", "embedding_matrix",
             [vocab, hidden], role=("output_embedding",), index_axis=0),
        slot("final_norm.weight", "gpt_neox.final_layer_norm.weight", "norm", [hidden],
             norm_component="weight"),
        slot("final_norm.bias", "gpt_neox.final_layer_norm.bias", "norm", [hidden],
             norm_component="bias"),
    ]
    for index in range(layers):
        base = f"gpt_neox.layers.{index}"
        fusion = {
            "kind": "fused_projection",
            "components": ["query", "key", "value"],
            "axis": 0,
            "splits": [hidden, hidden, hidden],
        }
        slots += [
            slot(f"{index}:self_attn.qkv.weight", f"{base}.attention.query_key_value.weight",
                 "matrix", [3 * hidden, hidden], index, "self_attn.qkv", fusion=dict(fusion)),
            slot(f"{index}:self_attn.qkv.bias", f"{base}.attention.query_key_value.bias",
                 "bias", [3 * hidden], index, "self_attn.qkv", fusion=dict(fusion)),
            slot(f"{index}:self_attn.o_proj", f"{base}.attention.dense.weight",
                 "matrix", [hidden, hidden], index, "self_attn.o_proj"),
            slot(f"{index}:self_attn.o_proj.bias", f"{base}.attention.dense.bias",
                 "bias", [hidden], index, "self_attn.o_proj"),
            slot(f"{index}:mlp.up_proj", f"{base}.mlp.dense_h_to_4h.weight",
                 "matrix", [inter, hidden], index, "mlp.up_proj"),
            slot(f"{index}:mlp.up_proj.bias", f"{base}.mlp.dense_h_to_4h.bias",
                 "bias", [inter], index, "mlp.up_proj"),
            slot(f"{index}:mlp.down_proj", f"{base}.mlp.dense_4h_to_h.weight",
                 "matrix", [hidden, inter], index, "mlp.down_proj"),
            slot(f"{index}:mlp.down_proj.bias", f"{base}.mlp.dense_4h_to_h.bias",
                 "bias", [hidden], index, "mlp.down_proj"),
            slot(f"{index}:input_layernorm.weight", f"{base}.input_layernorm.weight",
                 "norm", [hidden], index, "input_layernorm", norm_component="weight"),
            slot(f"{index}:input_layernorm.bias", f"{base}.input_layernorm.bias",
                 "norm", [hidden], index, "input_layernorm", norm_component="bias"),
            slot(f"{index}:post_attention_layernorm.weight",
                 f"{base}.post_attention_layernorm.weight",
                 "norm", [hidden], index, "post_attention_layernorm", norm_component="weight"),
            slot(f"{index}:post_attention_layernorm.bias",
                 f"{base}.post_attention_layernorm.bias",
                 "norm", [hidden], index, "post_attention_layernorm", norm_component="bias"),
            slot(f"{index}:causal_mask", f"{base}.attention.bias", "mask",
                 [1, 1, positions, positions], index, "attention.causal_mask",
                 predicate={"kind": "causal_mask_tril"}, shared_group="causal_mask"),
            slot(f"{index}:masked_bias", f"{base}.attention.masked_bias", "constant", [],
                 index, "attention.masked_bias",
                 predicate={"kind": "negative_infinity_scalar"}),
            slot(f"{index}:inv_freq", f"{base}.attention.rotary_emb.inv_freq", "constant",
                 [rotary_dim // 2], index, "attention.rotary_inv_freq",
                 predicate={"kind": "rope_inv_freq",
                            "base": float(config.get("rotary_emb_base", 10000)),
                            "dim": rotary_dim}),
        ]
    if tied:
        slots = [item for item in slots if item["key"] != "output_head"]
    return slots


def slot(key, name, cls, shape, layer=None, block=None, role=(), index_axis=None,
         norm_component=None, fusion=None, predicate=None, shared_group=None) -> dict:
    return {
        "key": key,
        "name": name,
        "class": cls,
        "shape": list(shape),
        "layer": None if layer is None else {"index": layer, "block": block},
        "tensor_role": list(role),
        "index_axis": index_axis,
        "norm_component": norm_component,
        "fusion": fusion,
        "predicate": predicate,
        "shared_group": shared_group,
    }


def dtype_of(item: dict) -> str:
    return "U8" if item["class"] == "mask" else "F16"


def absent_for(config: dict) -> list:
    if config["tie_word_embeddings"]:
        return [{"name": "embed_out.weight", "reason": "tied_embedding"}]
    return []


# --------------------------------------------------------------------------
# Payloads of the synthetic model
# --------------------------------------------------------------------------


def fp16(value: float) -> bytes:
    return struct.pack("<e", value)


def tril_mask(side: int) -> bytes:
    return b"".join(
        b"\x01" * (row + 1) + b"\x00" * (side - row - 1) for row in range(side)
    )


def payload_for(item: dict) -> bytes:
    """Deterministic payload for one synthetic slot, derived from the slot only."""
    predicate = item["predicate"] or {}
    kind = predicate.get("kind")
    if kind == "causal_mask_tril":
        return tril_mask(item["shape"][2])
    if kind == "negative_infinity_scalar":
        return fp16(float("-inf"))
    if kind == "rope_inv_freq":
        base = predicate["base"]
        dim = predicate["dim"]
        return b"".join(fp16(1.0 / (base ** (2 * i / dim))) for i in range(dim // 2))
    count = 1
    for dimension in item["shape"]:
        count *= dimension
    size = count * 2
    pattern = hashlib.sha256(item["name"].encode()).digest()
    return (pattern * (size // len(pattern) + 1))[:size]


def safetensors_bytes(config: dict, payloads: dict) -> bytes:
    slots = {item["name"]: item for item in expected_slots(config)}
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name in sorted(payloads):
        raw = payloads[name]
        header[name] = {
            "dtype": dtype_of(slots[name]),
            "shape": slots[name]["shape"],
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    body = b"".join(payloads[name] for name in sorted(payloads))
    return len(encoded).to_bytes(8, "little") + encoded + body


# --------------------------------------------------------------------------
# Documents
# --------------------------------------------------------------------------


def entry_for(item: dict, digest: str) -> dict:
    entry = {
        "name": item["name"],
        "aliases": [],
        "shape": item["shape"],
        "dtype": dtype_of(item),
        "sha256": digest,
        "class": item["class"],
    }
    if item["tensor_role"]:
        entry["tensor_role"] = item["tensor_role"]
    if item["index_axis"] is not None:
        entry["index_axis"] = item["index_axis"]
    if item["layer"] is not None:
        entry["layer"] = item["layer"]
    if item["fusion"] is not None:
        entry["fusion"] = item["fusion"]
    if item["norm_component"] is not None:
        entry["norm_component"] = item["norm_component"]
    if item["shared_group"] is not None:
        entry["shared_group"] = item["shared_group"]
    if item["predicate"] is not None:
        entry["predicate"] = item["predicate"]
    return ordered(entry, ENTRY_KEYS)


def document(config: dict, *, model: dict, config_file: dict, digests: dict,
             generator: str) -> dict:
    """One version 3 document, in canonical key order (contract §3 and §12)."""
    slots = expected_slots(config)
    tensors = [entry_for(item, digests[item["name"]]) for item in sorted(slots, key=lambda i: i["name"].encode())]
    body = {
        "format": "hpsi-architecture-manifest",
        "version": 3,
        "model": ordered(model, MODEL_KEYS),
        "architecture": {
            "class": config["architectures"][0],
            "model_type": config["model_type"],
            "fingerprint": FINGERPRINT,
            "config": config,
            "config_file": ordered(config_file, FILE_KEYS),
        },
        "rules": {
            "unknown_tensors": "reject",
            "require_sha256": True,
            "require_all_source_tensors": True,
            "require_predicates": True,
        },
        "provenance": {"generator": generator, "derived_from": ["config.json"]},
        "absent": absent_for(config),
        "tensors": tensors,
    }
    body["architecture"] = ordered(body["architecture"], ARCHITECTURE_KEYS)
    body["rules"] = ordered(body["rules"], RULES_KEYS)
    body["provenance"] = ordered(body["provenance"], PROVENANCE_KEYS)
    return ordered(body, ROOT_KEYS)


# --------------------------------------------------------------------------
# The real artifact
# --------------------------------------------------------------------------

MODEL_SHA256 = "3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd"
MODEL_BYTES = 166_029_852


def safetensors_digests(path: Path, names) -> dict:
    """SHA-256 of each tensor payload, read by offset: no tensor is loaded."""
    digests = {}
    with path.open("rb") as handle:
        header_len = int.from_bytes(handle.read(8), "little")
        header = json.loads(handle.read(header_len).decode("utf-8"))
        base = 8 + header_len
        for name in names:
            begin, end = header[name]["data_offsets"]
            handle.seek(base + begin)
            digests[name] = sha256_bytes(handle.read(end - begin))
    return digests


def emit_real(model_path: Path | None) -> None:
    config_path = REAL / "config.json"
    table_path = REAL / "payload-digests.json"
    if not config_path.exists():
        raise FixtureError(f"{config_path} is missing")
    if not table_path.exists():
        raise FixtureError(
            f"{table_path} is missing; run this tool where the pinned model is available"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    table = json.loads(table_path.read_text(encoding="utf-8"))
    names = sorted(item["name"] for item in expected_slots(config))

    if table["model"]["sha256"] != MODEL_SHA256 or table["model"]["bytes"] != MODEL_BYTES:
        raise FixtureError("the digest table does not describe the pinned model")
    if sorted(table["digests"]) != names:
        raise FixtureError("the digest table does not cover exactly the expected slots")

    if model_path is not None:
        observed = sha256_file(model_path)
        if observed != MODEL_SHA256:
            raise FixtureError(
                f"{model_path} has sha256 {observed}, not the pinned {MODEL_SHA256}"
            )
        recomputed = safetensors_digests(model_path, names)
        if recomputed != table["digests"]:
            raise FixtureError("the digests recomputed from the model differ from the table")

    config_file = {
        "path": "config.json",
        "bytes": config_path.stat().st_size,
        "sha256": sha256_file(config_path),
    }
    model = {
        "id": "EleutherAI/pythia-70m-deduped",
        "revision": "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c",
        "license": "apache-2.0",
        "files": [{"path": "model.safetensors", "bytes": MODEL_BYTES, "sha256": MODEL_SHA256}],
    }
    document_body = document(
        config, model=model, config_file=config_file, digests=table["digests"],
        generator="tools/manifest_v3_fixtures.py/1",
    )
    write_canonical(REAL / "manifest-v3.json", document_body)
    print(f"real: {len(document_body['tensors'])} entradas, "
          f"{(REAL / 'manifest-v3.json').stat().st_size} bytes")


def capture_real(model_path: Path) -> None:
    """Write the digest table and the pinned config from the model itself."""
    config_path = REAL / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    names = sorted(item["name"] for item in expected_slots(config))
    observed = sha256_file(model_path)
    if observed != MODEL_SHA256:
        raise FixtureError(f"{model_path} has sha256 {observed}, not the pinned {MODEL_SHA256}")
    table = {
        "purpose": "SHA-256 de cada payload do modelo fixado; nenhum peso, nenhum dado sensível",
        "model": {
            "id": "EleutherAI/pythia-70m-deduped",
            "revision": "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c",
            "file": "model.safetensors",
            "bytes": MODEL_BYTES,
            "sha256": MODEL_SHA256,
        },
        "digests": safetensors_digests(model_path, names),
    }
    write_canonical(REAL / "payload-digests.json", table)
    print(f"tabela de digests: {len(table['digests'])} tensores")


# --------------------------------------------------------------------------
# The synthetic corpus
# --------------------------------------------------------------------------


def tiny_config(tied: bool) -> dict:
    return {
        "architectures": ["GPTNeoXForCausalLM"],
        "hidden_size": 32,
        "intermediate_size": 64,
        "max_position_embeddings": 8,
        "model_type": "gpt_neox",
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "rotary_emb_base": 10000,
        "rotary_pct": 1.0,
        "tie_word_embeddings": tied,
        "torch_dtype": "float16",
        "vocab_size": 16,
    }


def emit_synthetic() -> None:
    for tied, suffix in ((False, "untied"), (True, "tied")):
        config = tiny_config(tied)
        config_path = CORPUS / f"config-{suffix}.json"
        write_canonical(config_path, config)
        payloads = {item["name"]: payload_for(item) for item in expected_slots(config)}

        honest = dict(payloads)
        (CORPUS / f"tiny-{suffix}.safetensors").write_bytes(safetensors_bytes(config, honest))

        digests = {name: sha256_bytes(raw) for name, raw in payloads.items()}
        config_file = {
            "path": f"config-{suffix}.json",
            "bytes": config_path.stat().st_size,
            "sha256": sha256_file(config_path),
        }
        model = {
            "id": f"hpsi-fixture/gpt-neox-tiny-{suffix}",
            "revision": "0" * 40,
            "license": "apache-2.0",
            "files": [{"path": f"tiny-{suffix}.safetensors",
                       "bytes": (CORPUS / f"tiny-{suffix}.safetensors").stat().st_size,
                       "sha256": sha256_file(CORPUS / f"tiny-{suffix}.safetensors")}],
        }
        body = document(
            config, model=model, config_file=config_file, digests=digests,
            generator="tools/manifest_v3_fixtures.py/1",
        )
        write_canonical(CORPUS / f"manifest-{suffix}.json", body)

    # Dois arquivos deliberadamente forjados, derivados do modelo não atado.
    config = tiny_config(False)
    slots = {item["name"]: item for item in expected_slots(config)}
    honest = {name: payload_for(item) for name, item in slots.items()}
    mask = "gpt_neox.layers.0.attention.bias"
    weight = "gpt_neox.layers.0.attention.query_key_value.weight"
    inv_freq = "gpt_neox.layers.0.attention.rotary_emb.inv_freq"

    forged = dict(honest)
    forged[mask] = honest[weight][: len(honest[mask])]
    (CORPUS / "tiny-forged-mask.safetensors").write_bytes(safetensors_bytes(config, forged))

    tampered = dict(honest)
    tampered[inv_freq] = fp16(0.5) * (slots[inv_freq]["shape"][0])
    (CORPUS / "tiny-tampered-invfreq.safetensors").write_bytes(
        safetensors_bytes(config, tampered)
    )
    refresh_case_hashes()

    for suffix in ("untied", "tied"):
        document_path = CORPUS / f"manifest-{suffix}.json"
        print(f"synthetic: {document_path.name} {document_path.stat().st_size} bytes")


def refresh_case_hashes() -> None:
    """Keep the corpus case list pointing at the documents and sources it names.

    The cases themselves are authored data - the expected codes are a contract
    obligation, not something a generator may derive. Only the hashes of the files
    those cases reference are refreshed here, so a regenerated payload cannot
    silently leave a stale digest behind.
    """
    path = CORPUS / "cases.json"
    if not path.exists():
        return
    body = json.loads(path.read_text(encoding="utf-8"))
    for section, folder in (("sources", CORPUS), ("documents", CORPUS)):
        for name, record in body.get(section, {}).items():
            target = folder / name
            if not target.exists():
                raise FixtureError(f"{path.name} names {name}, which does not exist")
            record["bytes"] = target.stat().st_size
            record["sha256"] = sha256_file(target)
    write_canonical(path, body)
    print(f"cases.json: hashes de {len(body.get('sources', {}))} fontes e "
          f"{len(body.get('documents', {}))} documentos atualizados")


# --------------------------------------------------------------------------
# Inventory
# --------------------------------------------------------------------------


def default_origin(path: Path) -> str:
    parts = set(path.parts)
    if "suite" in parts:
        return "P0-4O (suite de casos; golden-lines capturado do Rust; fontes derivadas)"
    if "corpus" in parts or "real-pythia70m" in parts:
        return "P0-4N (gerado por tools/manifest_v3_fixtures.py)"
    return "P0-4M (captura)"


def inventory() -> None:
    path = FIXTURES / "inventory.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    fixtures = []
    for item in sorted(FIXTURES.rglob("*")):
        if not item.is_file() or item == path:
            continue
        relative = str(item.relative_to(REPO)).replace("\\", "/")
        fixtures.append(
            {
                "path": relative,
                "origin": default_origin(item),
                "bytes": item.stat().st_size,
                "sha256": sha256_file(item),
            }
        )
    body = {
        "phase": previous.get("phase", "P0-4M"),
        "updated_by": "P0-4O: inventário regenerável por tools/manifest_v3_fixtures.py",
        "purpose": previous.get("purpose", ""),
        "fixtures": fixtures,
        "external": previous.get("external", []),
        "reproduction": previous.get("reproduction", []),
    }
    write_canonical(path, body)
    print(f"inventory: {len(fixtures)} fixtures")


def main(argv: list) -> int:
    command = argv[1] if len(argv) > 1 else "all"
    model = Path(argv[2]) if len(argv) > 2 else None
    if command == "capture-real":
        capture_real(model or Path("C:/Users/lucas/AppData/Local/Temp/hpsi-p04j-pythia70m/model.safetensors"))
        emit_real(model or Path("C:/Users/lucas/AppData/Local/Temp/hpsi-p04j-pythia70m/model.safetensors"))
    elif command == "real":
        emit_real(model)
    elif command == "synthetic":
        emit_synthetic()
    elif command == "inventory":
        inventory()
    elif command == "all":
        emit_real(model)
        emit_synthetic()
        inventory()
    else:
        raise SystemExit(f"unknown command {command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
