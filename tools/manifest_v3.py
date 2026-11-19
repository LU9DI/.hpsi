#!/usr/bin/env python3
"""Architecture manifest version 3: verification in four planes (Python mirror).

This is the second implementation of docs/audits/2026-11-16-hpsi-p04l-manifest-v3-contract.md.
It exists so that "Rust and Python agree" is a test and not a claim: both are run
over the same cases and must produce the same sequence of lines (§9.3), the same
severity, the same exit code and the same accumulated occurrences.

Nothing here is inferred from tensor names, no expression from the document is
evaluated, and the three content predicates compare bytes against references
frozen in the profile.

Usage::

    python tools/manifest_v3.py <document.json> --source <weights.safetensors> [--config <config.json>]
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from dataclasses import dataclass, field
from typing import Any

FORMAT_TOKEN = "hpsi-architecture-manifest"
VERSION = 3

MAX_DOCUMENT_BYTES = 64 * 1024 * 1024
MAX_ENTRIES = 1_000_000
MAX_ABSENT = 1024
MAX_ALIASES = 64
MAX_EVIDENCE = 64
MAX_FILES = 64
MAX_DERIVED_FROM = 16
MAX_TEXT = 1024
MAX_PATH = 512
MAX_LAYERS = 512
MAX_DIMENSIONS = 8

GPT_NEOX = "hpsi-fp/gpt_neox/1"
ROPE_INV_FREQ_BASE = 10_000.0
ROPE_INV_FREQ_DIM = 16
ROPE_INV_FREQ_BYTES = bytes.fromhex("003c0f35662e0c281f217a1a19142e0d")

CONSUMED_KEYS = (
    "architectures",
    "hidden_size",
    "intermediate_size",
    "max_position_embeddings",
    "model_type",
    "num_attention_heads",
    "num_hidden_layers",
    "rotary_emb_base",
    "rotary_pct",
    "tie_word_embeddings",
    "vocab_size",
)

# P0-4Q §9.1: `binding` sits between `schema` and `profile` and exists only in
# container mode. The numbering of P0-4L §9.1 stays valid for Safetensors mode,
# where `binding` is simply never used.
SCHEMA, BINDING, PROFILE, SOURCE, CONTENT = 0, 1, 2, 3, 4
PLANE_NAMES = ("schema", "binding", "profile", "source", "content")
VIOLATION, FINDING = "violation", "finding"

# (code, plane, exit_two, downgradable) — 56 codes of P0-4L §10 plus the 15 of
# P0-4Q §10, frozen at 71. The fifteen are *appended* to their plane so the
# historical order is a subsequence, and none of them can exit 2: a binding that
# does not hold is a refusal, not an impossibility of verifying (§9.5).
CODES: tuple[tuple[str, int, bool, bool], ...] = (
    ("v3.schema.format", SCHEMA, True, False),
    ("v3.schema.version", SCHEMA, True, False),
    ("v3.schema.unknown_field", SCHEMA, True, False),
    ("v3.schema.missing_field", SCHEMA, True, False),
    ("v3.schema.type", SCHEMA, True, False),
    ("v3.schema.limit", SCHEMA, True, False),
    ("v3.schema.name", SCHEMA, True, False),
    ("v3.schema.duplicate_name", SCHEMA, True, False),
    ("v3.schema.duplicate_alias", SCHEMA, True, False),
    ("v3.schema.class", SCHEMA, True, False),
    ("v3.schema.field_not_allowed", SCHEMA, True, False),
    ("v3.schema.field_required", SCHEMA, True, False),
    ("v3.schema.shape", SCHEMA, True, False),
    ("v3.schema.dtype", SCHEMA, True, False),
    ("v3.schema.sha256", SCHEMA, True, False),
    ("v3.schema.orientation", SCHEMA, True, False),
    ("v3.schema.index_axis", SCHEMA, True, False),
    ("v3.schema.layer", SCHEMA, True, False),
    ("v3.schema.grouping", SCHEMA, True, False),
    ("v3.schema.fusion", SCHEMA, True, False),
    ("v3.schema.predicate", SCHEMA, True, False),
    ("v3.schema.shared_group", SCHEMA, True, False),
    ("v3.schema.absent", SCHEMA, True, False),
    ("v3.schema.fingerprint", SCHEMA, True, False),
    ("v3.schema.config", SCHEMA, True, False),
    ("v3.schema.model", SCHEMA, True, False),
    ("v3.schema.provenance", SCHEMA, True, False),
    ("v3.schema.rules", SCHEMA, True, False),
    ("v3.binding.undeclared", BINDING, False, False),
    ("v3.binding.required", BINDING, False, False),
    ("v3.binding.declaration", BINDING, False, False),
    ("v3.binding.manifest_bytes", BINDING, False, False),
    ("v3.binding.manifest_sha256", BINDING, False, False),
    ("v3.binding.fingerprint", BINDING, False, False),
    ("v3.binding.schema_version", BINDING, False, False),
    ("v3.binding.metadata_duplicate", BINDING, False, False),
    ("v3.binding.metadata_orphan", BINDING, False, False),
    ("v3.binding.class_rank", BINDING, False, False),
    ("v3.binding.class_conflict", BINDING, False, False),
    ("v3.binding.role_conflict", BINDING, False, False),
    ("v3.profile.not_registered", PROFILE, True, False),
    ("v3.profile.architecture_mismatch", PROFILE, False, False),
    ("v3.profile.config_key", PROFILE, False, False),
    ("v3.profile.missing_slot", PROFILE, False, False),
    ("v3.profile.unexpected_tensor", PROFILE, False, True),
    ("v3.profile.class_mismatch", PROFILE, False, False),
    ("v3.profile.shape_mismatch", PROFILE, False, False),
    ("v3.profile.dtype_mismatch", PROFILE, False, False),
    ("v3.profile.layer_mismatch", PROFILE, False, False),
    ("v3.profile.role_mismatch", PROFILE, False, False),
    ("v3.profile.index_axis_mismatch", PROFILE, False, False),
    ("v3.profile.norm_component_mismatch", PROFILE, False, False),
    ("v3.profile.fusion_mismatch", PROFILE, False, False),
    ("v3.profile.predicate_mismatch", PROFILE, False, False),
    ("v3.profile.shared_group_mismatch", PROFILE, False, False),
    ("v3.profile.absent_required", PROFILE, False, False),
    ("v3.profile.absent_unexpected", PROFILE, False, False),
    ("v3.profile.tied_mismatch", PROFILE, False, False),
    ("v3.source.missing", SOURCE, False, False),
    ("v3.source.shape_mismatch", SOURCE, False, False),
    ("v3.source.dtype_mismatch", SOURCE, False, False),
    ("v3.source.sha256_mismatch", SOURCE, False, False),
    ("v3.source.omitted", SOURCE, False, True),
    ("v3.source.absent_present", SOURCE, False, False),
    ("v3.source.shared_group_unequal", SOURCE, False, False),
    ("v3.source.tied_payload_equal", SOURCE, False, False),
    ("v3.source.config_file_unverified", SOURCE, False, False),
    ("v3.source.codec_unsupported", SOURCE, False, False),
    ("v3.source.disposition_incompatible", SOURCE, False, False),
    ("v3.source.sha256_unverifiable", SOURCE, False, False),
    ("v3.content.predicate", CONTENT, False, False),
)

CODE_INDEX = {entry[0]: entry for entry in CODES}
CONFIG_FILE_UNVERIFIED = "v3.source.config_file_unverified"
BINDING_UNDECLARED = "v3.binding.undeclared"
SHA256_UNVERIFIABLE = "v3.source.sha256_unverifiable"


def plane_of(code: str) -> int:
    return CODE_INDEX[code][1]


def exit_two_of(code: str) -> bool:
    return CODE_INDEX[code][2]


@dataclass
class Failure:
    code: str
    name: str
    detail: str


class Rejected(Exception):
    """A schema failure: the document is not a v3 document."""

    def __init__(self, failure: Failure):
        super().__init__(failure.detail)
        self.failure = failure


def fail(code: str, detail: str, name: str = "") -> Rejected:
    return Rejected(Failure(code, name, detail))


def entry_fail(code: str, label: str, message: str) -> Rejected:
    return Rejected(Failure(code, label, f"{label}: {message}"))


# --------------------------------------------------------------------------
# JSON value helpers, mirroring serde_json's accessors exactly.
# serde_json distinguishes integers from floats; Python's bool is an int
# subclass, so every numeric accessor excludes it explicitly.
# --------------------------------------------------------------------------


def as_object(value: Any) -> dict | None:
    return value if isinstance(value, dict) else None


def as_array(value: Any) -> list | None:
    return value if isinstance(value, list) else None


def as_str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def as_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def as_u64(value: Any) -> int | None:
    if type(value) is int and 0 <= value <= 0xFFFF_FFFF_FFFF_FFFF:
        return value
    return None


def as_i64(value: Any) -> int | None:
    if type(value) is int and -(2**63) <= value < 2**63:
        return value
    return None


def as_f64(value: Any) -> float | None:
    if type(value) is int:
        return float(value)
    if type(value) is float:
        return value
    return None


def byte_len(text: str) -> int:
    return len(text.encode("utf-8", "surrogatepass"))


# --------------------------------------------------------------------------
# Schema (contract §3, §4, §5, §8)
# --------------------------------------------------------------------------


def deny_unknown(obj: dict, allowed: tuple[str, ...], context: str) -> None:
    for key in obj:
        if key not in allowed:
            raise fail("v3.schema.unknown_field", f"unknown field `{key}` in {context}")


def require(obj: dict, key: str, context: str) -> Any:
    if key not in obj:
        raise fail("v3.schema.missing_field", f"missing field `{key}` in {context}")
    return obj[key]


def text_at(value: Any, code: str, context: str) -> str:
    token = as_str(value)
    if token is None:
        raise fail(code, f"`{context}` must be a string")
    return token


def bounded_text(value: Any, code: str, context: str) -> str:
    token = text_at(value, code, context)
    if not token or byte_len(token) > MAX_TEXT:
        raise fail(
            "v3.schema.limit",
            f"`{context}` is {byte_len(token)} bytes, allowed range is 1..={MAX_TEXT}",
        )
    return token


def valid_name(token: str) -> bool:
    return (
        bool(token)
        and byte_len(token) <= MAX_TEXT
        and not any(ord(ch) <= 0x1F or ord(ch) == 0x7F for ch in token)
    )


def is_sha256(token: str) -> bool:
    return len(token) == 64 and all(ch in "0123456789abcdefABCDEF" for ch in token)


def is_revision(token: str) -> bool:
    return len(token) == 40 and all(ch in "0123456789abcdefABCDEF" for ch in token)


def valid_relative_path(token: str) -> bool:
    if not token or byte_len(token) > MAX_PATH or token.startswith("/") or "\\" in token:
        return False
    return all(part not in ("", ".", "..") for part in token.split("/"))


def valid_fingerprint(token: str) -> bool:
    if not token.startswith("hpsi-fp/"):
        return False
    rest = token[len("hpsi-fp/") :]
    if rest.count("/") != 1:
        return False
    family, major = rest.split("/")
    if not family or len(family) > 32 or not major or len(major) > 4:
        return False
    if not (family[0] >= "a" and family[0] <= "z"):
        return False
    for ch in family[1:]:
        if not (ch.isascii() and (ch.islower() or ch.isdigit() or ch == "_")):
            return False
    if not (major[0] in "123456789"):
        return False
    return all(ch in "0123456789" for ch in major)


def valid_shared_group(token: str) -> bool:
    if not token or byte_len(token) > 64:
        return False
    if not (token[0] >= "a" and token[0] <= "z"):
        return False
    return all(ch.isascii() and (ch.islower() or ch.isdigit() or ch == "_") for ch in token[1:])


def file_ref(value: Any, code: str, context: str) -> dict:
    obj = as_object(value)
    if obj is None:
        raise fail(code, f"`{context}` must be an object")
    deny_unknown(obj, ("path", "bytes", "sha256"), context)
    path = bounded_text(require(obj, "path", context), code, f"{context}.path")
    if not valid_relative_path(path):
        raise fail(
            code,
            f"`{context}.path` must be a relative POSIX path without `.` or `..`",
        )
    size = as_u64(require(obj, "bytes", context))
    if size is None or size == 0:
        raise fail(code, f"`{context}.bytes` must be a positive integer")
    digest = bounded_text(require(obj, "sha256", context), code, f"{context}.sha256")
    if not is_sha256(digest):
        raise fail(code, f"`{context}.sha256` must be 64 hexadecimal characters")
    return {"path": path, "bytes": size, "sha256": digest.lower()}


def model_block(value: Any) -> list[dict]:
    code = "v3.schema.model"
    obj = as_object(value)
    if obj is None:
        raise fail(code, "`model` must be an object")
    deny_unknown(obj, ("id", "revision", "license", "files"), "model")
    bounded_text(require(obj, "id", "model"), code, "model.id")
    revision = text_at(require(obj, "revision", "model"), code, "model.revision")
    if not is_revision(revision):
        raise fail(code, "`model.revision` must be exactly 40 hexadecimal characters")
    bounded_text(require(obj, "license", "model"), code, "model.license")
    files = as_array(require(obj, "files", "model"))
    if files is None:
        raise fail(code, "`model.files` must be an array")
    if not files or len(files) > MAX_FILES:
        raise fail(
            "v3.schema.limit",
            f"`model.files` has {len(files)} entries, allowed range is 1..={MAX_FILES}",
        )
    return [file_ref(item, code, f"model.files[{index}]") for index, item in enumerate(files)]


def architecture_block(value: Any) -> dict:
    obj = as_object(value)
    if obj is None:
        raise fail("v3.schema.type", "`architecture` must be an object")
    deny_unknown(
        obj,
        ("class", "model_type", "fingerprint", "config", "config_file"),
        "architecture",
    )
    klass = bounded_text(require(obj, "class", "architecture"), "v3.schema.type", "architecture.class")
    model_type = bounded_text(
        require(obj, "model_type", "architecture"),
        "v3.schema.type",
        "architecture.model_type",
    )
    fingerprint = text_at(
        require(obj, "fingerprint", "architecture"), "v3.schema.fingerprint", "architecture.fingerprint"
    )
    if not valid_fingerprint(fingerprint):
        raise fail(
            "v3.schema.fingerprint",
            f"`architecture.fingerprint` is `{fingerprint}`, expected `hpsi-fp/<family>/<major>`",
        )
    config = require(obj, "config", "architecture")
    if as_object(config) is None:
        raise fail("v3.schema.config", "`architecture.config` must be an object")
    config_file = file_ref(
        require(obj, "config_file", "architecture"), "v3.schema.config", "architecture.config_file"
    )
    return {
        "class": klass,
        "model_type": model_type,
        "fingerprint": fingerprint,
        "config": config,
        "config_file": config_file,
    }


def rules_block(value: Any) -> dict:
    code = "v3.schema.rules"
    obj = as_object(value)
    if obj is None:
        raise fail(code, "`rules` must be an object")
    deny_unknown(
        obj,
        ("unknown_tensors", "require_sha256", "require_all_source_tensors", "require_predicates"),
        "rules",
    )
    unknown = text_at(require(obj, "unknown_tensors", "rules"), code, "rules.unknown_tensors")
    if unknown == "reject":
        reject = True
    elif unknown == "report":
        reject = False
    else:
        raise fail(
            code,
            f"`rules.unknown_tensors` is `{unknown}`, expected `reject` or `report`",
        )

    def boolean(key: str) -> bool:
        flag = as_bool(require(obj, key, "rules"))
        if flag is None:
            raise fail(code, f"`rules.{key}` must be a boolean")
        return flag

    require_sha256 = boolean("require_sha256")
    require_all = boolean("require_all_source_tensors")
    if not boolean("require_predicates"):
        raise fail(code, "`rules.require_predicates` must be true")
    return {
        "unknown_tensors_reject": reject,
        "require_sha256": require_sha256,
        "require_all_source_tensors": require_all,
    }


def provenance_block(value: Any) -> None:
    code = "v3.schema.provenance"
    obj = as_object(value)
    if obj is None:
        raise fail(code, "`provenance` must be an object")
    deny_unknown(obj, ("generator", "derived_from"), "provenance")
    bounded_text(require(obj, "generator", "provenance"), code, "provenance.generator")
    derived = as_array(require(obj, "derived_from", "provenance"))
    if derived is None:
        raise fail(code, "`provenance.derived_from` must be an array")
    if not derived or len(derived) > MAX_DERIVED_FROM:
        raise fail(
            "v3.schema.limit",
            f"`provenance.derived_from` has {len(derived)} entries, allowed range is 1..={MAX_DERIVED_FROM}",
        )
    for index, item in enumerate(derived):
        token = as_str(item)
        if token is None:
            raise fail(code, f"`provenance.derived_from[{index}]` must be a string")
        if not token or byte_len(token) > MAX_TEXT:
            raise fail(
                code,
                f"`provenance.derived_from[{index}]` must be 1..={MAX_TEXT} bytes",
            )


def absent_block(value: Any) -> list[dict]:
    items = as_array(value)
    if items is None:
        raise fail("v3.schema.type", "`absent` must be an array")
    if len(items) > MAX_ABSENT:
        raise fail(
            "v3.schema.limit",
            f"`absent` has {len(items)} entries, allowed range is 0..={MAX_ABSENT}",
        )
    seen: set[str] = set()
    entries = []
    for index, item in enumerate(items):
        context = f"absent[{index}]"
        obj = as_object(item)
        if obj is None:
            raise fail("v3.schema.absent", f"`{context}` must be an object")
        deny_unknown(obj, ("name", "reason"), context)
        name = text_at(require(obj, "name", context), "v3.schema.absent", f"{context}.name")
        if not valid_name(name):
            raise fail(
                "v3.schema.name",
                f"`{context}.name` must be 1..={MAX_TEXT} bytes without control characters",
            )
        reason = text_at(require(obj, "reason", context), "v3.schema.absent", f"{context}.reason")
        if reason not in ("tied_embedding", "runtime_derived"):
            raise fail(
                "v3.schema.absent",
                f"`{context}.reason` is `{reason}`, expected `tied_embedding` or `runtime_derived`",
            )
        if name in seen:
            raise fail("v3.schema.absent", f"`{context}.name` repeats `{name}` in `absent`")
        seen.add(name)
        entries.append({"name": name, "reason": reason})
    return entries


CLASSES = ("matrix", "embedding_matrix", "norm", "bias", "mask", "constant", "auxiliary")
DTYPES = {"F16": 2, "BF16": 2, "F32": 4, "U8": 1}
BUFFERS = ("mask", "constant", "auxiliary")

ENTRY_FIELDS = (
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
    "role_evidence",
)

# contract §5.3: "P"=forbidden, "O"=required, "F"=optional
P, O, F = "P", "O", "F"
MATRIX: dict[str, dict[str, str]] = {
    "tensor_role": dict(matrix=F, embedding_matrix=O, norm=P, bias=P, mask=P, constant=P, auxiliary=P),
    "orientation": dict(matrix=F, embedding_matrix=P, norm=P, bias=P, mask=P, constant=P, auxiliary=P),
    "index_axis": dict(matrix=P, embedding_matrix=O, norm=P, bias=P, mask=P, constant=P, auxiliary=P),
    "layer": dict(matrix=F, embedding_matrix=P, norm=F, bias=F, mask=F, constant=F, auxiliary=F),
    "grouping": dict(matrix=F, embedding_matrix=F, norm=P, bias=P, mask=P, constant=P, auxiliary=P),
    "fusion": dict(matrix=F, embedding_matrix=P, norm=P, bias=F, mask=P, constant=P, auxiliary=P),
    "norm_component": dict(matrix=P, embedding_matrix=P, norm=O, bias=P, mask=P, constant=P, auxiliary=P),
    "shared_group": dict(matrix=P, embedding_matrix=P, norm=P, bias=P, mask=F, constant=F, auxiliary=F),
    "predicate": dict(matrix=P, embedding_matrix=P, norm=P, bias=P, mask=O, constant=O, auxiliary=P),
}

MATRIX_FIELDS = (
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

COMPONENTS = ("query", "key", "value", "gate", "up", "down", "input", "output")
ROLES = (
    "linear_projection",
    "conv1d_projection",
    "embedding_table",
    "output_embedding",
    "other",
    "unknown",
)


def present(obj: dict, key: str) -> bool:
    return key in obj and obj[key] is not None


def check_matrix(obj: dict, klass: str, label: str) -> None:
    for name in MATRIX_FIELDS:
        policy = MATRIX[name][klass]
        if policy == P and present(obj, name):
            raise entry_fail(
                "v3.schema.field_not_allowed",
                label,
                f"`{name}` is not allowed for class `{klass}`",
            )
        if policy == O and not present(obj, name):
            raise entry_fail(
                "v3.schema.field_required",
                label,
                f"`{name}` is required for class `{klass}`",
            )


def parse_grouping(value: Any, label: str, shape: list[int]) -> dict:
    def at(message: str) -> Rejected:
        return entry_fail("v3.schema.grouping", label, message)

    obj = as_object(value)
    if obj is None:
        raise at("`grouping` must be an object")
    try:
        deny_unknown(
            obj,
            ("scheme", "group_size", "codebook_count", "codebook_shape", "selectors", "selector_layout"),
            "grouping",
        )
    except Rejected as rejected:
        raise at(rejected.failure.detail)
    scheme = as_str(obj.get("scheme"))
    if scheme is None:
        raise at("`grouping.scheme` must be a string")
    if scheme != "hpsi_vq_v1":
        raise at(f"unsupported grouping scheme `{scheme}`")
    group_size = as_u64(obj.get("group_size"))
    if group_size is None:
        raise at("`grouping.group_size` must be a positive integer")
    if group_size != 8:
        raise at("`grouping.group_size` must be 8")
    count = as_u64(obj.get("codebook_count"))
    if count is None:
        raise at("`grouping.codebook_count` must be an integer")
    if not 1 <= count <= 4:
        raise at("`grouping.codebook_count` must be 1..=4")
    shape_value = as_array(obj.get("codebook_shape"))
    if shape_value is None:
        raise at("`grouping.codebook_shape` must be an array")
    if len(shape_value) != 3:
        raise at("`grouping.codebook_shape` must have three dimensions")
    codebook = []
    for item in shape_value:
        size = as_u64(item)
        if size is None or size == 0:
            raise at("`grouping.codebook_shape` entries must be positive integers")
        codebook.append(size)
    if codebook != [count, 16, 8]:
        raise at(f"`grouping.codebook_shape` must be [{count}, 16, 8]")
    selectors = as_u64(obj.get("selectors"))
    if selectors is None:
        raise at("`grouping.selectors` must be an integer")
    layout = as_str(obj.get("selector_layout"))
    if layout is None:
        raise at("`grouping.selector_layout` must be a string")
    if layout != "nibble_low_first":
        raise at('`grouping.selector_layout` must be "nibble_low_first"')
    if len(shape) != 2:
        raise at("`grouping` requires a rank-2 tensor")
    rows, cols = shape
    if cols % 8 != 0:
        raise at("`grouping` requires the column count to be a multiple of 8")
    expected = rows * (cols // 8) * count
    if selectors != expected:
        raise at(f"`grouping.selectors` is {selectors}, expected {expected}")
    return {"selectors": selectors}


def parse_fusion(value: Any, label: str, shape: list[int]) -> dict:
    def at(message: str) -> Rejected:
        return entry_fail("v3.schema.fusion", label, message)

    obj = as_object(value)
    if obj is None:
        raise at("`fusion` must be an object")
    try:
        deny_unknown(obj, ("kind", "components", "axis", "splits"), "fusion")
    except Rejected as rejected:
        raise at(rejected.failure.detail)
    kind = as_str(obj.get("kind"))
    if kind is None:
        raise at("`fusion.kind` must be a string")
    if kind != "fused_projection":
        raise at(f"`fusion.kind` is `{kind}`, expected `fused_projection`")
    components_value = as_array(obj.get("components"))
    if components_value is None:
        raise at("`fusion.components` must be an array")
    if not 2 <= len(components_value) <= 8:
        raise at(f"`fusion.components` has {len(components_value)} entries, allowed range is 2..=8")
    components = []
    for index, item in enumerate(components_value):
        token = as_str(item)
        if token is None:
            raise at(f"`fusion.components[{index}]` must be a string")
        if token not in COMPONENTS:
            raise at(f"unknown fusion component `{token}`")
        if token in components:
            raise at(f"`fusion.components` repeats `{token}`")
        components.append(token)
    axis = as_u64(obj.get("axis"))
    if axis is None:
        raise at("`fusion.axis` must be an integer")
    if not shape or axis >= len(shape):
        raise at(f"`fusion.axis` is {axis}, expected 0..{max(len(shape) - 1, 0)}")
    splits_value = as_array(obj.get("splits"))
    if splits_value is None:
        raise at("`fusion.splits` must be an array")
    if len(splits_value) != len(components):
        raise at(
            f"`fusion.splits` has {len(splits_value)} entries but `fusion.components` has {len(components)}"
        )
    splits = []
    for index, item in enumerate(splits_value):
        size = as_u64(item)
        if size is None or size == 0:
            raise at(f"`fusion.splits[{index}]` must be a positive integer")
        splits.append(size)
    total = sum(splits)
    if total != shape[axis]:
        raise at(f"`fusion.splits` sums to {total} but `shape[{axis}]` is {shape[axis]}")
    return {"components": components, "axis": axis, "splits": splits, "kind": kind}


def parse_predicate(value: Any, label: str) -> dict:
    def at(message: str) -> Rejected:
        return entry_fail("v3.schema.predicate", label, message)

    obj = as_object(value)
    if obj is None:
        raise at("`predicate` must be an object")
    kind = as_str(obj.get("kind"))
    if kind is None:
        raise at("`predicate.kind` must be a string")
    if kind in ("causal_mask_tril", "negative_infinity_scalar"):
        try:
            deny_unknown(obj, ("kind",), "predicate")
        except Rejected as rejected:
            raise at(rejected.failure.detail)
        return {"kind": kind}
    if kind != "rope_inv_freq":
        raise at(
            f"unknown predicate `{kind}`, expected causal_mask_tril, negative_infinity_scalar or rope_inv_freq"
        )
    try:
        deny_unknown(obj, ("kind", "base", "dim"), "predicate")
    except Rejected as rejected:
        raise at(rejected.failure.detail)
    base = obj.get("base")
    if base is None:
        base = ROPE_INV_FREQ_BASE
    else:
        number = as_f64(base)
        if number is None or number != number or number in (float("inf"), float("-inf")) or not number > 0.0:
            raise at("`predicate.base` must be a finite number greater than 0")
        base = number
    dim = as_u64(obj.get("dim"))
    if dim is None:
        raise at("`predicate.dim` must be an integer")
    if dim < 2 or dim % 2 != 0:
        raise at(f"`predicate.dim` is {dim}, expected an even integer \u2265 2")
    return {"kind": kind, "base": base, "dim": dim}


def parse_entry(
    value: Any,
    index: int,
    rules: dict,
    names: set[str],
    alias_owner: dict[str, str],
    absent_names: set[str],
) -> dict:
    obj = as_object(value)
    if obj is None:
        raise fail("v3.schema.type", f"`tensors[{index}]` must be an object")
    label = obj["name"] if isinstance(obj.get("name"), str) else f"tensors[{index}]"

    def at(code: str, message: str) -> Rejected:
        return entry_fail(code, label, message)

    deny_unknown(obj, ENTRY_FIELDS, f"tensor `{label}`")

    if "name" not in obj:
        raise at("v3.schema.missing_field", "missing field `name`")
    name_value = obj["name"]
    name = as_str(name_value)
    if name is None:
        raise at("v3.schema.type", "`name` must be a string")
    if not valid_name(name):
        raise at(
            "v3.schema.name",
            f"`name` must be 1..={MAX_TEXT} bytes without control characters",
        )
    if name in absent_names:
        raise at("v3.schema.absent", "`name` also appears in `absent`")
    if name in names:
        raise at("v3.schema.duplicate_name", "`name` is declared more than once")
    names.add(name)

    aliases: list[str] = []
    if "aliases" in obj and obj["aliases"] is not None:
        items = as_array(obj["aliases"])
        if items is None:
            raise at("v3.schema.type", "`aliases` must be an array")
        if len(items) > MAX_ALIASES:
            raise at(
                "v3.schema.limit",
                f"`aliases` has {len(items)} entries, allowed range is 0..={MAX_ALIASES}",
            )
        local: set[str] = set()
        for alias_index, item in enumerate(items):
            alias = as_str(item)
            if alias is None:
                raise at("v3.schema.type", f"`aliases[{alias_index}]` must be a string")
            if not valid_name(alias):
                raise at(
                    "v3.schema.name",
                    f"`aliases[{alias_index}]` must be 1..={MAX_TEXT} bytes without control characters",
                )
            if alias == name or alias in local:
                raise at(
                    "v3.schema.duplicate_alias",
                    f"alias `{alias}` collides with the name or another alias of this entry",
                )
            if alias in alias_owner:
                raise at(
                    "v3.schema.duplicate_alias",
                    f"alias `{alias}` already belongs to `{alias_owner[alias]}`",
                )
            alias_owner[alias] = name
            aliases.append(alias)
    if name in alias_owner:
        raise at(
            "v3.schema.duplicate_alias",
            f"name `{name}` collides with an alias of `{alias_owner[name]}`",
        )
    alias_owner[name] = name

    if "shape" not in obj:
        raise at("v3.schema.missing_field", "missing field `shape`")
    shape_items = as_array(obj["shape"])
    if shape_items is None:
        raise at("v3.schema.type", "`shape` must be an array")
    if len(shape_items) > MAX_DIMENSIONS:
        raise at(
            "v3.schema.shape",
            f"`shape` has {len(shape_items)} dimensions, allowed range is 0..={MAX_DIMENSIONS}",
        )
    shape: list[int] = []
    for dimension, item in enumerate(shape_items):
        size = as_u64(item)
        if size is None or size == 0:
            raise at("v3.schema.shape", f"`shape[{dimension}]` must be a positive integer")
        shape.append(size)

    if "dtype" not in obj:
        raise at("v3.schema.missing_field", "missing field `dtype`")
    dtype_token = as_str(obj["dtype"])
    if dtype_token is None:
        raise at("v3.schema.type", "`dtype` must be a string")
    if dtype_token not in DTYPES:
        raise at(
            "v3.schema.dtype",
            f"unknown dtype `{dtype_token}`, expected F16, BF16, F32 or U8",
        )

    sha256 = None
    if obj.get("sha256") is not None:
        token = as_str(obj["sha256"])
        if token is None:
            raise at("v3.schema.sha256", "`sha256` must be a string or null")
        if not is_sha256(token):
            raise at("v3.schema.sha256", "`sha256` must be 64 hexadecimal characters")
        sha256 = token.lower()
    if rules["require_sha256"] and sha256 is None:
        raise at(
            "v3.schema.sha256",
            "`sha256` is required when `rules.require_sha256` is true",
        )

    if "class" not in obj:
        raise at("v3.schema.missing_field", "missing field `class`")
    class_token = as_str(obj["class"])
    if class_token is None:
        raise at("v3.schema.type", "`class` must be a string")
    if class_token == "unknown":
        raise at(
            "v3.schema.class",
            "`class` is `unknown`, which is reserved and forbidden in version 3",
        )
    if class_token not in CLASSES:
        raise at(
            "v3.schema.class",
            f"unknown class `{class_token}`, expected matrix, embedding_matrix, norm, bias, mask, constant or auxiliary",
        )
    klass = class_token

    if not shape and klass not in BUFFERS:
        raise at(
            "v3.schema.shape",
            f"rank 0 is allowed only for `constant` and `auxiliary`, not `{klass}`",
        )
    if klass == "mask":
        dtype_ok = dtype_token == "U8"
    else:
        dtype_ok = dtype_token != "U8"
    if not dtype_ok:
        raise at(
            "v3.schema.dtype",
            f"dtype `{dtype_token}` is not allowed for class `{klass}`",
        )
    check_matrix(obj, klass, label)

    tensor_role: list[str] = []
    if obj.get("tensor_role") is not None:
        items = as_array(obj["tensor_role"])
        if items is None:
            raise at("v3.schema.type", "`tensor_role` must be an array")
        if len(items) > MAX_DIMENSIONS:
            raise at(
                "v3.schema.limit",
                f"`tensor_role` has {len(items)} entries, allowed range is 0..={MAX_DIMENSIONS}",
            )
        seen_roles: set[str] = set()
        for role_index, item in enumerate(items):
            role = as_str(item)
            if role is None:
                raise at("v3.schema.type", f"`tensor_role[{role_index}]` must be a string")
            if role not in ROLES:
                raise at("v3.schema.type", f"unknown tensor role `{role}`")
            if role in seen_roles:
                raise at("v3.schema.type", f"`tensor_role` repeats `{role}`")
            seen_roles.add(role)
            tensor_role.append(role)

    orientation = None
    if obj.get("orientation") is not None:
        token = as_str(obj["orientation"])
        if token is None:
            raise at("v3.schema.type", "`orientation` must be a string or null")
        if token not in ("linear_out_in", "conv1d_in_out"):
            raise at(
                "v3.schema.orientation",
                f"unknown orientation `{token}`, expected linear_out_in or conv1d_in_out",
            )
        orientation = token

    index_axis = None
    if obj.get("index_axis") is not None:
        axis = as_u64(obj["index_axis"])
        if axis is None:
            raise at("v3.schema.type", "`index_axis` must be 0, 1 or null")
        if axis > 1:
            raise at("v3.schema.index_axis", f"`index_axis` is {axis}, expected 0 or 1")
        index_axis = axis

    layer = None
    if obj.get("layer") is not None:
        layer_obj = as_object(obj["layer"])
        if layer_obj is None:
            raise at("v3.schema.layer", "`layer` must be an object")
        try:
            deny_unknown(layer_obj, ("index", "block"), "layer")
        except Rejected as rejected:
            raise at("v3.schema.layer", rejected.failure.detail)
        if "index" in layer_obj:
            layer_index = as_u64(layer_obj["index"])
            if layer_index is None:
                raise at("v3.schema.layer", "`layer.index` must be a non-negative integer")
        else:
            raise at("v3.schema.layer", "missing field `index` in layer")
        if "block" not in layer_obj:
            raise at("v3.schema.layer", "missing field `block` in layer")
        block = as_str(layer_obj["block"])
        if block is None:
            raise at("v3.schema.layer", "`layer.block` must be a string")
        if not block or byte_len(block) > MAX_TEXT:
            raise at("v3.schema.layer", f"`layer.block` must be 1..={MAX_TEXT} bytes")
        layer = {"index": layer_index, "block": block}

    grouping = None
    if obj.get("grouping") is not None:
        grouping = parse_grouping(obj["grouping"], label, shape)

    fusion = None
    if obj.get("fusion") is not None:
        fusion = parse_fusion(obj["fusion"], label, shape)

    norm_component = None
    if obj.get("norm_component") is not None:
        token = as_str(obj["norm_component"])
        if token is None:
            raise at("v3.schema.type", "`norm_component` must be a string or null")
        if token not in ("weight", "bias"):
            raise at(
                "v3.schema.type",
                f"unknown norm component `{token}`, expected weight or bias",
            )
        norm_component = token

    shared_group = None
    if obj.get("shared_group") is not None:
        token = as_str(obj["shared_group"])
        if token is None:
            raise at("v3.schema.type", "`shared_group` must be a string or null")
        if not valid_shared_group(token):
            raise at(
                "v3.schema.shared_group",
                f"`shared_group` is `{token}`, expected 1..=64 bytes matching ^[a-z][a-z0-9_]*$",
            )
        shared_group = token

    predicate = None
    if obj.get("predicate") is not None:
        predicate = parse_predicate(obj["predicate"], label)

    if obj.get("role_evidence") is not None:
        items = as_array(obj["role_evidence"])
        if items is None:
            raise at("v3.schema.type", "`role_evidence` must be an array")
        if len(items) > MAX_EVIDENCE:
            raise at(
                "v3.schema.limit",
                f"`role_evidence` has {len(items)} entries, allowed range is 0..={MAX_EVIDENCE}",
            )

    return {
        "name": name,
        "aliases": aliases,
        "shape": shape,
        "dtype": dtype_token,
        "sha256": sha256,
        "class": klass,
        "tensor_role": tensor_role,
        "orientation": orientation,
        "index_axis": index_axis,
        "layer": layer,
        "grouping": grouping,
        "fusion": fusion,
        "norm_component": norm_component,
        "shared_group": shared_group,
        "predicate": predicate,
    }


def check_shared_groups(entries: list[dict]) -> None:
    order: list[str] = []
    groups: dict[str, list[dict]] = {}
    for entry in entries:
        label = entry["shared_group"]
        if label is None:
            continue
        if label not in groups:
            order.append(label)
            groups[label] = []
        groups[label].append(entry)
    for label in order:
        members = groups[label]
        if len(members) < 2:
            raise entry_fail(
                "v3.schema.shared_group",
                members[0]["name"],
                f"shared_group `{label}` has 1 member, expected at least 2",
            )
        first = members[0]
        for other in members[1:]:
            mismatch = None
            if first["class"] != other["class"]:
                mismatch = ("class", first["class"], other["class"])
            elif first["shape"] != other["shape"]:
                mismatch = ("shape", "", "")
            elif first["dtype"] != other["dtype"]:
                mismatch = ("dtype", first["dtype"], other["dtype"])
            elif first["predicate"] != other["predicate"]:
                mismatch = ("predicate", "", "")
            elif first["sha256"] != other["sha256"]:
                mismatch = ("sha256", "", "")
            if mismatch is not None:
                field_name, left, right = mismatch
                values = "" if not left else f" (`{left}` vs `{right}`)"
                raise entry_fail(
                    "v3.schema.shared_group",
                    other["name"],
                    f"shared_group `{label}` members differ in `{field_name}`{values}",
                )


def _reject_constant(_token: str) -> Any:
    raise ValueError("non-finite number")


def parse_document(raw: bytes) -> dict:
    if len(raw) > MAX_DOCUMENT_BYTES:
        raise fail(
            "v3.schema.limit",
            f"document is {len(raw)} bytes, limit is {MAX_DOCUMENT_BYTES}",
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise fail("v3.schema.type", "document is not valid UTF-8")
    if text.startswith("\ufeff"):
        raise fail("v3.schema.type", "document starts with a byte-order mark")
    try:
        value = json.loads(text, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        raise fail("v3.schema.type", "document is not valid JSON")
    root = as_object(value)
    if root is None:
        raise fail("v3.schema.type", "`document` must be an object")

    deny_unknown(
        root,
        ("format", "version", "model", "architecture", "rules", "provenance", "absent", "tensors"),
        "root",
    )
    token = text_at(require(root, "format", "root"), "v3.schema.format", "format")
    if token != FORMAT_TOKEN:
        raise fail(
            "v3.schema.format",
            f"`format` is `{token}`, expected `{FORMAT_TOKEN}`",
        )
    version = as_i64(require(root, "version", "root"))
    if version is None:
        raise fail("v3.schema.version", "`version` must be an integer")
    if version != VERSION:
        raise fail("v3.schema.version", f"`version` is {version}, expected {VERSION}")

    model_files = model_block(require(root, "model", "root"))
    architecture = architecture_block(require(root, "architecture", "root"))
    rules = rules_block(require(root, "rules", "root"))
    provenance_block(require(root, "provenance", "root"))
    absent = absent_block(require(root, "absent", "root"))

    tensors = as_array(require(root, "tensors", "root"))
    if tensors is None:
        raise fail("v3.schema.type", "`tensors` must be an array")
    if not tensors or len(tensors) > MAX_ENTRIES:
        raise fail(
            "v3.schema.limit",
            f"`tensors` has {len(tensors)} entries, allowed range is 1..={MAX_ENTRIES}",
        )
    absent_names = {item["name"] for item in absent}
    alias_owner: dict[str, str] = {}
    names: set[str] = set()
    entries = []
    for index, item in enumerate(tensors):
        entry = parse_entry(item, index, rules, names, alias_owner, absent_names)
        entries.append(entry)
    check_shared_groups(entries)

    return {
        "model_files": model_files,
        "architecture": architecture,
        "rules": rules,
        "absent": absent,
        "tensors": entries,
    }


# --------------------------------------------------------------------------
# Profile (contract §5.1, §6.4, §7.3)
# --------------------------------------------------------------------------


def config_key(key: str, detail: str) -> Rejected:
    return Rejected(Failure("v3.profile.config_key", key, f"`config.{key}`: {detail}"))


def profile_slot(key: str, name: str, klass: str, shape: list[int], **extra: Any) -> dict:
    slot = {
        "key": key,
        "name": name,
        "class": klass,
        "shape": list(shape),
        "dtype": "U8" if klass == "mask" else "F16",
        "tensor_role": [],
        "index_axis": None,
        "layer": None,
        "fusion": None,
        "norm_component": None,
        "shared_group": None,
        "predicate": None,
    }
    slot.update(extra)
    return slot


def derive_gpt_neox(config: dict) -> dict:
    for key in CONSUMED_KEYS:
        if key not in config:
            raise config_key(key, "missing")
    architectures = as_array(config.get("architectures"))
    if not architectures:
        raise config_key("architectures", "must be a non-empty array of strings")
    klass = as_str(architectures[0])
    if klass is None:
        raise config_key("architectures", "must be a non-empty array of strings")

    def integer(key: str) -> int:
        if key not in config:
            raise config_key(key, "missing")
        value = as_u64(config[key])
        if value is None or value == 0:
            raise config_key(key, "must be a positive integer")
        return value

    def number(key: str) -> float:
        if key not in config:
            raise config_key(key, "missing")
        value = as_f64(config[key])
        if value is None or value != value or value in (float("inf"), float("-inf")):
            raise config_key(key, "must be a finite number")
        return value

    model_type = as_str(config.get("model_type"))
    if model_type is None:
        raise config_key("model_type", "must be a string")
    hidden = integer("hidden_size")
    heads = integer("num_attention_heads")
    intermediate = integer("intermediate_size")
    layers = integer("num_hidden_layers")
    positions = integer("max_position_embeddings")
    vocab = integer("vocab_size")
    rotary_pct = number("rotary_pct")
    rotary_base = number("rotary_emb_base")
    tie = as_bool(config.get("tie_word_embeddings"))
    if tie is None:
        raise config_key("tie_word_embeddings", "must be a boolean")

    if layers > MAX_LAYERS:
        raise config_key(
            "num_hidden_layers", f"is {layers}, allowed range is 1..={MAX_LAYERS}"
        )
    if hidden % heads != 0:
        raise config_key("num_attention_heads", f"does not divide `hidden_size` ({hidden})")
    if not (rotary_pct > 0.0 and rotary_pct <= 1.0):
        raise config_key("rotary_pct", f"is {rotary_pct}, allowed range is (0, 1]")
    head_dim = hidden // heads
    rotary = head_dim * rotary_pct
    if rotary != int(rotary):
        raise config_key(
            "rotary_pct", f"derives a fractional rotary dimension from head_dim {head_dim}"
        )
    rotary_dim = int(rotary)
    if rotary_dim < 2 or rotary_dim % 2 != 0:
        raise config_key(
            "rotary_pct",
            f"derives rotary dimension {rotary_dim}, expected an even integer \u2265 2",
        )
    if rotary_dim != ROPE_INV_FREQ_DIM:
        raise config_key(
            "rotary_pct",
            f"derives rotary dimension {rotary_dim}; this profile registers only {ROPE_INV_FREQ_DIM}",
        )
    if rotary_base != ROPE_INV_FREQ_BASE:
        raise config_key(
            "rotary_emb_base",
            f"is {rotary_base}; this profile registers only {ROPE_INV_FREQ_BASE}",
        )

    slots = [
        profile_slot(
            "input_embedding",
            "gpt_neox.embed_in.weight",
            "embedding_matrix",
            [vocab, hidden],
            tensor_role=["embedding_table"],
            index_axis=0,
        )
    ]
    if not tie:
        slots.append(
            profile_slot(
                "output_head",
                "embed_out.weight",
                "embedding_matrix",
                [vocab, hidden],
                tensor_role=["output_embedding"],
                index_axis=0,
            )
        )
    slots.append(
        profile_slot(
            "final_norm.weight",
            "gpt_neox.final_layer_norm.weight",
            "norm",
            [hidden],
            norm_component="weight",
        )
    )
    slots.append(
        profile_slot(
            "final_norm.bias",
            "gpt_neox.final_layer_norm.bias",
            "norm",
            [hidden],
            norm_component="bias",
        )
    )

    for index in range(layers):
        base = f"gpt_neox.layers.{index}"

        def layer(block: str) -> dict:
            return {"index": index, "block": block}

        def fused() -> dict:
            return {
                "kind": "fused_projection",
                "components": ["query", "key", "value"],
                "axis": 0,
                "splits": [hidden, hidden, hidden],
            }

        slots.extend(
            [
                profile_slot(
                    f"{index}:self_attn.qkv.weight",
                    f"{base}.attention.query_key_value.weight",
                    "matrix",
                    [3 * hidden, hidden],
                    layer=layer("self_attn.qkv"),
                    fusion=fused(),
                ),
                profile_slot(
                    f"{index}:self_attn.qkv.bias",
                    f"{base}.attention.query_key_value.bias",
                    "bias",
                    [3 * hidden],
                    layer=layer("self_attn.qkv"),
                    fusion=fused(),
                ),
                profile_slot(
                    f"{index}:self_attn.o_proj",
                    f"{base}.attention.dense.weight",
                    "matrix",
                    [hidden, hidden],
                    layer=layer("self_attn.o_proj"),
                ),
                profile_slot(
                    f"{index}:self_attn.o_proj.bias",
                    f"{base}.attention.dense.bias",
                    "bias",
                    [hidden],
                    layer=layer("self_attn.o_proj"),
                ),
                profile_slot(
                    f"{index}:mlp.up_proj",
                    f"{base}.mlp.dense_h_to_4h.weight",
                    "matrix",
                    [intermediate, hidden],
                    layer=layer("mlp.up_proj"),
                ),
                profile_slot(
                    f"{index}:mlp.up_proj.bias",
                    f"{base}.mlp.dense_h_to_4h.bias",
                    "bias",
                    [intermediate],
                    layer=layer("mlp.up_proj"),
                ),
                profile_slot(
                    f"{index}:mlp.down_proj",
                    f"{base}.mlp.dense_4h_to_h.weight",
                    "matrix",
                    [hidden, intermediate],
                    layer=layer("mlp.down_proj"),
                ),
                profile_slot(
                    f"{index}:mlp.down_proj.bias",
                    f"{base}.mlp.dense_4h_to_h.bias",
                    "bias",
                    [hidden],
                    layer=layer("mlp.down_proj"),
                ),
                profile_slot(
                    f"{index}:input_layernorm.weight",
                    f"{base}.input_layernorm.weight",
                    "norm",
                    [hidden],
                    layer=layer("input_layernorm"),
                    norm_component="weight",
                ),
                profile_slot(
                    f"{index}:input_layernorm.bias",
                    f"{base}.input_layernorm.bias",
                    "norm",
                    [hidden],
                    layer=layer("input_layernorm"),
                    norm_component="bias",
                ),
                profile_slot(
                    f"{index}:post_attention_layernorm.weight",
                    f"{base}.post_attention_layernorm.weight",
                    "norm",
                    [hidden],
                    layer=layer("post_attention_layernorm"),
                    norm_component="weight",
                ),
                profile_slot(
                    f"{index}:post_attention_layernorm.bias",
                    f"{base}.post_attention_layernorm.bias",
                    "norm",
                    [hidden],
                    layer=layer("post_attention_layernorm"),
                    norm_component="bias",
                ),
                profile_slot(
                    f"{index}:causal_mask",
                    f"{base}.attention.bias",
                    "mask",
                    [1, 1, positions, positions],
                    layer=layer("attention.causal_mask"),
                    shared_group="causal_mask",
                    predicate={"kind": "causal_mask_tril"},
                ),
                profile_slot(
                    f"{index}:masked_bias",
                    f"{base}.attention.masked_bias",
                    "constant",
                    [],
                    layer=layer("attention.masked_bias"),
                    predicate={"kind": "negative_infinity_scalar"},
                ),
                profile_slot(
                    f"{index}:inv_freq",
                    f"{base}.attention.rotary_emb.inv_freq",
                    "constant",
                    [ROPE_INV_FREQ_DIM // 2],
                    layer=layer("attention.rotary_inv_freq"),
                    predicate={
                        "kind": "rope_inv_freq",
                        "base": ROPE_INV_FREQ_BASE,
                        "dim": ROPE_INV_FREQ_DIM,
                    },
                ),
            ]
        )

    slots.sort(key=lambda slot: slot["name"].encode("utf-8"))
    return {
        "id": GPT_NEOX,
        "class": klass,
        "model_type": model_type,
        "tie_word_embeddings": tie,
        "slots": slots,
        "absent": [("embed_out.weight", "tied_embedding")] if tie else [],
    }


def resolve_profile(fingerprint: str, config: dict) -> dict:
    if fingerprint == GPT_NEOX:
        return derive_gpt_neox(config)
    raise Rejected(
        Failure("v3.profile.not_registered", "", f"fingerprint `{fingerprint}` is not registered")
    )


def compare_config(embedded: dict, file: dict) -> None:
    for key in CONSUMED_KEYS:
        left = embedded.get(key)
        right = file.get(key)
        if left is None and right is None:
            same = True
        elif type(left) is int and type(right) is int:
            same = left == right
        elif type(left) is float and type(right) is float:
            same = struct.pack("<d", left) == struct.pack("<d", right)
        elif type(left) is str and type(right) is str:
            same = left == right
        elif type(left) is bool and type(right) is bool:
            same = left == right
        elif type(left) is list and type(right) is list:
            same = left == right
        else:
            same = False
        if not same:
            raise Rejected(
                Failure(
                    "v3.source.sha256_mismatch",
                    key,
                    f"`config.{key}` differs between the document and the configuration file",
                )
            )


# --------------------------------------------------------------------------
# Source (Safetensors, read by offset)
# --------------------------------------------------------------------------


class SourceError(Exception):
    pass


class Source:
    def __init__(self, path: str):
        with open(path, "rb") as handle:
            data = handle.read()
        if len(data) < 8:
            raise SourceError(f"{path}: file is shorter than the header length prefix")
        self.data = data
        header_len = int.from_bytes(data[:8], "little")
        if header_len == 0 or header_len > MAX_DOCUMENT_BYTES:
            raise SourceError(f"{path}: header length {header_len} is out of range")
        region = 8 + header_len
        if region > len(data):
            raise SourceError(f"{path}: header runs past the end of the file")
        try:
            header = json.loads(
                data[8:region].decode("utf-8"),
                object_pairs_hook=_no_duplicate_pairs,
                parse_constant=_reject_constant,
            )
        except (ValueError, UnicodeDecodeError):
            raise SourceError(f"{path}: header is not valid JSON")
        if not isinstance(header, dict):
            raise SourceError(f"{path}: header is not an object")
        data_len = len(data) - region
        self.tensors: dict[str, dict] = {}
        for name, entry in header.items():
            if name == "__metadata__":
                if not isinstance(entry, dict) or not all(
                    isinstance(value, str) for value in entry.values()
                ):
                    raise SourceError(f"{path}: __metadata__ must map to strings")
                continue
            if not isinstance(entry, dict):
                raise SourceError(f"{path}: tensor {name} is not an object")
            dtype = entry.get("dtype")
            shape = entry.get("shape")
            offsets = entry.get("data_offsets")
            if not isinstance(dtype, str) or dtype not in DTYPES:
                raise SourceError(f"{path}: unsupported dtype {dtype}")
            if not isinstance(shape, list) or not all(as_u64(d) is not None for d in shape):
                raise SourceError(f"{path}: tensor {name} has an invalid shape")
            if not isinstance(offsets, list) or len(offsets) != 2:
                raise SourceError(f"{path}: tensor {name} has invalid data_offsets")
            start, end = as_u64(offsets[0]), as_u64(offsets[1])
            if start is None or end is None or start > end or end > data_len:
                raise SourceError(f"{path}: tensor {name} is out of bounds")
            elements = 1
            for dimension in shape:
                elements *= dimension
            if elements * DTYPES[dtype] != end - start:
                raise SourceError(f"{path}: tensor {name} byte length disagrees with its shape")
            self.tensors[name] = {
                "dtype": dtype,
                "shape": shape,
                "start": region + start,
                "end": region + end,
            }
        ordered = sorted(self.tensors.values(), key=lambda item: item["start"])
        expected = 0
        for tensor in ordered:
            if tensor["start"] - region != expected:
                raise SourceError(f"{path}: payloads are not contiguous")
            expected = tensor["end"] - region
        self._digests: dict[str, str] = {}

    def names(self) -> list[str]:
        return sorted(self.tensors, key=lambda name: name.encode("utf-8"))

    def tensor(self, name: str) -> dict | None:
        return self.tensors.get(name)

    def digest(self, name: str) -> str | None:
        if name in self._digests:
            return self._digests[name]
        tensor = self.tensors.get(name)
        if tensor is None or tensor["end"] < tensor["start"]:
            return None
        hasher = hashlib.sha256()
        offset = tensor["start"]
        while offset < tensor["end"]:
            take = min(65536, tensor["end"] - offset)
            hasher.update(self.data[offset : offset + take])
            offset += take
        value = hasher.hexdigest()
        self._digests[name] = value
        return value

    def read_payload(self, name: str) -> bytes | None:
        tensor = self.tensors.get(name)
        if tensor is None:
            return None
        return self.data[tensor["start"] : tensor["end"]]

    def read_logical(self, name: str, offset: int, length: int) -> bytes | None:
        """Read logical payload bytes, which for Safetensors is one contiguous run."""
        tensor = self.tensors.get(name)
        if tensor is None:
            return None
        start = tensor["start"] + offset
        end = start + length
        if offset < 0 or length < 0 or end > tensor["end"]:
            return None
        return self.data[start:end]

    def identity(self, name: str) -> tuple[str, str | None] | None:
        digest = self.digest(name)
        return None if digest is None else ("recomputed", digest)

    def container(self) -> "ContainerSource | None":
        return None


# --------------------------------------------------------------------------
# Container mode (P0-4Q §3-§5, §9). This mirrors `container.rs` decision for
# decision; the two implementations are compared line by line by
# `tests/test_manifest_v3_container_parity.py`.
# --------------------------------------------------------------------------

MAX_MANIFEST_BYTES = 67_108_864
DECLARATION_KEYS = ("fingerprint", "schema_version", "manifest_bytes", "manifest_sha256")
CLASS_VOCABULARY = (
    "matrix",
    "embedding_matrix",
    "norm",
    "bias",
    "mask",
    "constant",
    "auxiliary",
)
MATRIX_CLASSES = frozenset(("matrix", "embedding_matrix"))

# v0.1 dtype identifiers (`docs/format-v0.1.md` §5.1).
CONTAINER_DTYPES = {
    1: "U8",
    2: "I8",
    3: "F16",
    4: "BF16",
    5: "F32",
    6: "F64",
    7: "I16",
    8: "I32",
    9: "I64",
    10: "PACKED_U4",
    11: "PACKED_I4",
    12: "PACKED_U2",
    13: "PACKED_I2",
    14: "PACKED_U1",
    15: "PACKED_I1",
    16: "OPAQUE",
}

TENSOR_ENTRY_SIZE = 128
BLOCK_ENTRY_SIZE = 64


def is_lower_sha256(token: Any) -> bool:
    """§3.2 and §5.3 both say "64 lowercase hexadecimal digits"."""
    return (
        isinstance(token, str)
        and len(token) == 64
        and all(character in "0123456789abcdef" for character in token)
    )


def class_matches_rank(klass: str, rank: int) -> bool:
    """§4.1: which ranks a class admits."""
    if klass in MATRIX_CLASSES:
        return rank == 2
    if klass in ("norm", "bias"):
        return rank == 1
    if klass == "mask":
        return 1 <= rank <= 8
    return rank <= 8


def rank_requirement(klass: str) -> str:
    if klass in MATRIX_CLASSES:
        return "rank 2"
    if klass in ("norm", "bias"):
        return "rank 1"
    if klass == "mask":
        return "rank 1..=8"
    return "rank 0..=8"


class ContainerSource:
    """An HPSI v0.1 artifact read as an untrusted source.

    Only three things are read and nothing else: the declaration in
    `metadata.model.architecture`, the provenance in `user.source_tensors[]`, and
    the directories and payload blocks. Everything the container says about
    itself is a claim; `class_assurance` is computed per run (§4.2) and never read
    back.
    """

    def __init__(self, path: str):
        with open(path, "rb") as handle:
            data = handle.read()
        self.path = path
        self.data = data
        if len(data) < 128 or data[:4] != b"HPSI":
            raise SourceError(f"{path}: not an HPSI container")
        (major, minor, header_size, flags) = struct.unpack_from("<HHII", data, 4)
        if (major, minor) != (0, 1):
            raise SourceError(f"{path}: unsupported format version {major}.{minor}")
        if header_size != 128:
            raise SourceError(f"{path}: header size is {header_size}, expected 128")
        if flags != 0:
            raise SourceError(f"{path}: unknown header flags 0x{flags:x}")
        (
            file_size,
            metadata_offset,
            metadata_length,
            tensor_dir_offset,
            tensor_count,
            tensor_entry_size,
            block_dir_offset,
            block_count,
            block_entry_size,
            payload_offset,
            payload_length,
            integrity_offset,
            integrity_count,
            integrity_entry_size,
        ) = struct.unpack_from("<QQQQIIQIIQQQII", data, 16)
        if file_size != len(data):
            raise SourceError(
                f"{path}: header declares {file_size} bytes, the file has {len(data)}"
            )
        for offset, length, label in (
            (metadata_offset, metadata_length, "metadata"),
            (tensor_dir_offset, tensor_count * tensor_entry_size, "tensor directory"),
            (block_dir_offset, block_count * block_entry_size, "block directory"),
            (payload_offset, payload_length, "payload"),
            (integrity_offset, integrity_count * integrity_entry_size, "integrity"),
        ):
            if length and (offset < 128 or offset + length > len(data)):
                raise SourceError(f"{path}: {label} region is out of bounds")
        if tensor_entry_size != TENSOR_ENTRY_SIZE or block_entry_size != BLOCK_ENTRY_SIZE:
            raise SourceError(f"{path}: unexpected directory entry sizes")
        try:
            metadata = json.loads(
                data[metadata_offset : metadata_offset + metadata_length].decode("utf-8"),
                object_pairs_hook=_no_duplicate_pairs,
                parse_constant=_reject_constant,
            )
        except (ValueError, UnicodeDecodeError):
            raise SourceError(f"{path}: metadata is not valid JSON")
        if not isinstance(metadata, dict):
            raise SourceError(f"{path}: metadata is not an object")
        if metadata.get("format") != "hpsi" or metadata.get("metadata_version") != 1:
            raise SourceError(f"{path}: metadata is not a v0.1 metadata object")
        names = metadata.get("tensor_names")
        if not isinstance(names, list) or not all(
            isinstance(name, str) and name for name in names
        ):
            raise SourceError(f"{path}: tensor_names is not an array of names")
        if len(set(names)) != len(names):
            raise SourceError(f"{path}: duplicate tensor name")
        self.metadata = metadata
        self.tensor_names = names
        self.payload_offset = payload_offset
        self.payload_length = payload_length

        # Block directory: one 64-byte entry per block, grouped by tensor id.
        blocks_by_tensor: dict[int, list[dict]] = {}
        for index in range(block_count):
            base = block_dir_offset + index * BLOCK_ENTRY_SIZE
            (
                block_tensor_id,
                block_id,
                _block_flags,
                block_codec,
                _layout,
                logical_offset,
                logical_length,
                block_payload_offset,
                block_payload_length,
                _auxiliary_ref,
                _checksum_index,
                _reserved,
            ) = struct.unpack_from("<IIIHHQQQQQII", data, base)
            if logical_length == 0 or block_payload_length == 0:
                raise SourceError(f"{path}: block {index} has an empty range")
            if block_payload_offset + block_payload_length > payload_offset + payload_length:
                raise SourceError(
                    f"{path}: block {index} payload is outside the payload region"
                )
            blocks_by_tensor.setdefault(block_tensor_id, []).append(
                {
                    "block_id": block_id,
                    "codec": block_codec,
                    "logical_offset": logical_offset,
                    "logical_length": logical_length,
                    "payload_offset": block_payload_offset,
                    "payload_length": block_payload_length,
                }
            )
        self.artifacts: dict[str, dict] = {}
        for index in range(tensor_count):
            base = tensor_dir_offset + index * TENSOR_ENTRY_SIZE
            entry = data[base : base + TENSOR_ENTRY_SIZE]
            tensor_id = struct.unpack_from("<I", entry, 0)[0]
            rank = entry[4]
            dtype_id = entry[5]
            codec = struct.unpack_from("<H", entry, 6)[0]
            block_total = struct.unpack_from("<I", entry, 12)[0]
            first_block = struct.unpack_from("<Q", entry, 16)[0]
            logical_nbytes = struct.unpack_from("<Q", entry, 24)[0]
            dimensions = list(struct.unpack_from("<8Q", entry, 32))[:rank]
            name_ref = struct.unpack_from("<I", entry, 96)[0]
            if name_ref >= len(names):
                raise SourceError(f"{path}: tensor {index} has an out-of-range name reference")
            if rank > 8:
                raise SourceError(f"{path}: tensor {index} has rank {rank}")
            if any(dimension == 0 for dimension in dimensions):
                raise SourceError(f"{path}: tensor {index} has a zero dimension")
            dtype = CONTAINER_DTYPES.get(dtype_id)
            if dtype is None:
                raise SourceError(f"{path}: tensor {index} has unknown dtype id {dtype_id}")
            own = blocks_by_tensor.get(tensor_id, [])
            if len(own) != block_total:
                raise SourceError(f"{path}: tensor {index} block count disagrees")
            own.sort(key=lambda block: block["block_id"])
            cursor = 0
            for expected_id, block in enumerate(own):
                if block["block_id"] != expected_id:
                    raise SourceError(f"{path}: tensor {index} block ids are not contiguous")
                if block["logical_offset"] != cursor:
                    raise SourceError(
                        f"{path}: tensor {index} logical ranges are not contiguous"
                    )
                cursor += block["logical_length"]
            if cursor != logical_nbytes:
                raise SourceError(f"{path}: tensor {index} logical length disagrees")
            width = {
                "U8": 1,
                "I8": 1,
                "F16": 2,
                "BF16": 2,
                "F32": 4,
                "F64": 8,
                "I16": 2,
                "I32": 4,
                "I64": 8,
            }.get(dtype)
            if width is not None:
                elements = 1
                for dimension in dimensions:
                    elements *= dimension
                if elements * width != logical_nbytes:
                    raise SourceError(
                        f"{path}: tensor {index} logical length disagrees with its shape"
                    )
            if first_block > block_count:
                raise SourceError(f"{path}: tensor {index} first block is out of range")
            self.artifacts[names[name_ref]] = {
                "dtype": dtype,
                "shape": dimensions,
                "codec": codec,
                "logical_nbytes": logical_nbytes,
                "blocks": own,
            }

        unparsed: list[Failure] = []
        self.declaration_state, self.declaration = self._parse_declaration(unparsed)
        self.provenance, self.duplicates = self._parse_provenance(unparsed)
        self.unparsed = unparsed

        # Source identities: every payload tensor by its own name, except the
        # generated VQ payloads, which belong to a quantized source tensor and
        # have no identity of their own; plus every quantized source name, which
        # has no payload of its own but is still a tensor the document describes.
        generated = set()
        for name, entry in self.provenance.items():
            if entry["quantized"]:
                generated.add(f"{name}.hpsi_vq.codebook")
                generated.add(f"{name}.hpsi_vq.indices")
        self.tensors: dict[str, dict] = {}
        self.codecs: dict[str, int] = {}
        for name, artifact in self.artifacts.items():
            if name in generated:
                continue
            blocks = artifact["blocks"]
            self.codecs[name] = artifact["codec"]
            self.tensors[name] = {
                "dtype": artifact["dtype"],
                "shape": artifact["shape"],
                "start": blocks[0]["payload_offset"] if blocks else 0,
                "end": (
                    blocks[-1]["payload_offset"] + blocks[-1]["payload_length"]
                    if blocks
                    else 0
                ),
            }
        for name, entry in self.provenance.items():
            if not entry["quantized"]:
                continue
            # No codec entry: a quantized source tensor has no payload this
            # verifier can decode, and D24's RAW requirement is about payloads
            # that are hashed or submitted to a predicate. Its span is empty
            # because there is no payload of its own.
            self.tensors[name] = {
                "dtype": entry["source_dtype"] or "",
                "shape": entry["source_shape"] or [],
                "start": 0,
                "end": 0,
            }
        self._digests: dict[str, str] = {}

    # -- declaration and provenance ---------------------------------------

    @staticmethod
    def _declaration_failure(detail: str) -> Failure:
        return Failure("v3.binding.declaration", "", detail)

    def _parse_declaration(self, unparsed: list[Failure]):
        model = self.metadata.get("model")
        if not isinstance(model, dict) or "architecture" not in model:
            return "absent", None
        value = model["architecture"]
        if not isinstance(value, dict):
            unparsed.append(
                self._declaration_failure(
                    "`metadata.model.architecture` must be an object with exactly the four "
                    "keys `fingerprint`, `schema_version`, `manifest_bytes` and "
                    "`manifest_sha256`"
                )
            )
            return "malformed", None
        for key in value:
            if key not in DECLARATION_KEYS:
                unparsed.append(
                    self._declaration_failure(
                        f"`metadata.model.architecture` has unexpected key `{key}`; the object "
                        "is closed to the four keys of the binding contract"
                    )
                )
                return "malformed", None
        for key in DECLARATION_KEYS:
            if key not in value:
                unparsed.append(
                    self._declaration_failure(
                        f"`metadata.model.architecture` is missing `{key}`"
                    )
                )
                return "malformed", None
            if value[key] is None:
                unparsed.append(
                    self._declaration_failure(
                        f"`metadata.model.architecture.{key}` must not be null"
                    )
                )
                return "malformed", None
        failed = None
        fingerprint = value["fingerprint"]
        if not isinstance(fingerprint, str):
            failed = self._declaration_failure(
                "`metadata.model.architecture.fingerprint` must be a string"
            )
        elif not valid_fingerprint(fingerprint):
            failed = self._declaration_failure(
                f"`metadata.model.architecture.fingerprint` is `{fingerprint}`, which is not "
                "`hpsi-fp/<family>/<major>`"
            )
        schema_version = value["schema_version"]
        if failed is None and (
            not isinstance(schema_version, int) or isinstance(schema_version, bool)
        ):
            failed = self._declaration_failure(
                "`metadata.model.architecture.schema_version` must be an integer"
            )
        manifest_bytes = value["manifest_bytes"]
        if failed is None:
            if not isinstance(manifest_bytes, int) or isinstance(manifest_bytes, bool):
                failed = self._declaration_failure(
                    "`metadata.model.architecture.manifest_bytes` must be an integer"
                )
            elif not 1 <= manifest_bytes <= MAX_MANIFEST_BYTES:
                failed = self._declaration_failure(
                    f"`metadata.model.architecture.manifest_bytes` is {manifest_bytes}, "
                    f"outside 1..={MAX_MANIFEST_BYTES}"
                )
        manifest_sha256 = value["manifest_sha256"]
        if failed is None:
            if not isinstance(manifest_sha256, str):
                failed = self._declaration_failure(
                    "`metadata.model.architecture.manifest_sha256` must be a string"
                )
            elif not is_lower_sha256(manifest_sha256):
                failed = self._declaration_failure(
                    f"`metadata.model.architecture.manifest_sha256` is `{manifest_sha256}`, "
                    "which is not 64 lowercase hexadecimal digits"
                )
        if failed is not None:
            unparsed.append(failed)
            return "malformed", None
        return (
            "present",
            {
                "fingerprint": fingerprint,
                "schema_version": schema_version,
                "manifest_bytes": manifest_bytes,
                "manifest_sha256": manifest_sha256,
            },
        )

    def _parse_provenance(self, unparsed: list[Failure]):
        entries: dict[str, dict] = {}
        duplicates: list[str] = []
        user = self.metadata.get("user")
        array = user.get("source_tensors") if isinstance(user, dict) else None
        if not isinstance(array, list):
            return entries, duplicates
        for item in array:
            if not isinstance(item, dict):
                unparsed.append(
                    self._declaration_failure(
                        "`user.source_tensors` must be an array of objects"
                    )
                )
                continue
            name = item.get("name")
            if not isinstance(name, str):
                unparsed.append(
                    self._declaration_failure(
                        "every `user.source_tensors` entry needs a string `name`"
                    )
                )
                continue
            entry = {
                "name": name,
                "class": None,
                "class_token": None,
                "disposition": item.get("disposition")
                if isinstance(item.get("disposition"), str)
                else None,
                "source_sha256": None,
                "source_dtype": item.get("source_dtype")
                if isinstance(item.get("source_dtype"), str)
                else None,
                "source_shape": None,
                "tensor_role": item.get("tensor_role")
                if isinstance(item.get("tensor_role"), str)
                else None,
            }
            if "class" in item:
                token = item["class"]
                if isinstance(token, str):
                    entry["class_token"] = token
                    if token in CLASS_VOCABULARY:
                        entry["class"] = token
                    elif token == "unknown":
                        unparsed.append(
                            Failure(
                                "v3.binding.declaration",
                                name,
                                f"`{name}`: `class` is `unknown`, which the contract reserves "
                                "and forbids in a container",
                            )
                        )
                    else:
                        unparsed.append(
                            Failure(
                                "v3.binding.declaration",
                                name,
                                f"`{name}`: `class` is `{token}`, outside the vocabulary "
                                "`matrix`, `embedding_matrix`, `norm`, `bias`, `mask`, "
                                "`constant`, `auxiliary`",
                            )
                        )
                else:
                    unparsed.append(
                        Failure(
                            "v3.binding.declaration",
                            name,
                            f"`{name}`: `class` must be a string",
                        )
                    )
            if "source_sha256" in item:
                token = item["source_sha256"]
                if isinstance(token, str) and is_lower_sha256(token):
                    entry["source_sha256"] = token
                elif isinstance(token, str):
                    unparsed.append(
                        Failure(
                            "v3.binding.declaration",
                            name,
                            f"`{name}`: `source_sha256` is `{token}`, which is not 64 "
                            "lowercase hexadecimal digits",
                        )
                    )
                else:
                    unparsed.append(
                        Failure(
                            "v3.binding.declaration",
                            name,
                            f"`{name}`: `source_sha256` must be a string",
                        )
                    )
            shape = item.get("source_shape")
            if isinstance(shape, list) and all(as_u64(value) is not None for value in shape):
                entry["source_shape"] = [as_u64(value) for value in shape]
            entry["quantized"] = entry["disposition"] == "quantize_vq"
            if name in entries:
                if name not in duplicates:
                    duplicates.append(name)
                continue
            entries[name] = entry
        return entries, duplicates

    # -- source interface -------------------------------------------------

    def names(self) -> list[str]:
        return sorted(self.tensors, key=lambda name: name.encode("utf-8"))

    def tensor(self, name: str) -> dict | None:
        return self.tensors.get(name)

    def container(self) -> "ContainerSource":
        return self

    def codec(self, name: str) -> int | None:
        return self.codecs.get(name)

    def rank(self, name: str) -> int | None:
        entry = self.provenance.get(name)
        if entry is not None and entry["quantized"]:
            return None if entry["source_shape"] is None else len(entry["source_shape"])
        artifact = self.artifacts.get(name)
        if artifact is not None:
            return len(artifact["shape"])
        if entry is not None and entry["source_shape"] is not None:
            return len(entry["source_shape"])
        return None

    def digest(self, name: str) -> str | None:
        """`payload_sha256` (§5.1): the block payloads in increasing `block_id`."""
        if name in self._digests:
            return self._digests[name]
        artifact = self.artifacts.get(name)
        if artifact is None or not artifact["blocks"]:
            return None
        hasher = hashlib.sha256()
        for block in artifact["blocks"]:
            start = block["payload_offset"]
            end = start + block["payload_length"]
            hasher.update(self.data[start:end])
        value = hasher.hexdigest()
        self._digests[name] = value
        return value

    def identity(self, name: str) -> tuple[str, str | None] | None:
        """§4.2/§5.4: what can be compared for this source identity."""
        entry = self.provenance.get(name)
        if entry is not None and entry["quantized"]:
            digest = entry["source_sha256"]
            return ("declared", digest) if digest is not None else ("unavailable", None)
        digest = self.digest(name)
        return None if digest is None else ("recomputed", digest)

    def read_logical(self, name: str, offset: int, length: int) -> bytes | None:
        artifact = self.artifacts.get(name)
        if artifact is None or offset < 0 or length < 0:
            return None
        out = bytearray()
        cursor = offset
        remaining = length
        while remaining > 0:
            block = next(
                (
                    item
                    for item in artifact["blocks"]
                    if item["logical_offset"] <= cursor
                    < item["logical_offset"] + item["logical_length"]
                ),
                None,
            )
            if block is None:
                return None
            inside = cursor - block["logical_offset"]
            available = block["logical_length"] - inside
            take = min(remaining, available)
            start = block["payload_offset"] + inside
            out += self.data[start : start + take]
            cursor += take
            remaining -= take
        return bytes(out)

    def read_payload(self, name: str) -> bytes | None:
        artifact = self.artifacts.get(name)
        if artifact is None:
            return None
        return self.read_logical(name, 0, artifact["logical_nbytes"])

    def class_state(self, document: dict, name: str, identity_verified: bool) -> str:
        """§4.2: the class state of one compared tensor for this run."""
        entry = self.provenance.get(name)
        container_class = entry["class"] if entry is not None else None
        described = next(
            (item for item in document["tensors"] if item["name"] == name), None
        )
        document_class = described["class"] if described is not None else None
        if container_class is None and document_class is None:
            return "none"
        if container_class is None:
            return "manifest_declared"
        if document_class is None:
            return "container_declared"
        if container_class != document_class:
            return "none"
        if identity_verified and self.declaration_state == "present":
            return "confirmed"
        return "container_declared"


def check_binding(
    document: dict,
    container: ContainerSource,
    mode: str,
    document_bytes: int,
    document_sha256: str,
) -> list[Failure]:
    """P0-4Q §9.1 plane `binding`: does this document describe this container?"""
    failures: list[Failure] = list(container.unparsed)

    for name in container.duplicates:
        failures.append(
            Failure(
                "v3.binding.metadata_duplicate",
                name,
                f"`user.source_tensors` has more than one entry named `{name}`; the verifier "
                "does not choose between them",
            )
        )

    if container.declaration_state == "absent":
        if mode == "required":
            failures.append(
                Failure(
                    "v3.binding.required",
                    "",
                    "the container declares no `metadata.model.architecture`, and "
                    "`--binding required` requires one",
                )
            )
        else:
            failures.append(
                Failure(
                    BINDING_UNDECLARED,
                    "",
                    "the container declares no `metadata.model.architecture`, and "
                    "`--binding optional` treats that as a finding",
                )
            )
    elif container.declaration_state == "present":
        declaration = container.declaration
        if declaration["manifest_bytes"] != document_bytes:
            failures.append(
                Failure(
                    "v3.binding.manifest_bytes",
                    "",
                    f"`manifest_bytes` is {declaration['manifest_bytes']}, the document is "
                    f"{document_bytes} bytes",
                )
            )
        if declaration["manifest_sha256"] != document_sha256:
            failures.append(
                Failure(
                    "v3.binding.manifest_sha256",
                    "",
                    f"`manifest_sha256` is `{declaration['manifest_sha256']}`, the document's "
                    f"SHA-256 is `{document_sha256}`",
                )
            )
        if declaration["schema_version"] != VERSION:
            failures.append(
                Failure(
                    "v3.binding.schema_version",
                    "",
                    f"`schema_version` is {declaration['schema_version']}, expected {VERSION}",
                )
            )
        if declaration["fingerprint"] != document["architecture"]["fingerprint"]:
            failures.append(
                Failure(
                    "v3.binding.fingerprint",
                    "",
                    f"`fingerprint` is `{declaration['fingerprint']}`, the document declares "
                    f"`{document['architecture']['fingerprint']}`",
                )
            )

    tensor_names = set(container.tensor_names)
    for name in sorted(container.provenance, key=lambda item: item.encode("utf-8")):
        entry = container.provenance[name]
        # §8.1 line 9. A quantized source tensor has no payload tensor named after
        # itself by construction, so "present in tensor_names" would declare every
        # conforming VQ import an orphan.
        if name in tensor_names:
            present = True
        elif entry["quantized"]:
            present = (
                f"{name}.hpsi_vq.codebook" in container.artifacts
                and f"{name}.hpsi_vq.indices" in container.artifacts
            )
        else:
            present = False
        if not present:
            failures.append(
                Failure(
                    "v3.binding.metadata_orphan",
                    name,
                    f"`{name}` has a `user.source_tensors` entry but is not in the "
                    "container's `tensor_names`",
                )
            )
        if entry["class"] is not None:
            rank = container.rank(name)
            if rank is not None and not class_matches_rank(entry["class"], rank):
                failures.append(
                    Failure(
                        "v3.binding.class_rank",
                        name,
                        f"`{name}`: class `{entry['class']}` requires "
                        f"{rank_requirement(entry['class'])}, the container's tensor has "
                        f"rank {rank}",
                    )
                )
        if entry["source_sha256"] is not None and not entry["quantized"]:
            failures.append(
                Failure(
                    "v3.binding.declaration",
                    name,
                    f"`{name}`: `source_sha256` must not be recorded for a `preserve_raw` "
                    "tensor, where it is recomputable",
                )
            )
        described = next(
            (item for item in document["tensors"] if item["name"] == name), None
        )
        if described is None:
            continue
        if entry["class"] is not None and entry["class"] != described["class"]:
            failures.append(
                Failure(
                    "v3.binding.class_conflict",
                    name,
                    f"`{name}`: the container declares class `{entry['class']}`, the document "
                    f"declares `{described['class']}`",
                )
            )
        role = entry["tensor_role"]
        if role is not None:
            container_role = role.strip()
            document_roles = [
                token for token in described["tensor_role"] if token != "unknown"
            ]
            if (
                container_role
                and container_role != "unknown"
                and document_roles
                and container_role not in document_roles
            ):
                rendered = ", ".join(f"`{token}`" for token in document_roles)
                failures.append(
                    Failure(
                        "v3.binding.role_conflict",
                        name,
                        f"`{name}`: the container declares tensor_role `{container_role}`, "
                        f"the document declares [{rendered}]",
                    )
                )
    return failures


def summarize(
    document: dict,
    container: ContainerSource,
    mode: str,
    report: "Report",
) -> list[str]:
    """The two aggregate lines of §9.4."""
    violated = {line.name for line in report.lines if line.severity == VIOLATION}
    compared = {
        name for name in container.names() if container.identity(name) is not None
    }
    counts = {
        "recomputed": 0,
        "declared": 0,
        "unavailable": 0,
        "confirmed": 0,
        "container_declared": 0,
        "manifest_declared": 0,
        "none": 0,
    }
    for name in sorted(compared, key=lambda item: item.encode("utf-8")):
        identity = container.identity(name)
        if identity is not None:
            counts[identity[0]] += 1
        counts[container.class_state(document, name, name not in violated)] += 1

    if container.declaration_state == "present":
        fingerprint = container.declaration["fingerprint"]
        manifest = container.declaration["manifest_sha256"]
        declared = "sim"
    else:
        fingerprint = "-"
        manifest = "-"
        declared = "nao"
    return [
        f"vinculo: modo={mode} declarado={declared} fingerprint={fingerprint} "
        f"manifesto={manifest}",
        "identidade: "
        f"recomputada={counts['recomputed']} declarada={counts['declared']} "
        f"indisponivel={counts['unavailable']} classes: "
        f"confirmadas={counts['confirmed']} so_container={counts['container_declared']} "
        f"so_manifesto={counts['manifest_declared']} ausentes={counts['none']}",
    ]


def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key}")
        result[key] = value
    return result


# --------------------------------------------------------------------------
# Planes 3 and 4
# --------------------------------------------------------------------------


def shape_text(shape: list[int]) -> str:
    return "[" + ", ".join(str(value) for value in shape) + "]"


def _assurance_label(container_mode: bool, kind: str) -> str:
    """The `assurance=` label of §5.4, appended only in container mode.

    The 74 golden lines of Safetensors mode are byte-frozen and that mode has
    exactly one possible label, so printing it there would change lines whose
    meaning already cannot vary.
    """
    return f" (assurance={kind})" if container_mode else ""


def _recomputed_digest(source, name: str) -> str | None:
    """§5.1: only a recomputable digest may be compared across tensors."""
    identity = source.identity(name)
    if identity is None or identity[0] != "recomputed":
        return None
    return identity[1]


def _container_source_failures(document: dict, container) -> list[Failure]:
    """The two source conditions only a container can raise (§8.1 lines 15, 16).

    `sha256_unverifiable` is raised per described tensor in `check_source`; these
    two are properties of the artifact set.
    """
    failures: list[Failure] = []
    # D24: only the RAW codec has a decoder, so a payload under any other codec
    # can be neither hashed nor submitted to a predicate.
    for name in container.names():
        codec = container.codec(name)
        if codec is not None and codec != 1:
            failures.append(
                Failure(
                    "v3.source.codec_unsupported",
                    name,
                    f"`{name}`: codec is {codec}, and only the RAW codec (1) can be verified",
                )
            )
    # §8.1 line 16: a non-matrix class may not be quantized. The document is the
    # architectural authority, so it decides what the tensor is; the container's
    # own class is consulted only when the document does not describe the tensor.
    for name in sorted(container.provenance, key=lambda item: item.encode("utf-8")):
        entry = container.provenance[name]
        if entry["disposition"] != "quantize_vq":
            continue
        described = next(
            (item for item in document["tensors"] if item["name"] == name), None
        )
        klass = described["class"] if described is not None else entry["class"]
        if klass is None or klass in MATRIX_CLASSES:
            continue
        failures.append(
            Failure(
                "v3.source.disposition_incompatible",
                name,
                f"`{name}`: class `{klass}` must be `preserve_raw`, but the container "
                "records `quantize_vq`",
            )
        )
    return failures


def check_source(
    document: dict, profile: dict, source: "Source | ContainerSource", config_file: bytes | None
) -> list[Failure]:
    failures: list[Failure] = []
    container_mode = source.container() is not None
    for entry in document["tensors"]:
        name = entry["name"]
        tensor = source.tensor(name)
        if tensor is None:
            failures.append(
                Failure(
                    "v3.source.missing",
                    name,
                    f"`{name}` is described but not present in the source",
                )
            )
            continue
        if tensor["shape"] != entry["shape"]:
            failures.append(
                Failure(
                    "v3.source.shape_mismatch",
                    name,
                    f"`{name}`: source shape {shape_text(tensor['shape'])} differs from declared {shape_text(entry['shape'])}",
                )
            )
        if tensor["dtype"] != entry["dtype"]:
            failures.append(
                Failure(
                    "v3.source.dtype_mismatch",
                    name,
                    f"`{name}`: source dtype {tensor['dtype']} differs from declared {entry['dtype']}",
                )
            )
        declared = entry["sha256"]
        if declared is not None:
            identity = source.identity(name)
            label = _assurance_label(container_mode, identity[0]) if identity else ""
            if identity is None:
                failures.append(
                    Failure("v3.source.missing", name, f"`{name}`: payload could not be read")
                )
            elif identity[0] == "recomputed":
                if identity[1] != declared:
                    failures.append(
                        Failure(
                            "v3.source.sha256_mismatch",
                            name,
                            f"`{name}`: payload sha256 is `{identity[1]}`, declared "
                            f"`{declared}`{label}",
                        )
                    )
            elif identity[0] == "declared":
                if identity[1] != declared:
                    failures.append(
                        Failure(
                            "v3.source.sha256_mismatch",
                            name,
                            f"`{name}`: declared source_sha256 is `{identity[1]}`, the "
                            f"document declares `{declared}`{label}",
                        )
                    )
            else:
                failures.append(
                    Failure(
                        SHA256_UNVERIFIABLE,
                        name,
                        f"`{name}`: the tensor is `quantize_vq` and the container records no "
                        f"`source_sha256`, so the document's digest `{declared}` cannot be "
                        f"compared{label}",
                    )
                )
    if source.container() is not None:
        failures.extend(_container_source_failures(document, source.container()))

    described = set()
    for entry in document["tensors"]:
        described.add(entry["name"])
        described.update(entry["aliases"])
    for name in source.names():
        if name in described:
            continue
        failures.append(
            Failure(
                "v3.source.omitted",
                name,
                f"`{name}` is present in the source but not described",
            )
        )

    for absent in document["absent"]:
        if source.tensor(absent["name"]) is not None:
            failures.append(
                Failure(
                    "v3.source.absent_present",
                    absent["name"],
                    f"`{absent['name']}` is declared absent ({absent['reason']}) but present in the source",
                )
            )

    order: list[str] = []
    groups: dict[str, list[str]] = {}
    for entry in document["tensors"]:
        label = entry["shared_group"]
        if label is None:
            continue
        if label not in groups:
            order.append(label)
            groups[label] = []
        groups[label].append(entry["name"])
    for label in order:
        members = groups[label]
        reference = _recomputed_digest(source, members[0])
        if reference is None:
            continue
        for member in members[1:]:
            digest = _recomputed_digest(source, member)
            if digest is None:
                continue
            if digest != reference:
                failures.append(
                    Failure(
                        "v3.source.shared_group_unequal",
                        member,
                        f"`{member}`: payload sha256 is `{digest}`, but shared_group `{label}` requires `{reference}`",
                    )
                )

    if not profile["tie_word_embeddings"]:
        left = _recomputed_digest(source, "gpt_neox.embed_in.weight")
        right = _recomputed_digest(source, "embed_out.weight")
        if left is not None and right is not None and left == right:
            failures.append(
                Failure(
                    "v3.source.tied_payload_equal",
                    "embed_out.weight",
                    "`embed_out.weight`: payload sha256 equals `gpt_neox.embed_in.weight`, but the configuration declares untied embeddings",
                )
            )

    declared_file = document["architecture"]["config_file"]
    if config_file is None:
        failures.append(
            Failure(
                CONFIG_FILE_UNVERIFIED,
                declared_file["path"],
                f"`{declared_file['path']}`: the configuration file was not supplied, so `architecture.config_file` was not verified",
            )
        )
    else:
        observed = hashlib.sha256(config_file).hexdigest()
        if len(config_file) != declared_file["bytes"]:
            failures.append(
                Failure(
                    "v3.source.sha256_mismatch",
                    declared_file["path"],
                    f"`{declared_file['path']}`: configuration file is {len(config_file)} bytes, declared {declared_file['bytes']}",
                )
            )
        if observed != declared_file["sha256"]:
            failures.append(
                Failure(
                    "v3.source.sha256_mismatch",
                    declared_file["path"],
                    f"`{declared_file['path']}`: configuration file sha256 is `{observed}`, declared `{declared_file['sha256']}`",
                )
            )
        try:
            parsed = json.loads(config_file.decode("utf-8"), parse_constant=_reject_constant)
        except (ValueError, UnicodeDecodeError):
            failures.append(
                Failure(
                    "v3.source.sha256_mismatch",
                    declared_file["path"],
                    f"`{declared_file['path']}`: configuration file is not valid JSON",
                )
            )
        else:
            try:
                compare_config(document["architecture"]["config"], parsed)
            except Rejected as rejected:
                failure = rejected.failure
                failures.append(
                    Failure(failure.code, declared_file["path"], failure.detail)
                )
    return failures


def check_content(document: dict, source: "Source | ContainerSource") -> list[Failure]:
    failures = []
    container_mode = source.container() is not None
    for entry in document["tensors"]:
        predicate = entry["predicate"]
        if predicate is None:
            continue
        # A tensor the source does not carry was already reported as
        # `v3.source.missing`. Scoped to container mode so the frozen
        # Safetensors lines do not move (§9.1).
        if container_mode and source.tensor(entry["name"]) is None:
            continue
        problem = check_predicate(entry, predicate, source)
        if problem is not None:
            failures.append(
                Failure(
                    "v3.content.predicate",
                    entry["name"],
                    f"`{entry['name']}`: predicate `{predicate['kind']}` failed: {problem}",
                )
            )
    return failures


def hex_bytes(data: bytes) -> str:
    return " ".join(f"{byte:02x}" for byte in data)


def check_predicate(entry: dict, predicate: dict, source: Source) -> str | None:
    kind = predicate["kind"]
    if kind == "causal_mask_tril":
        shape = entry["shape"]
        if len(shape) != 4:
            return f"shape is {shape_text(shape)}, expected [1, 1, R, R]"
        side = shape[2]
        if side == 0 or shape[3] != side:
            return f"shape is {shape_text(shape)}, expected [1, 1, R, R]"
        if entry["dtype"] != "U8":
            return f"dtype is {entry['dtype']}, expected U8"
        tensor = source.tensor(entry["name"])
        if tensor is None:
            return "payload is not present"
        length = max(tensor["end"] - tensor["start"], 0)
        expected = side * side
        if length != expected:
            return f"payload is {length} bytes, expected exactly {expected}"
        if side > 1_048_576:
            return f"mask side {side} exceeds the readable bound"
        for index in range(side):
            row = source.read_logical(entry["name"], index * side, side)
            if row is None or len(row) != side:
                return "payload could not be read"
            ones = index + 1
            for column, byte in enumerate(row):
                want = 1 if column < ones else 0
                if byte != want:
                    return (
                        f"row {index} column {column} is {byte}, expected {want} (lower triangle inclusive)"
                    )
        return None
    if kind == "negative_infinity_scalar":
        if entry["shape"]:
            return f"shape is {shape_text(entry['shape'])}, expected [] (rank 0)"
        expected = {
            "F16": b"\x00\xfc",
            "BF16": b"\x00\xff",
            "F32": b"\x00\x00\x80\xff",
        }.get(entry["dtype"])
        if expected is None:
            return "dtype U8 is not a float type"
        payload = source.read_payload(entry["name"])
        if payload is None:
            return "payload is not present"
        if len(payload) != len(expected):
            return f"payload is {len(payload)} bytes, expected exactly {len(expected)}"
        if payload != expected:
            return f"payload bits are {hex_bytes(payload)}, expected {hex_bytes(expected)}"
        return None
    if kind == "rope_inv_freq":
        dim = predicate.get("dim", ROPE_INV_FREQ_DIM)
        base = predicate.get("base", ROPE_INV_FREQ_BASE)
        if dim != ROPE_INV_FREQ_DIM or base != ROPE_INV_FREQ_BASE:
            return f"no frozen reference is registered for base {base}, dim {dim}"
        if entry["dtype"] != "F16":
            return f"dtype is {entry['dtype']}, expected F16"
        itemsize = DTYPES[entry["dtype"]]
        expected = ROPE_INV_FREQ_BYTES
        if len(expected) != (dim // 2) * itemsize:
            return "frozen reference length disagrees with the declared dim"
        payload = source.read_payload(entry["name"])
        if payload is None:
            return "payload is not present"
        if len(payload) != len(expected):
            return f"payload is {len(payload)} bytes, expected exactly {len(expected)}"
        if payload != expected:
            index = next(
                (i for i, (left, right) in enumerate(zip(payload, expected)) if left != right), 0
            )
            return (
                f"element {index // itemsize} differs: payload {hex_bytes(payload[index:index + 1])} "
                f"vs frozen {hex_bytes(expected[index:index + 1])}"
            )
        return None
    return f"unknown predicate `{kind}`"


# --------------------------------------------------------------------------
# Report and orchestration
# --------------------------------------------------------------------------


@dataclass
class Line:
    severity: str
    code: str
    name: str
    detail: str

    def render(self) -> str:
        label = "violacao" if self.severity == VIOLATION else "achado"
        return f"{label} {self.code}: {self.detail}"


@dataclass
class Report:
    fingerprint: str = ""
    lines: list[Line] = field(default_factory=list)
    # Present only in container mode (§9.4).
    summary: list[str] | None = None

    def push(self, severity: str, failure: Failure) -> None:
        self.lines.append(Line(severity, failure.code, failure.name, failure.detail))

    def violations(self) -> int:
        return sum(1 for line in self.lines if line.severity == VIOLATION)

    def findings(self) -> int:
        return sum(1 for line in self.lines if line.severity == FINDING)

    def exit_code(self) -> int:
        if any(
            line.severity == VIOLATION and exit_two_of(line.code) for line in self.lines
        ):
            return 2
        return 1 if self.violations() else 0

    def sort(self) -> None:
        self.lines.sort(
            key=lambda line: (
                plane_of(line.code),
                line.code,
                line.name.encode("utf-8"),
                line.detail.encode("utf-8"),
            )
        )

    def render(self) -> list[str]:
        rendered = [line.render() for line in self.lines]
        fingerprint = self.fingerprint or "-"
        rendered.append(
            f"resumo: violacoes={self.violations()} achados={self.findings()} fingerprint={fingerprint}"
        )
        if self.summary is not None:
            rendered.extend(self.summary)
        return rendered


def severity_for(failure: Failure, document: dict) -> str:
    if failure.code == "v3.profile.unexpected_tensor":
        return VIOLATION if document["rules"]["unknown_tensors_reject"] else FINDING
    if failure.code == "v3.source.omitted":
        return VIOLATION if document["rules"]["require_all_source_tensors"] else FINDING
    if failure.code in (CONFIG_FILE_UNVERIFIED, SHA256_UNVERIFIABLE):
        return FINDING
    return VIOLATION


def render_shape(shape: list[int]) -> str:
    return "[" + ", ".join(str(value) for value in shape) + "]"


def render_layer(layer: dict | None) -> str:
    if layer is None:
        return "null"
    return f"index={layer['index']} block=`{layer['block']}`"


def render_roles(roles: list[str]) -> str:
    if not roles:
        return "[]"
    return "[" + ", ".join(f"`{role}`" for role in roles) + "]"


def render_optional(value: Any) -> str:
    return "null" if value is None else str(value)


def render_number(value: float) -> str:
    if value == int(value) and abs(value) < 9.007199254740992e15:
        return str(int(value))
    return "0x" + struct.pack(">d", value).hex()


def render_fusion(fusion: dict | None) -> str:
    if fusion is None:
        return "null"
    splits = "[" + ", ".join(str(value) for value in fusion["splits"]) + "]"
    return (
        f"components={render_roles(fusion['components'])} "
        f"axis={fusion['axis']} splits={splits}"
    )


def render_predicate(predicate: dict | None) -> str:
    if predicate is None:
        return "null"
    if "base" in predicate and "dim" in predicate:
        return (
            f"kind=`{predicate['kind']}` base={render_number(predicate['base'])} "
            f"dim={predicate['dim']}"
        )
    return f"kind=`{predicate['kind']}`"


def compare_slot(slot: dict, entry: dict) -> Failure | None:
    def at(code: str, detail: str) -> Failure:
        return Failure(code, entry["name"], detail)

    name = entry["name"]
    if entry["class"] != slot["class"]:
        return at(
            "v3.profile.class_mismatch",
            f"`{name}`: class is `{entry['class']}`, profile requires `{slot['class']}`",
        )
    if entry["shape"] != slot["shape"]:
        return at(
            "v3.profile.shape_mismatch",
            f"`{name}`: shape is {render_shape(entry['shape'])}, profile requires {render_shape(slot['shape'])}",
        )
    if entry["dtype"] != slot["dtype"]:
        return at(
            "v3.profile.dtype_mismatch",
            f"`{name}`: dtype is {entry['dtype']}, profile requires {slot['dtype']}",
        )
    if entry["layer"] != slot["layer"]:
        return at(
            "v3.profile.layer_mismatch",
            f"`{name}`: layer is {render_layer(entry['layer'])}, profile requires {render_layer(slot['layer'])}",
        )
    if sorted(entry["tensor_role"]) != sorted(slot["tensor_role"]):
        return at(
            "v3.profile.role_mismatch",
            f"`{name}`: tensor_role is {render_roles(entry['tensor_role'])}, profile requires {render_roles(slot['tensor_role'])}",
        )
    if entry["index_axis"] != slot["index_axis"]:
        return at(
            "v3.profile.index_axis_mismatch",
            f"`{name}`: index_axis is {render_optional(entry['index_axis'])}, profile requires {render_optional(slot['index_axis'])}",
        )
    if entry["norm_component"] != slot["norm_component"]:
        return at(
            "v3.profile.norm_component_mismatch",
            f"`{name}`: norm_component is {render_optional(entry['norm_component'])}, profile requires {render_optional(slot['norm_component'])}",
        )
    if entry["fusion"] != slot["fusion"]:
        return at(
            "v3.profile.fusion_mismatch",
            f"`{name}`: fusion is {render_fusion(entry['fusion'])}, profile requires {render_fusion(slot['fusion'])}",
        )
    if entry["shared_group"] != slot["shared_group"]:
        return at(
            "v3.profile.shared_group_mismatch",
            f"`{name}`: shared_group is {render_optional(entry['shared_group'])}, profile requires {render_optional(slot['shared_group'])}",
        )
    if entry["predicate"] != slot["predicate"]:
        return at(
            "v3.profile.predicate_mismatch",
            f"`{name}`: predicate is {render_predicate(entry['predicate'])}, profile requires {render_predicate(slot['predicate'])}",
        )
    return None


def check_profile(document: dict, profile: dict) -> tuple[Failure | None, list[tuple[str, Failure]]]:
    architecture = document["architecture"]
    if architecture["class"] != profile["class"]:
        return (
            Failure(
                "v3.profile.architecture_mismatch",
                "",
                f"`architecture.class` is `{architecture['class']}`, profile `{profile['id']}` requires `{profile['class']}`",
            ),
            [],
        )
    if architecture["model_type"] != profile["model_type"]:
        return (
            Failure(
                "v3.profile.architecture_mismatch",
                "",
                f"`architecture.model_type` is `{architecture['model_type']}`, profile `{profile['id']}` requires `{profile['model_type']}`",
            ),
            [],
        )

    head_described = any(entry["name"] == "embed_out.weight" for entry in document["tensors"])
    if profile["tie_word_embeddings"] and head_described:
        return (
            Failure(
                "v3.profile.tied_mismatch",
                "embed_out.weight",
                "`config.tie_word_embeddings` is true but the document describes `embed_out.weight`",
            ),
            [],
        )
    if not profile["tie_word_embeddings"] and not head_described:
        return (
            Failure(
                "v3.profile.tied_mismatch",
                "embed_out.weight",
                "`config.tie_word_embeddings` is false but the document does not describe `embed_out.weight`",
            ),
            [],
        )

    for name, reason in profile["absent"]:
        found = next((item for item in document["absent"] if item["name"] == name), None)
        if found is None:
            return (
                Failure(
                    "v3.profile.absent_required",
                    name,
                    f"`{name}` must be declared absent with reason `{reason}`",
                ),
                [],
            )
        if found["reason"] != reason:
            return (
                Failure(
                    "v3.profile.tied_mismatch",
                    name,
                    f"`{name}` is declared absent with reason `{found['reason']}`, expected `{reason}`",
                ),
                [],
            )
    for item in document["absent"]:
        if not any(name == item["name"] for name, _ in profile["absent"]):
            return (
                Failure(
                    "v3.profile.absent_unexpected",
                    item["name"],
                    f"`{item['name']}` is declared absent but profile `{profile['id']}` does not expect it",
                ),
                [],
            )

    covered = [False] * len(document["tensors"])
    for slot in profile["slots"]:
        index = next(
            (
                position
                for position, entry in enumerate(document["tensors"])
                if entry["name"] == slot["name"] or slot["name"] in entry["aliases"]
            ),
            None,
        )
        if index is None:
            continue
        covered[index] = True
        failure = compare_slot(slot, document["tensors"][index])
        if failure is not None:
            return (failure, [])

    accumulated: list[tuple[str, Failure]] = []
    for slot in profile["slots"]:
        described = any(
            entry["name"] == slot["name"] or slot["name"] in entry["aliases"]
            for entry in document["tensors"]
        )
        if not described:
            accumulated.append(
                (
                    VIOLATION,
                    Failure(
                        "v3.profile.missing_slot",
                        slot["name"],
                        f"`{slot['name']}` (slot `{slot['key']}`) is not described",
                    ),
                )
            )
    for index, entry in enumerate(document["tensors"]):
        if covered[index]:
            continue
        failure = Failure(
            "v3.profile.unexpected_tensor",
            entry["name"],
            f"`{entry['name']}` has no slot in profile `{profile['id']}`",
        )
        accumulated.append((severity_for(failure, document), failure))
    return (None, accumulated)


def verify(
    document_bytes: bytes,
    source: "Source | ContainerSource",
    config_file: bytes | None,
    mode: str | None = None,
) -> Report:
    """Verify one document against one source.

    `mode` is `None` in Safetensors mode and `optional`/`required` in container
    mode; it is part of the input, so it appears in the `vinculo:` line.
    """
    report = Report()
    try:
        document = parse_document(document_bytes)
    except Rejected as rejected:
        report.push(VIOLATION, rejected.failure)
        report.sort()
        return report

    report.fingerprint = document["architecture"]["fingerprint"]
    container = source.container() if mode is not None else None

    # Plane 1.5 — `binding`, container mode only. A violation stops the run: a
    # document that belongs to another container must not produce 94
    # `v3.source.missing` lines (§9.2).
    if container is not None:
        failures = check_binding(
            document, container, mode, len(document_bytes), hashlib.sha256(document_bytes).hexdigest()
        )
        stops = False
        for failure in failures:
            severity = FINDING if failure.code == BINDING_UNDECLARED else VIOLATION
            if severity == VIOLATION:
                stops = True
            report.push(severity, failure)
        if stops:
            report.summary = summarize(document, container, mode, report)
            report.sort()
            return report

    try:
        profile = resolve_profile(
            document["architecture"]["fingerprint"], document["architecture"]["config"]
        )
    except Rejected as rejected:
        report.push(VIOLATION, rejected.failure)
        if container is not None:
            report.summary = summarize(document, container, mode, report)
        report.sort()
        return report

    failure, accumulated = check_profile(document, profile)
    if failure is not None:
        report.push(VIOLATION, failure)
    elif accumulated:
        for severity, item in accumulated:
            report.push(severity, item)
    else:
        for item in check_source(document, profile, source, config_file):
            report.push(severity_for(item, document), item)
        for item in check_content(document, source):
            report.push(VIOLATION, item)

    if container is not None:
        report.summary = summarize(document, container, mode, report)
    report.sort()
    return report


USAGE = (
    "usage: python tools/manifest_v3.py <document.json> "
    "(--source <weights.safetensors> | --container <model.hpsi>) "
    "[--config <config.json>] [--binding optional|required]"
)


def main(argv: list[str]) -> int:
    document = None
    source = None
    container = None
    binding = None
    config = None
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument == "--source":
            index += 1
            if index >= len(argv):
                return _usage()
            source = argv[index]
        elif argument == "--container":
            index += 1
            if index >= len(argv):
                return _usage()
            container = argv[index]
        elif argument == "--binding":
            index += 1
            if index >= len(argv) or argv[index] not in ("optional", "required"):
                token = argv[index] if index < len(argv) else ""
                print(
                    f"hpsi: --binding takes `optional` or `required`, not `{token}`",
                    file=sys.stderr,
                )
                return _usage()
            binding = argv[index]
        elif argument == "--config":
            index += 1
            if index >= len(argv):
                return _usage()
            config = argv[index]
        elif argument.startswith("--"):
            print(f"hpsi: unknown flag `{argument}`", file=sys.stderr)
            return 2
        elif document is None:
            document = argument
        else:
            return _usage()
        index += 1
    if document is None:
        return _usage()
    # §13: `--source` and `--container` are mutually exclusive and exactly one is
    # required; `--binding` only exists with `--container`.
    if (source is None) == (container is None):
        if source is not None and container is not None:
            print("hpsi: --source and --container are mutually exclusive", file=sys.stderr)
        else:
            print("hpsi: one of --source or --container is required", file=sys.stderr)
        return _usage()
    if binding is not None and container is None:
        print("hpsi: --binding requires --container", file=sys.stderr)
        return _usage()
    mode = (binding or "optional") if container is not None else None

    try:
        with open(document, "rb") as handle:
            raw = handle.read(MAX_DOCUMENT_BYTES + 1)
        if len(raw) > MAX_DOCUMENT_BYTES:
            report = Report()
            report.push(
                VIOLATION,
                Failure(
                    "v3.schema.limit",
                    "",
                    f"document is {len(raw)} bytes, limit is {MAX_DOCUMENT_BYTES}",
                ),
            )
            report.sort()
            for line in report.render():
                print(line)
            return report.exit_code()
        config_bytes = None
        if config is not None:
            with open(config, "rb") as handle:
                config_bytes = handle.read(1024 * 1024 + 1)
            if len(config_bytes) > 1024 * 1024:
                print(f"hpsi: {config}: configuration file exceeds 1 MiB", file=sys.stderr)
                return 2
        if container is not None:
            source_reader = ContainerSource(container)
        else:
            source_reader = Source(source)
    except (OSError, SourceError) as error:
        print(f"hpsi: {error}", file=sys.stderr)
        return 2

    report = verify(raw, source_reader, config_bytes, mode)
    for line in report.render():
        print(line)
    return report.exit_code()


def _usage() -> int:
    print(f"hpsi: {USAGE}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
