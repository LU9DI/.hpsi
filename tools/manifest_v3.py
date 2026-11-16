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

SCHEMA, PROFILE, SOURCE, CONTENT = 0, 1, 2, 3
PLANE_NAMES = ("schema", "profile", "source", "content")
VIOLATION, FINDING = "violation", "finding"

# (code, plane, exit_two, downgradable) — contract §10, 56 codes.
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
    ("v3.content.predicate", CONTENT, False, False),
)

CODE_INDEX = {entry[0]: entry for entry in CODES}
CONFIG_FILE_UNVERIFIED = "v3.source.config_file_unverified"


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


def check_source(document: dict, profile: dict, source: Source, config_file: bytes | None) -> list[Failure]:
    failures: list[Failure] = []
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
            observed = source.digest(name)
            if observed is None:
                failures.append(
                    Failure("v3.source.missing", name, f"`{name}`: payload could not be read")
                )
            elif observed != declared:
                failures.append(
                    Failure(
                        "v3.source.sha256_mismatch",
                        name,
                        f"`{name}`: payload sha256 is `{observed}`, declared `{declared}`",
                    )
                )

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
        reference = source.digest(members[0])
        if reference is None:
            continue
        for member in members[1:]:
            digest = source.digest(member)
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
        left = source.digest("gpt_neox.embed_in.weight")
        right = source.digest("embed_out.weight")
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


def check_content(document: dict, source: Source) -> list[Failure]:
    failures = []
    for entry in document["tensors"]:
        predicate = entry["predicate"]
        if predicate is None:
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
        length = tensor["end"] - tensor["start"]
        expected = side * side
        if length != expected:
            return f"payload is {length} bytes, expected exactly {expected}"
        if side > 1_048_576:
            return f"mask side {side} exceeds the readable bound"
        for index in range(side):
            offset = tensor["start"] + index * side
            row = source.data[offset : offset + side]
            if len(row) != side:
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
        return rendered


def severity_for(failure: Failure, document: dict) -> str:
    if failure.code == "v3.profile.unexpected_tensor":
        return VIOLATION if document["rules"]["unknown_tensors_reject"] else FINDING
    if failure.code == "v3.source.omitted":
        return VIOLATION if document["rules"]["require_all_source_tensors"] else FINDING
    if failure.code == CONFIG_FILE_UNVERIFIED:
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


def verify(document_bytes: bytes, source: Source, config_file: bytes | None) -> Report:
    report = Report()
    try:
        document = parse_document(document_bytes)
    except Rejected as rejected:
        report.push(VIOLATION, rejected.failure)
        report.sort()
        return report

    report.fingerprint = document["architecture"]["fingerprint"]
    try:
        profile = resolve_profile(
            document["architecture"]["fingerprint"], document["architecture"]["config"]
        )
    except Rejected as rejected:
        report.push(VIOLATION, rejected.failure)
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

    report.sort()
    return report


USAGE = (
    "usage: python tools/manifest_v3.py <document.json> "
    "--source <weights.safetensors> [--config <config.json>]"
)


def main(argv: list[str]) -> int:
    document = None
    source = None
    config = None
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument == "--source":
            index += 1
            if index >= len(argv):
                return _usage()
            source = argv[index]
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
    if document is None or source is None:
        return _usage()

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
        source_reader = Source(source)
    except (OSError, SourceError) as error:
        print(f"hpsi: {error}", file=sys.stderr)
        return 2

    report = verify(raw, source_reader, config_bytes)
    for line in report.render():
        print(line)
    return report.exit_code()


def _usage() -> int:
    print(f"hpsi: {USAGE}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
