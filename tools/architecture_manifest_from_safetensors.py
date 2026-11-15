#!/usr/bin/env python3
"""Deterministic generator for the HPSI architectural manifest, version 2.

The manifest is the external model definition the auditors compare a container
against. This tool produces one from the model's own artifacts, so the artifact is
reproducible instead of hand-written:

* a Safetensors file — its header for names, shapes and dtypes, and its payloads
  for the per-tensor SHA-256 that makes identity a matter of content;
* the model's ``config.json`` — the architecture facts, embedded verbatim;
* the model's identity — id, revision and license — stated explicitly by the
  caller, never guessed.

Nothing else is consulted: no timestamps, no environment variables, no host
paths, no model code, no network. The same inputs produce the same bytes on every
host, which is what makes the file reviewable in a diff.

What this tool does *not* do is decide architecture. It maps a source name to a
slot (a name is a label), writes the manifest and then hands the exact document it
is about to write to the existing version-2 parser, which owns the architectural
rules: config-derived shapes, dtype, slot coverage, layer ranges and grouping
arithmetic. Re-implementing those rules here would create a second definition that
drifts from the one the auditors enforce.

Canonical form of the output:

* fixed key order in every object this tool builds (``format``, ``version``,
  ``model``, ``architecture``, ``rules``, ``provenance``, ``tensors``; and inside
  each tensor entry ``name`` ... ``grouping``);
* tensors sorted by name, byte-wise;
* ``json.dumps(indent=1)`` — one space per level, ``", "``/``": "`` separators,
  ``ensure_ascii=True``;
* UTF-8 bytes with LF line endings and no trailing newline, written with
  ``write_bytes`` so no platform translates them.

The embedded ``architecture.config`` is an input value, not a structure this tool
reinterprets: its key order is preserved exactly as the caller supplied it, so the
manifest pins the configuration it was generated from.

Usage::

    python tools/architecture_manifest_from_safetensors.py \\
        --safetensors model.safetensors \\
        --config config.json \\
        --model-id HuggingFaceTB/SmolLM2-135M-Instruct \\
        --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac \\
        --license apache-2.0 \\
        --output smollm2.manifest.v2.json

    # compare against an existing manifest without writing anything
    python tools/architecture_manifest_from_safetensors.py ... --verify existing.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_hpsi_container import (  # noqa: E402
    ARCHITECTURE_MANIFEST_FORMAT,
    ArchitectureOracle,
    HpsiFormatError,
    SafeTensorFile,
)

# Identity of the generator, recorded in `provenance.generator`. It names the
# manifest schema generation, not this file: the tool itself is versioned by Git.
GENERATOR = "hpsi-manifest-gen/0.1"
MANIFEST_VERSION = 2

GROUP_SIZE = 8
CODEBOOK_SIZE = 16
CODEBOOK_COUNTS = (1, 2, 3, 4)
GROUPING_SCHEME = "hpsi_vq_v1"
SELECTOR_LAYOUT = "nibble_low_first"
VQ_ELIGIBLE_DTYPES = frozenset({"F16", "BF16", "F32"})

MAX_TENSORS = 1_000_000
MAX_LAYERS = 512
MAX_TEXT_BYTES = 1024
MAX_CONFIG_BYTES = 1024 * 1024
MAX_FILE_PATH_BYTES = 512
MAX_REVISION_BYTES = 64

EMBEDDING_NAME = "model.embed_tokens.weight"
FINAL_NORM_NAME = "model.norm.weight"
LAYER_MATRIX_BLOCKS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
LAYER_NORM_BLOCKS = ("input_layernorm", "post_attention_layernorm")

LAYER_NAME = re.compile(r"^model\.layers\.(0|[1-9][0-9]*)\.(.+)\.weight$")
REVISION = re.compile(r"^[0-9a-fA-F]{40}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ManifestGenerationError(ValueError):
    """An input cannot produce a valid manifest. Always names the input."""


def _text(
    value: Any,
    field: str,
    *,
    maximum: int = MAX_TEXT_BYTES,
    pattern: re.Pattern[str] | None = None,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManifestGenerationError(f"{field} must be a non-empty string")
    if len(value.encode("utf-8")) > maximum:
        raise ManifestGenerationError(f"{field} exceeds {maximum} bytes")
    if pattern is not None and not pattern.match(value):
        raise ManifestGenerationError(f"{field} does not match {pattern.pattern}")
    return value


def _relative_path(value: Any, field: str) -> str:
    """A relative POSIX path, as the version-2 schema requires.

    An absolute path or a parent component would put the host's layout into a
    distributed artifact, so both are refused rather than normalised. A Windows
    drive letter is refused too: ``C:/model.safetensors`` is absolute, and the
    version-2 validator's own path rule (which only looks for a leading ``/`` or a
    backslash) would otherwise let it through.
    """
    path = _text(value, field, maximum=MAX_FILE_PATH_BYTES)
    if path.startswith("/") or "\\" in path:
        raise ManifestGenerationError(
            f"{field} must be a relative POSIX path without backslashes"
        )
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ManifestGenerationError(
            f"{field} must not contain empty, '.' or '..' components"
        )
    if any(":" in part for part in parts):
        raise ManifestGenerationError(
            f"{field} must not contain ':' (a drive letter or stream name is an absolute path, not a relative one)"
        )
    return path


def load_config(path: str | Path) -> dict[str, Any]:
    """Read the model configuration, refusing anything but a JSON object.

    The document is embedded verbatim (see the module docstring), so this only
    bounds the read and checks the two fields the generator itself needs.
    """
    file_path = Path(path)
    try:
        raw = file_path.read_bytes()
    except OSError as error:
        raise ManifestGenerationError(f"cannot read config file {file_path}: {error}") from error
    if len(raw) > MAX_CONFIG_BYTES:
        raise ManifestGenerationError(
            f"config file {file_path} exceeds {MAX_CONFIG_BYTES} bytes"
        )
    try:
        config = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ManifestGenerationError(
            f"config file {file_path} is not valid UTF-8 JSON: {error}"
        ) from error
    if not isinstance(config, dict):
        raise ManifestGenerationError(f"config file {file_path} must contain a JSON object")
    _text(config.get("model_type"), f"{file_path}: model_type")
    architectures = config.get("architectures")
    if (
        not isinstance(architectures, list)
        or len(architectures) != 1
        or not isinstance(architectures[0], str)
        or not architectures[0].strip()
    ):
        raise ManifestGenerationError(
            f"config file {file_path}: `architectures` must name exactly one architecture"
        )
    layers = config.get("num_hidden_layers")
    if (
        isinstance(layers, bool)
        or not isinstance(layers, int)
        or not 1 <= layers <= MAX_LAYERS
    ):
        raise ManifestGenerationError(
            f"config file {file_path}: num_hidden_layers must be an integer in 1..={MAX_LAYERS}"
        )
    return config


def _classify(name: str, shape: list[int]) -> tuple[str, tuple[str, ...], str | None, dict | None]:
    """Map a source name to its class, roles, stated layout and structural slot.

    A name is a label: this decides only which slot an entry claims. Whether the
    claim is architecturally true is decided afterwards by the version-2 parser,
    against the shapes and the configuration.
    """
    if name == EMBEDDING_NAME:
        if len(shape) != 2:
            raise ManifestGenerationError(f"{name}: an embedding table must be rank 2")
        return "embedding_matrix", ("embedding_table",), None, None
    if name == FINAL_NORM_NAME:
        if len(shape) != 1:
            raise ManifestGenerationError(f"{name}: a final norm must be rank 1")
        return "norm", (), None, None
    match = LAYER_NAME.match(name)
    if match is None:
        raise ManifestGenerationError(
            f"{name}: unsupported tensor name; this generator covers Llama "
            "embedding, per-layer projections and norms, and the final norm"
        )
    index = int(match.group(1))
    block = match.group(2)
    if block in LAYER_MATRIX_BLOCKS:
        if len(shape) != 2:
            raise ManifestGenerationError(f"{name}: a projection must be rank 2")
        return "matrix", ("linear_projection",), "linear_out_in", {
            "index": index,
            "block": block,
        }
    if block in LAYER_NORM_BLOCKS:
        if len(shape) != 1:
            raise ManifestGenerationError(f"{name}: a layer norm must be rank 1")
        return "norm", (), None, {"index": index, "block": block}
    raise ManifestGenerationError(
        f"{name}: unsupported block {block!r}; this generator covers "
        f"{', '.join(LAYER_MATRIX_BLOCKS)} and {', '.join(LAYER_NORM_BLOCKS)}"
    )


def _grouping(
    shape: list[int], dtype: str, codebook_count: int, name: str
) -> dict[str, Any] | None:
    """The VQ grouping the importer can use for this tensor, or ``None``.

    ``None`` is the honest answer for a tensor the importer must preserve RAW:
    rank-1 tensors, dtypes outside F16/BF16/F32, and matrices whose column count
    is not a multiple of the group size. Declaring a grouping for those would be
    a claim the physical layout cannot satisfy.
    """
    if len(shape) != 2 or dtype not in VQ_ELIGIBLE_DTYPES or shape[1] % GROUP_SIZE:
        return None
    rows, cols = shape
    selectors = rows * (cols // GROUP_SIZE) * codebook_count
    return {
        "scheme": GROUPING_SCHEME,
        "group_size": GROUP_SIZE,
        "codebook_count": codebook_count,
        "codebook_shape": [codebook_count, CODEBOOK_SIZE, GROUP_SIZE],
        "selectors": selectors,
        "selector_layout": SELECTOR_LAYOUT,
    }


def _entry(name: str, tensor: Any, *, codebook_count: int) -> dict[str, Any]:
    """One tensor entry, in the canonical field order."""
    shape = [int(dimension) for dimension in tensor.shape]
    if not 1 <= len(shape) <= 8 or any(dimension <= 0 for dimension in shape):
        raise ManifestGenerationError(f"{name}: shape {shape} is not a valid tensor shape")
    _text(name, "tensor name", maximum=MAX_TEXT_BYTES)
    _text(tensor.dtype, f"{name}: dtype", maximum=32)
    parameter_class, roles, orientation, layer = _classify(name, shape)
    entry: dict[str, Any] = {
        "name": name,
        "aliases": [],
        "shape": shape,
        "dtype": tensor.dtype,
        "sha256": None,
        "parameter_class": parameter_class,
        "tensor_role": list(roles),
        "orientation": orientation,
    }
    if parameter_class == "embedding_matrix":
        entry["index_axis"] = 0
    if layer is not None:
        entry["layer"] = layer
    entry["grouping"] = _grouping(shape, tensor.dtype, codebook_count, name)
    return entry


def build_manifest(
    *,
    source: SafeTensorFile,
    config: dict[str, Any],
    model_id: str,
    revision: str,
    license: str,
    file_path: str,
    config_name: str,
    codebook_count: int,
) -> dict[str, Any]:
    """Assemble the manifest document from validated inputs."""
    model_id = _text(model_id, "model id")
    revision = _text(revision, "model revision", maximum=MAX_REVISION_BYTES, pattern=REVISION)
    license = _text(license, "model license")
    file_path = _relative_path(file_path, "file path")
    config_name = _relative_path(config_name, "config name")
    if codebook_count not in CODEBOOK_COUNTS:
        raise ManifestGenerationError(
            f"codebook count must be one of {CODEBOOK_COUNTS}, found {codebook_count}"
        )
    names = sorted(source.tensors)
    if not 1 <= len(names) <= MAX_TENSORS:
        raise ManifestGenerationError(
            f"source declares {len(names)} tensors; the manifest accepts 1..={MAX_TENSORS}"
        )
    entries = []
    for name in names:
        entry = _entry(name, source.tensors[name], codebook_count=codebook_count)
        entry["sha256"] = hashlib.sha256(source.raw_payload(name)).hexdigest()
        entries.append(entry)
    return {
        "format": ARCHITECTURE_MANIFEST_FORMAT,
        "version": MANIFEST_VERSION,
        "model": {
            "id": model_id,
            # The schema accepts either case, so the digest is normalised: a
            # commit id is case-insensitive and the file must not depend on how
            # the caller happened to type it.
            "revision": revision.lower(),
            "license": license,
            "files": [
                {
                    "path": file_path,
                    "bytes": len(source.raw),
                    "sha256": hashlib.sha256(source.raw).hexdigest(),
                }
            ],
        },
        "architecture": {
            "class": config["architectures"][0],
            "model_type": config["model_type"],
            # Copied verbatim: the embedded configuration is an input value, and
            # its key order is part of what the manifest pins.
            "config": dict(config),
        },
        "rules": {
            "unknown_tensors": "reject",
            "require_sha256": True,
            "require_all_source_tensors": True,
        },
        "provenance": {
            "generator": GENERATOR,
            "derived_from": [config_name, f"{file_path} header"],
        },
        "tensors": entries,
    }


def serialize(document: dict[str, Any]) -> bytes:
    """The canonical serialization: indent=1, ASCII escapes, UTF-8, LF, no newline."""
    payload = json.dumps(document, indent=1).encode("utf-8")
    # A serialization is only canonical if reading it back and writing it again is
    # the identity; this also catches any value that json cannot round-trip.
    if json.dumps(json.loads(payload), indent=1).encode("utf-8") != payload:
        raise ManifestGenerationError("canonical serialization is not stable")
    return payload


def generate(
    *,
    safetensors: str | Path,
    config_path: str | Path,
    model_id: str,
    revision: str,
    license: str,
    file_path: str | None = None,
    config_name: str | None = None,
    codebook_count: int = 1,
) -> tuple[dict[str, Any], bytes]:
    """Build and self-validate the manifest. Returns the document and its bytes."""
    source_path = Path(safetensors)
    try:
        source = SafeTensorFile(source_path)
    except OSError as error:
        raise ManifestGenerationError(
            f"cannot read safetensors file {source_path}: {error}"
        ) from error
    config = load_config(config_path)
    resolved_config_name = config_name if config_name is not None else Path(config_path).name
    document = build_manifest(
        source=source,
        config=config,
        model_id=model_id,
        revision=revision,
        license=license,
        file_path=file_path if file_path is not None else source_path.name,
        config_name=resolved_config_name,
        codebook_count=codebook_count,
    )
    payload = serialize(document)
    # Validate exactly what will be written: the bytes are parsed again, the
    # document object is not trusted to be what the parser would see.
    try:
        ArchitectureOracle.load_document(json.loads(payload), path=document["model"]["files"][0]["path"])
    except HpsiFormatError as error:
        raise ManifestGenerationError(f"generated manifest is invalid: {error}") from error
    return document, payload


def _describe_mismatch(existing: bytes, payload: bytes) -> str:
    if existing == payload:
        return "identical"
    if existing.replace(b"\r\n", b"\n") == payload:
        return (
            "the only difference is CRLF line endings, which is how Git checks a "
            "text file out; compare the canonical blob instead "
            "(git cat-file -p HEAD:<path>)"
        )
    existing_digest = hashlib.sha256(existing).hexdigest()
    payload_digest = hashlib.sha256(payload).hexdigest()
    return (
        f"byte mismatch: existing {len(existing)} B sha256={existing_digest}, "
        f"generated {len(payload)} B sha256={payload_digest}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate the deterministic HPSI architectural manifest (version 2) "
            "from a Safetensors file and the model configuration."
        )
    )
    parser.add_argument("--safetensors", required=True, help="source .safetensors file")
    parser.add_argument("--config", required=True, help="the model's config.json")
    parser.add_argument("--model-id", required=True, help="model id, e.g. org/name")
    parser.add_argument("--revision", required=True, help="40-hex commit of the snapshot")
    parser.add_argument("--license", required=True, help="license of the model, e.g. apache-2.0")
    parser.add_argument(
        "--file-path",
        default=None,
        help="relative path recorded for the source file (default: its basename)",
    )
    parser.add_argument(
        "--config-name",
        default=None,
        help="name recorded in provenance.derived_from (default: the config's basename)",
    )
    parser.add_argument(
        "--codebook-count",
        type=int,
        default=1,
        choices=CODEBOOK_COUNTS,
        help="codebooks per tensor in the declared grouping (default: 1)",
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", help="write the manifest here")
    target.add_argument(
        "--verify",
        help="compare the generated bytes with this manifest instead of writing",
    )
    args = parser.parse_args(argv)
    try:
        document, payload = generate(
            safetensors=args.safetensors,
            config_path=args.config,
            model_id=args.model_id,
            revision=args.revision,
            license=args.license,
            file_path=args.file_path,
            config_name=args.config_name,
            codebook_count=args.codebook_count,
        )
    except (ManifestGenerationError, HpsiFormatError, OSError) as error:
        print(f"hpsi-manifest-gen: {error}", file=sys.stderr)
        return 2

    digest = hashlib.sha256(payload).hexdigest()
    tensors = len(document["tensors"])
    if args.verify is not None:
        try:
            existing = Path(args.verify).read_bytes()
        except OSError as error:
            print(f"hpsi-manifest-gen: cannot read {args.verify}: {error}", file=sys.stderr)
            return 2
        outcome = _describe_mismatch(existing, payload)
        if outcome == "identical":
            print(f"OK: reproduced {args.verify} byte for byte ({tensors} tensors, sha256={digest})")
            return 0
        print(f"hpsi-manifest-gen: {args.verify}: {outcome}", file=sys.stderr)
        return 1
    output = Path(args.output)
    # write_bytes never translates line endings, so the artifact is the same on
    # every platform.
    try:
        output.write_bytes(payload)
    except OSError as error:
        print(f"hpsi-manifest-gen: cannot write {output}: {error}", file=sys.stderr)
        return 2
    print(f"wrote {output}: {len(payload)} B, {tensors} tensors, sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
