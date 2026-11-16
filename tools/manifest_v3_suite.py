#!/usr/bin/env python3
"""Materialise and run the manifest v3 case suite.

The suite is data: `tests/fixtures/manifest_v3/suite/cases.json` lists each case
as a base document plus RFC 6902 patches, an optional derived Safetensors file and
a configuration file. This tool turns a case into bytes so that both
implementations can be run over exactly the same input, and it captures the
frozen expectation (`golden-lines.json`) from the Rust binary:

    python tools/manifest_v3_suite.py --capture        # rewrite the golden
    python tools/manifest_v3_suite.py --check          # Rust and Python vs golden

The cases cover every one of the 56 codes of contract §10. A case may declare
`recompute_digests` — the tensor names whose declared `sha256` is rewritten to the
digest the derived source actually has. That is what makes an *internally
coherent* forgery possible: the document then agrees with the file on every digest
while the payload still is not what the profile says it must be, which is the only
situation plane 4 exists for.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SUITE = REPO / "tests" / "fixtures" / "manifest_v3" / "suite"
CASES = SUITE / "cases.json"
GOLDEN = SUITE / "golden-lines.json"
RUST = REPO / "target" / "debug" / "hpsi.exe"

ITEM_SIZES = {"F16": 2, "BF16": 2, "F32": 4, "U8": 1}


class SuiteError(RuntimeError):
    """A case cannot be materialised as written."""


# --------------------------------------------------------------------------
# Documents: base + RFC 6902 subset with `<tensor-name>` placeholders
# --------------------------------------------------------------------------


def resolve_path(document: dict, path: str) -> list:
    parts = []
    for part in path.split("/")[1:]:
        if part.startswith("<") and part.endswith(">"):
            name = part[1:-1]
            index = next(
                (
                    position
                    for position, item in enumerate(document["tensors"])
                    if item["name"] == name
                ),
                None,
            )
            if index is None:
                raise SuiteError(f"no tensor named {name}")
            parts.append(index)
        else:
            parts.append(int(part) if part.isdigit() else part)
    return parts


def apply_patches(document: dict, patches: list) -> dict:
    document = json.loads(json.dumps(document))
    # Removals first so that indices do not shift under later operations.
    order = {"remove": 0, "replace": 1, "add": 2}
    for patch in sorted(patches, key=lambda item: order[item["op"]]):
        parts = resolve_path(document, patch["path"])
        node = document
        for part in parts[:-1]:
            node = node[part]
        key = parts[-1]
        if patch["op"] == "remove":
            if isinstance(node, list):
                del node[key]
            else:
                node.pop(key, None)
        elif patch["op"] == "replace":
            if isinstance(node, list):
                node[key] = patch["value"]
            else:
                node[key] = patch["value"]
        else:
            if isinstance(node, dict):
                node[key] = patch["value"]
            elif key == "-":
                node.append(patch["value"])
            else:
                node.insert(key, patch["value"])
    return document


def materialize_document(case: dict) -> dict:
    base = json.loads((SUITE / case["base"]).read_text(encoding="utf-8"))
    if base.get("version") != 3:
        # A v2 document is a legitimate case (N37): it is returned untouched.
        return apply_patches(base, case.get("patches", []))
    return apply_patches(base, case.get("patches", []))


# --------------------------------------------------------------------------
# Sources: Safetensors surgery
# --------------------------------------------------------------------------


def read_source(path: Path) -> tuple[dict, dict[str, bytes]]:
    raw = path.read_bytes()
    header_len = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    meta = header.pop("__metadata__", None)
    region = 8 + header_len
    payloads = {}
    for name, entry in header.items():
        start, end = entry["data_offsets"]
        payloads[name] = raw[region + start : region + end]
    if meta is not None:
        header["__metadata__"] = meta
    return header, payloads


def write_source(path: Path, header: dict, payloads: dict[str, bytes], order: list[str]) -> None:
    meta = header.pop("__metadata__", None)
    body = {}
    offset = 0
    for name in order:
        payload = payloads[name]
        body[name] = {
            "dtype": header[name]["dtype"],
            "shape": header[name]["shape"],
            "data_offsets": [offset, offset + len(payload)],
        }
        offset += len(payload)
    encoded = dict(body)
    if meta is not None:
        encoded["__metadata__"] = meta
    text = json.dumps(encoded, separators=(",", ":")).encode("utf-8")
    path.write_bytes(
        len(text).to_bytes(8, "little") + text + b"".join(payloads[name] for name in order)
    )


def materialize_source(case: dict, workdir: Path, document: dict) -> Path:
    spec = case.get("source")
    if spec is None:
        raise SuiteError(f"{case['id']}: every v3 case needs a source")
    if isinstance(spec, str):
        path = SUITE / spec
        if case.get("recompute_digests"):
            header, payloads = read_source(path)
            recompute_digests(case, document, payloads)
        return path
    base = SUITE / spec["base"]
    header, payloads = read_source(base)
    order = sorted(name for name in header if name != "__metadata__")

    for name, shape in spec.get("reshape", {}).items():
        elements = 1
        for dimension in shape:
            elements *= dimension
        if elements * ITEM_SIZES[header[name]["dtype"]] != len(payloads[name]):
            raise SuiteError(f"{case['id']}: reshape of {name} changes the byte length")
        header[name]["shape"] = shape
    for name, dtype in spec.get("dtype", {}).items():
        if ITEM_SIZES[dtype] != ITEM_SIZES[header[name]["dtype"]]:
            raise SuiteError(f"{case['id']}: dtype change of {name} changes the byte length")
        header[name]["dtype"] = dtype
    for name, token in spec.get("bytes", {}).items():
        raw = bytes.fromhex(token)
        if len(raw) != len(payloads[name]):
            raise SuiteError(f"{case['id']}: payload change of {name} changes the byte length")
        payloads[name] = raw
    for name, source_name in spec.get("copy_payload", {}).items():
        payloads[name] = payloads[source_name]
    for entry in spec.get("add", []):
        name = entry["name"]
        raw = bytes.fromhex(entry["bytes"])
        elements = 1
        for dimension in entry["shape"]:
            elements *= dimension
        if elements * ITEM_SIZES[entry["dtype"]] != len(raw):
            raise SuiteError(f"{case['id']}: added tensor {name} has a wrong payload length")
        header[name] = {"dtype": entry["dtype"], "shape": entry["shape"]}
        payloads[name] = raw
        order.append(name)
    for name in spec.get("drop", []):
        header.pop(name, None)
        payloads.pop(name, None)
        order.remove(name)

    target = workdir / f"{case['id']}.safetensors"
    write_source(target, header, payloads, order)

    recompute_digests(case, document, payloads)
    return target


def recompute_digests(case: dict, document: dict, payloads: dict[str, bytes]) -> None:
    import hashlib

    for name in case.get("recompute_digests", []):
        if name not in payloads:
            raise SuiteError(f"{case['id']}: cannot recompute {name}")
        entry = next(item for item in document["tensors"] if item["name"] == name)
        entry["sha256"] = hashlib.sha256(payloads[name]).hexdigest()


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------


SOURCES = SUITE / "sources"


def case_inputs(case: dict, workdir: Path) -> tuple[bytes, Path, bytes | None]:
    document = materialize_document(case)
    committed = SOURCES / f"{case['id']}.safetensors"
    if committed.exists():
        source = committed
        if case.get("recompute_digests"):
            _, payloads = read_source(source)
            recompute_digests(case, document, payloads)
    else:
        source = materialize_source(case, workdir, document)
    if case.get("synthetic_large"):
        size = int(case["synthetic_large"])
        return b"{" + b" " * (size - 2) + b"}", source, None
    config = case.get("config")
    config_bytes = None
    if config:
        config_bytes = (SUITE / config).read_bytes()
    elif config is False:
        config_bytes = None
    encoded = json.dumps(document, indent=1, ensure_ascii=True).encode("utf-8")
    return encoded, source, config_bytes


def run_python(document: bytes, source: Path | None, config: bytes | None) -> list[str]:
    sys.path.insert(0, str(REPO / "tools"))
    import manifest_v3

    if source is None:
        reader = None
    else:
        reader = manifest_v3.Source(str(source))
    report = manifest_v3.verify(document, reader, config)
    return report.render(), report.exit_code()


def run_rust(document: bytes, source: Path | None, config: bytes | None, workdir: Path) -> tuple[list[str], int]:
    if not RUST.exists():
        raise SuiteError(f"{RUST} is not built")
    document_path = workdir / "document.json"
    document_path.write_bytes(document)
    command = [str(RUST), "manifest-verify", str(document_path), "--source", str(source)]
    if config is not None:
        config_path = workdir / "config.json"
        config_path.write_bytes(config)
        command += ["--config", str(config_path)]
    result = subprocess.run(command, capture_output=True, text=True, cwd=str(REPO))
    return [line for line in result.stdout.splitlines()], result.returncode


def cases() -> list[dict]:
    return json.loads(CASES.read_text(encoding="utf-8"))["cases"]


def sources() -> None:
    """Write the derived sources as committed fixtures.

    Deriving a Safetensors file is test scaffolding, not product behaviour: once
    the file exists, both implementations read it by path and the suite no longer
    depends on the surgery being identical in two languages.
    """
    SOURCES.mkdir(parents=True, exist_ok=True)
    written = 0
    workdir = Path(tempfile.mkdtemp(prefix="hpsi-v3-sources-"))
    try:
        for case in cases():
            spec = case.get("source")
            if not isinstance(spec, dict):
                continue
            document = materialize_document(case)
            target = materialize_source(case, workdir, document)
            (SOURCES / f"{case['id']}.safetensors").write_bytes(target.read_bytes())
            written += 1
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    print(f"{written} fontes derivadas em {SOURCES}")


def capture() -> None:
    golden = {}
    workdir = Path(tempfile.mkdtemp(prefix="hpsi-v3-suite-"))
    try:
        for case in cases():
            document, source, config = case_inputs(case, workdir)
            lines, code = run_rust(document, source, config, workdir)
            golden[case["id"]] = {"exit_code": code, "lines": lines}
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    GOLDEN.write_bytes(
        json.dumps(golden, indent=1, ensure_ascii=True).encode("utf-8")
    )
    print(f"{len(golden)} casos capturados em {GOLDEN}")


def check() -> int:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    failures = 0
    workdir = Path(tempfile.mkdtemp(prefix="hpsi-v3-suite-"))
    try:
        for case in cases():
            identifier = case["id"]
            document, source, config = case_inputs(case, workdir)
            rust_lines, rust_code = run_rust(document, source, config, workdir)
            python_lines, python_code = run_python(document, source, config)
            expected = golden[identifier]
            if rust_lines != expected["lines"] or rust_code != expected["exit_code"]:
                failures += 1
                print(f"RUST/OURO {identifier}")
            if python_lines != expected["lines"] or python_code != expected["exit_code"]:
                failures += 1
                print(f"PYTHON/OURO {identifier}")
            if rust_lines != python_lines or rust_code != python_code:
                failures += 1
                print(f"PARIDADE {identifier}")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    print(f"casos: {len(cases())}; falhas: {failures}")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--sources", action="store_true")
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    if options.sources:
        sources()
        return 0
    if options.capture:
        capture()
        return 0
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
