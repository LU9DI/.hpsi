#!/usr/bin/env python3
"""Verifiable manifest of binaries/fixtures (never G9/GO, no license decision).

Completes the partial binary manifest (interrupted by GitHub 429):
- every binary artifact and fixture file present in the tree, with
  SHA-256, size, category and origin (in-tree path);
- external artifacts referenced by benchmarks/results/*.json (model
  files never committed, e.g. the pinned canonical fixture), deduped
  by hash with model/revision/license exactly as recorded there
  ("not-recorded" when absent -- never invented);
- repo license state recorded as-is: absence of a LICENSE file is an
  owner gate, this tool decides nothing about licensing/release;
- nothing is deleted, moved or renamed (ZIPs included); the manifest
  only observes. Drift between tree/results and the committed
  manifest fails tests/test_binary_fixture_manifest.py.

Stdlib only, no network. Usage:
  python3 tools/binary_fixture_manifest.py [--root .] [--out docs/binary-fixture-manifest.json]
  python3 tools/binary_fixture_manifest.py --check   # exit 1 on drift
"""
import argparse, hashlib, json, re, sys
from pathlib import Path

SCHEMA_VERSION = 1
MANIFEST_REL = "docs/binary-fixture-manifest.json"
BINARY_EXTS = {".zip", ".bin", ".npy", ".npz", ".pt", ".pth", ".onnx",
               ".safetensors", ".hpsi", ".gz", ".xz", ".bz2", ".zst",
               ".parquet", ".arrow", ".pkl", ".pickle", ".so", ".dll",
               ".dylib", ".a", ".o", ".wasm"}
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "dist", "build"}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REF_KEYS = ("model", "revision", "license", "source", "size", "bytes",
            "file", "filename", "path")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_entries(root: Path) -> list:
    entries = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if rel.as_posix() == MANIFEST_REL:
            continue
        is_fixture = rel.parts[:2] == ("tests", "fixtures")
        is_binary = p.suffix.lower() in BINARY_EXTS
        if not (is_fixture or is_binary):
            continue
        entries.append({
            "path": rel.as_posix(),
            "category": "fixture" if is_fixture else "binary",
            "also_binary": bool(is_fixture and is_binary),
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
            "origin": "in-tree (tracked or present in working tree)",
            "license": "repo license state below; no per-file license recorded",
        })
    return entries


def _walk_refs(node, found):
    if isinstance(node, dict):
        sha = node.get("sha256")
        if isinstance(sha, str) and SHA256_RE.match(sha):
            ref = {"sha256": sha}
            for k in REF_KEYS:
                v = node.get(k)
                if isinstance(v, (str, int)) and str(v):
                    ref[k] = v
            found.append(ref)
        for v in node.values():
            _walk_refs(v, found)
    elif isinstance(node, list):
        for v in node:
            _walk_refs(v, found)


def external_references(root: Path) -> list:
    by_key = {}
    results = root / "benchmarks" / "results"
    if results.is_dir():
        for p in sorted(results.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            found = []
            _walk_refs(data, found)
            for ref in found:
                entry = by_key.setdefault(ref["sha256"], {
                    "sha256": ref["sha256"],
                    "model": ref.get("model", "not-recorded"),
                    "revision": ref.get("revision", "not-recorded"),
                    "license": ref.get("license", "not-recorded"),
                    "origin": ref.get("source", "benchmarks/results reference"),
                    "referenced_by_count": 0,
                    "referenced_by_sample": [],
                })
                for field in ("model", "revision", "license"):
                    if entry[field] == "not-recorded" and ref.get(field):
                        entry[field] = ref[field]
                entry["referenced_by_count"] += 1
                rel = p.relative_to(root).as_posix()
                if rel not in entry["referenced_by_sample"] and \
                        len(entry["referenced_by_sample"]) < 3:
                    entry["referenced_by_sample"].append(rel)
    return [by_key[k] for k in sorted(by_key)]


def build_manifest(root: Path) -> dict:
    root = root.resolve()
    license_files = [n for n in ("LICENSE", "LICENSE.md", "LICENSE.txt",
                                 "COPYING", "NOTICE") if (root / n).is_file()]
    entries = tree_entries(root)
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "binary-fixture-manifest",
        "g9_approved": False,
        "final_go": False,
        "note": "Observation only: nothing deleted/moved/renamed; "
                "license/release/vocab decisions remain the owner's.",
        "repo_license_files": license_files,
        "repo_license_status": ("present" if license_files else
                                "no LICENSE file at repo root (owner gate)"),
        "tracked_binaries_in_tree": sum(
            1 for e in entries if e["category"] == "binary"),
        "fixtures_in_tree": sum(
            1 for e in entries if e["category"] == "fixture"),
        "entries": entries,
        "external_references": external_references(root),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--out", default=None)
    ap.add_argument("--check", action="store_true",
                    help="compare against committed manifest, exit 1 on drift")
    args = ap.parse_args(argv)
    root = Path(args.root)
    manifest = build_manifest(root)
    if args.check:
        committed_path = root / MANIFEST_REL
        if not committed_path.is_file():
            print(f"missing {MANIFEST_REL}", file=sys.stderr)
            return 1
        committed = json.loads(committed_path.read_text(encoding="utf-8"))
        if committed != manifest:
            print("manifest drift: regenerate with "
                  "tools/binary_fixture_manifest.py", file=sys.stderr)
            return 1
        print("manifest OK (no drift)")
        return 0
    out = Path(args.out) if args.out else root / MANIFEST_REL
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    print(f"wrote {out}: {manifest['tracked_binaries_in_tree']} binaries, "
          f"{manifest['fixtures_in_tree']} fixtures, "
          f"{len(manifest['external_references'])} external refs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
