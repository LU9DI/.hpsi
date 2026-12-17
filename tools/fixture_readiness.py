#!/usr/bin/env python3
"""Fail-closed canonical-fixture presence verifier (never G0/GO).

Remaining G9 bottleneck after #123 (gate), #124 (evidence), #125
(CI readiness): the canonical fixture. Identity is already pinned in
the repo (spec 024 / ideas inventory D-15 G0): EleutherAI/
pythia-70m-deduped model.safetensors at a fixed revision, exact size
and SHA-256, Apache-2.0, never in Git, synthetic never evidence.
`benchmarks/feature024.py` verifies bytes only when run/downloaded;
nothing makes local presence a drift-proof recorded state. This does:

- candidate (--model-file) must be a regular non-symlink file named
  model.safetensors, exact pinned size, streaming SHA-256 exact, and
  a bounded safetensors header containing the pinned target tensor
  (F16 512x2048, offsets inside the file) -- checked before any use;
- a candidate inside the repo tree is refused unless .gitignore
  covers it (the model must never become committable by accident);
- record schema versions are pinned exactly (missing/invalid version
  refused); g9-go-status.json, fixture-readiness.json and filesystem must
  agree: verified file vs records saying not-present (or vice versa)
  is refused drift, so they only move together in one reviewed change;
- only states NOT-PRESENT / PRESENT-LOCAL. PRESENT-LOCAL is local
  byte identity only: not G0 approval, not G9, not final GO (all
  pinned false here; approval is the owner's decision, spec 024).

Stdlib only, no network/download, never repairs anything.
"""
import argparse, hashlib, json, struct, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATUS = "docs/gates/g9-go-status.json"
RECORD = "docs/gates/fixture-readiness.json"
MODEL = "EleutherAI/pythia-70m-deduped"
REVISION = "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"
FILE = "model.safetensors"
SIZE = 166_029_852
SHA256 = "3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd"
LICENSE = "Apache-2.0"
PROVENANCE = "specs/024-real-tensor-canonical-fixture/spec.md"
TENSOR = "gpt_neox.layers.3.mlp.dense_4h_to_h.weight"
HEADER_MAX = 10_000_000
STATES = ("NOT-PRESENT", "PRESENT-LOCAL")

class FixtureError(ValueError):
    pass

def _json(root, rel):
    p = root / rel
    if p.is_symlink() or not p.is_file():
        raise FixtureError(f"missing or symlinked: {rel}")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        raise FixtureError(f"invalid json {rel}: {e}")

def _pin():
    return {"model": MODEL, "revision": REVISION, "file": FILE,
            "size_bytes": SIZE, "sha256": SHA256, "license": LICENSE,
            "provenance": PROVENANCE}

def _check_records(root):
    status, record = _json(root, STATUS), _json(root, RECORD)
    if status.get("schema") != "hpsi-g9-go-status/1" \
            or record.get("schema") != "hpsi-fixture-readiness/1":
        raise FixtureError("record schema version missing/invalid (fail-closed)")
    cf = status.get("canonical_fixture") or {}
    for k, v in _pin().items():
        if cf.get(k) != v or record.get(k) != v:
            raise FixtureError(f"fixture pin drift: {k}")
    if cf.get("in_git") is not False or cf.get("synthetic_is_evidence") is not False:
        raise FixtureError("in_git/synthetic_is_evidence must stay false")
    if status.get("final_go") is not False or record.get("final_go") is not False \
            or record.get("g0_approved") is not False:
        raise FixtureError("final_go/g0_approved must stay false (owner decision)")
    state = record.get("state")
    if state not in STATES:
        raise FixtureError(f"unknown state: {state!r}")
    verified = record.get("presence_verified")
    if verified is not (state == "PRESENT-LOCAL") \
            or cf.get("presence_verified") is not verified:
        raise FixtureError("presence_verified drift between records/state")
    if record.get("in_git") is not False \
            or record.get("synthetic_is_evidence") is not False:
        raise FixtureError("record in_git/synthetic_is_evidence must stay false")
    return state

def _check_candidate(root, path):
    p = Path(path)
    if p.name != FILE:
        raise FixtureError(f"candidate must be named {FILE} (no synthetic substitute)")
    if p.is_symlink() or not p.is_file():
        raise FixtureError("candidate missing or symlinked")
    try:
        inside = p.resolve().is_relative_to(root.resolve())
    except Exception:
        inside = False
    if inside:
        gi = root / ".gitignore"
        pats = gi.read_text(encoding="utf-8").splitlines() if gi.is_file() else []
        if not any(x.strip() in (FILE, "*.safetensors", f"**/{FILE}") for x in pats):
            raise FixtureError("candidate inside repo but not gitignored: model must not be committable")
    if p.stat().st_size != SIZE:
        raise FixtureError(f"size {p.stat().st_size} != pinned {SIZE}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise FixtureError("truncated safetensors header")
        (hlen,) = struct.unpack("<Q", head)
        if not 0 < hlen <= HEADER_MAX or 8 + hlen > SIZE:
            raise FixtureError("safetensors header length out of bounds")
        header = f.read(hlen)
        h.update(head); h.update(header)
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != SHA256:
        raise FixtureError("sha256 diverges from pin")
    try:
        meta = json.loads(header)
        t = meta[TENSOR]
        off = t["data_offsets"]
        ok = t["dtype"] == "F16" and t["shape"] == [512, 2048] \
            and 0 <= off[0] < off[1] <= SIZE - 8 - hlen \
            and off[1] - off[0] == 512 * 2048 * 2
    except Exception:
        ok = False
    if not ok:
        raise FixtureError(f"target tensor {TENSOR} F16 512x2048 not in header/offsets")

def verify(root=ROOT, model_file=None):
    state = _check_records(Path(root))
    if model_file is None:
        if state != "NOT-PRESENT":
            raise FixtureError("record claims PRESENT-LOCAL but no --model-file given to verify")
        return state
    _check_candidate(Path(root), model_file)
    if state != "PRESENT-LOCAL":
        raise FixtureError("verified fixture present but records say NOT-PRESENT: update records in same reviewed change")
    return state

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-file", default=None,
                    help="local canonical fixture path (never downloaded here)")
    a = ap.parse_args(argv)
    try:
        state = verify(model_file=a.model_file)
    except FixtureError as e:
        print(f"REFUSED: {e}", file=sys.stderr); return 1
    print(state + (" (local byte identity only; not G0/G9/GO)" if state == "PRESENT-LOCAL"
                   else " (canonical fixture not verified present; not G0/G9/GO)"))
    return 0 if state == "PRESENT-LOCAL" else 2

if __name__ == "__main__":
    raise SystemExit(main())
