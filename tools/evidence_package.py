#!/usr/bin/env python3
"""Fail-closed verifier for docs/gates/evidence-package-20261216.json.

Reproducible local evidence only: GO-LOCAL means the recorded package is
internally consistent and matches the gate records + workflow source bytes.
It never establishes CI green, fixture presence, G0, or a final GO.
Exit: 0 consistent NO-GO package, 1 refused/drift.
"""
import hashlib, json, sys
from pathlib import Path

PKG = "docs/gates/evidence-package-20261216.json"
WORKFLOW_SHA = "74310b0badcaf29877cab9843f2768e56eabe5415376a673a4f3ecfdd3f524ee"
FIXTURE_SHA = "3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd"
STACK_PRS = [120, 123, 124, 125, 126]

def load(root, rel):
    p = Path(root) / rel
    if p.is_symlink() or not p.is_file():
        raise ValueError(f"missing or symlinked: {rel}")
    return json.loads(p.read_text(encoding="utf-8"))

def verify(root="."):
    root = Path(root)
    pkg = load(root, PKG)
    if pkg.get("schema") != "hpsi-evidence-package/1":
        raise ValueError("schema drift")
    claims = pkg.get("claims", {})
    if claims != {"g9_final_go": "NO-GO", "ci_green": "NO-GO",
                  "canonical_fixture_presence": "NO-GO",
                  "evidence_integrity": "GO-LOCAL"}:
        raise ValueError(f"claims drift (GO-VERIFICADO unreachable): {claims}")
    if pkg.get("final_go") is not False or pkg.get("g0_approved") is not False:
        raise ValueError("final_go/g0_approved must stay false")
    if [s.get("pr") for s in pkg.get("stack", [])] != STACK_PRS:
        raise ValueError("stack drift")
    if any(not isinstance(s.get("local_directed_tests_ok"), int)
           or s["local_directed_tests_ok"] <= 0 for s in pkg["stack"]):
        raise ValueError("test counts must be positive ints")
    ci, fx = pkg.get("ci", {}), pkg.get("canonical_fixture", {})
    if ci.get("state") != "READY-LOCAL" or ci.get("ci_green") is not False \
            or ci.get("check_runs") != 2 \
            or ci.get("workflow_installed_path") != ".github/workflows/tests.yml":
        raise ValueError("ci state drift: installed READY-LOCAL, 2 checks on PR120, claim NO-GO")
    if ci.get("workflow_sha256") != WORKFLOW_SHA or ci.get("workflow_size_bytes") != 328:
        raise ValueError("workflow pin drift")
    if "403" not in str(ci.get("install_attempt", {}).get("result", "")):
        raise ValueError("install attempt evidence missing")
    if fx.get("state") != "NOT-PRESENT" or fx.get("presence_verified") is not False \
            or fx.get("in_git") is not False or fx.get("synthetic_is_evidence") is not False \
            or fx.get("sha256") != FIXTURE_SHA or fx.get("size_bytes") != 166029852:
        raise ValueError("fixture pin/state drift")
    if len(pkg.get("unblock_exact_steps", [])) < 4:
        raise ValueError("unblock steps incomplete")
    # Cross-check the other gate records must agree (no silent flips).
    status = load(root, "docs/gates/g9-go-status.json")
    if status.get("final_go") is not False \
            or status.get("ci", {}).get("status") != "not_green" \
            or status.get("canonical_fixture", {}).get("sha256") != FIXTURE_SHA \
            or status.get("canonical_fixture", {}).get("presence_verified") is not False:
        raise ValueError("g9-go-status drift vs package")
    cir = load(root, "docs/gates/ci-readiness.json")
    if cir.get("state") != "READY-LOCAL" or cir.get("ci_green") is not False \
            or cir.get("workflow_sha256") != WORKFLOW_SHA:
        raise ValueError("ci-readiness drift vs package")
    fxr = load(root, "docs/gates/fixture-readiness.json")
    if fxr.get("state") != "NOT-PRESENT" or fxr.get("sha256") != FIXTURE_SHA \
            or fxr.get("g0_approved") is not False or fxr.get("final_go") is not False:
        raise ValueError("fixture-readiness drift vs package")
    # Workflow source and installed copy must both match the pin.
    wf = root / "docs/ci/tests.yml"
    if wf.is_symlink() or not wf.is_file():
        raise ValueError("workflow source missing/symlinked")
    data = wf.read_bytes()
    if len(data) != 328 or hashlib.sha256(data).hexdigest() != WORKFLOW_SHA:
        raise ValueError("workflow source bytes drift")
    inst = root / ".github/workflows/tests.yml"
    if inst.is_symlink() or not inst.is_file() or inst.read_bytes() != data:
        raise ValueError("installed workflow missing/drift vs READY-LOCAL records")
    return {"claims": claims, "stack_prs": STACK_PRS,
            "local_directed_tests_total_recorded": sum(
                s["local_directed_tests_ok"] for s in pkg["stack"]),
            "ci": "READY-LOCAL (installed; 2 unittest success on PR120 f1984f6; claim NO-GO)",
            "fixture": "NOT-PRESENT"}

if __name__ == "__main__":
    try:
        print(json.dumps(verify(sys.argv[1] if len(sys.argv) > 1 else "."),
                         sort_keys=True))
    except Exception as e:  # fail closed
        print(f"REFUSED: {e}", file=sys.stderr); sys.exit(1)
