#!/usr/bin/env python3
"""Generate sbom.cdx.json (CycloneDX) from pyproject.toml declarations.

Declared-dependency SBOM only: core has zero runtime dependencies and
the optional extras are recorded with their declared version ranges.
This is NOT a resolved lockfile -- no resolved versions or hashes are
claimed, because none are pinned in this repository. Deterministic:
same pyproject.toml, same bytes. Stdlib only, no network.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQ_RE = re.compile(r"\A([A-Za-z0-9_.\-]+)\s*(.*)\Z")


def load_project(path: Path) -> dict:
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10: fail closed, do not guess
        raise SystemExit("tools/sbom.py requires Python >= 3.11 (tomllib)")
    with path.open("rb") as fh:
        return tomllib.load(fh)["project"]


def build_sbom(project: dict) -> dict:
    components = []
    extras = project.get("optional-dependencies", {})
    seen: dict[str, dict] = {}
    for extra in sorted(extras):
        for req in extras[extra]:
            match = REQ_RE.match(req)
            if not match:
                raise SystemExit(f"unparsable requirement: {req!r}")
            name, spec = match.group(1).lower(), match.group(2).strip()
            comp = seen.setdefault(name, {
                "type": "library",
                "name": name,
                "scope": "optional",
                "purl": f"pkg:pypi/{name}",
                "properties": [
                    {"name": "hpsi:declared-requirement",
                     "value": req},
                    {"name": "hpsi:resolved-version",
                     "value": "not pinned (no lockfile)"},
                ],
            })
            if comp["properties"][0]["value"] != req:
                raise SystemExit(f"conflicting requirements for {name}")
            comp.setdefault("_extras", []).append(extra)
    for name in sorted(seen):
        comp = seen[name]
        comp["properties"].append(
            {"name": "hpsi:extras", "value": ",".join(comp.pop("_extras"))})
        components.append(comp)
    if project.get("dependencies"):
        raise SystemExit("core dependencies appeared; update SBOM scope "
                         "deliberately instead of silently mislabelling")
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "component": {
                "type": "application",
                "name": project["name"],
                "version": project["version"],
                "properties": [
                    {"name": "hpsi:core-runtime-dependencies",
                     "value": "none (stdlib only)"},
                    {"name": "hpsi:sbom-kind",
                     "value": "declared dependencies from pyproject.toml; "
                              "not a resolved lockfile, no hashes"},
                ],
            },
        },
        "components": components,
    }


def render(project: dict) -> str:
    return json.dumps(build_sbom(project), indent=2, sort_keys=False) + "\n"


if __name__ == "__main__":
    out = ROOT / "sbom.cdx.json"
    text = render(load_project(ROOT / "pyproject.toml"))
    if "--check" in sys.argv[1:]:
        if not out.exists() or out.read_text() != text:
            raise SystemExit("sbom.cdx.json is stale; run tools/sbom.py")
        print("sbom.cdx.json up to date")
    else:
        out.write_text(text)
        print(f"wrote {out}")
