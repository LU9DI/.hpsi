"""SBOM pin: sbom.cdx.json must match pyproject.toml declarations.

Threat-model supply-chain residual: no lockfile/SBOM. This pins a
declared-dependency SBOM (core stdlib-only, optional extras with their
ranges) and fail-closed honesty: no resolved version/hash is claimed
for anything the repo does not pin. Approves no gate.
"""
import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("sbom_tool", ROOT / "tools/sbom.py")
sbom_tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sbom_tool)


class SbomTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.project = sbom_tool.load_project(ROOT / "pyproject.toml")
        cls.committed = (ROOT / "sbom.cdx.json").read_text()
        cls.sbom = json.loads(cls.committed)

    def test_committed_sbom_matches_pyproject(self):
        self.assertEqual(self.committed, sbom_tool.render(self.project))

    def test_core_has_no_runtime_dependencies(self):
        self.assertEqual(self.project.get("dependencies"), [])
        props = {p["name"]: p["value"]
                 for p in self.sbom["metadata"]["component"]["properties"]}
        self.assertIn("stdlib only", props["hpsi:core-runtime-dependencies"])
        self.assertIn("not a resolved lockfile", props["hpsi:sbom-kind"])

    def test_optional_components_exact_and_unresolved(self):
        declared = {}
        for extra, reqs in self.project["optional-dependencies"].items():
            for req in reqs:
                declared.setdefault(req, set()).add(extra)
        got = {}
        for comp in self.sbom["components"]:
            self.assertEqual(comp["scope"], "optional")
            self.assertNotIn("version", comp)  # range is not a version
            self.assertNotIn("hashes", comp)   # nothing pinned, none claimed
            props = {p["name"]: p["value"] for p in comp["properties"]}
            self.assertIn("not pinned", props["hpsi:resolved-version"])
            got[props["hpsi:declared-requirement"]] = set(
                props["hpsi:extras"].split(","))
        self.assertEqual(got, declared)
        self.assertEqual({c["name"] for c in self.sbom["components"]},
                         {"numpy", "cryptography", "torch"})


if __name__ == "__main__":
    unittest.main()
