"""Packaging/vitrine contract: pipx/uvx entry points + honest README.

Stdlib-only; reads files, never imports the packaged modules.
"""

import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestPackaging(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pyproject = tomllib.loads(
            (ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        cls.readme = (ROOT / "README.md").read_text(encoding="utf-8")

    def test_console_scripts(self):
        scripts = self.pyproject["project"]["scripts"]
        self.assertEqual(scripts["hpsi-context"],
                         "hpsi_local.v1.hpsi_cli:main")
        self.assertEqual(scripts["hpsi-mcp"],
                         "hpsi_local.mcp.hpsi_mcp:main")
        self.assertIn("hpsi", scripts)  # container CLI unchanged

    def test_no_runtime_dependencies(self):
        # pipx/uvx install must stay stdlib-only.
        self.assertEqual(self.pyproject["project"]["dependencies"], [])

    def test_package_mapping_avoids_generic_top_level(self):
        setuptools = self.pyproject["tool"]["setuptools"]
        self.assertNotIn("mcp", setuptools["packages"])
        self.assertNotIn("v1", setuptools["packages"])
        self.assertEqual(setuptools["package-dir"]["hpsi_local.mcp"], "mcp")
        self.assertEqual(setuptools["package-dir"]["hpsi_local.v1"], "v1")
        for rel in ("hpsi_local/__init__.py", "v1/__init__.py",
                    "mcp/__init__.py"):
            self.assertTrue((ROOT / rel).is_file(), rel)

    def test_readme_honest_numbers(self):
        self.assertIn("FNR **0/48**", self.readme)
        self.assertIn("release_ready=false", self.readme)
        self.assertIn("pipx install", self.readme)
        self.assertIn("uvx", self.readme)
        # No immunity / final-release claims.
        for banned in ("100% imune", "imune a segredos", "release PASS",
                       "Apache-2.0"):
            self.assertNotIn(banned, self.readme)

    def test_archive_plan_exists_and_license_untouched(self):
        plan = (ROOT / "docs" / "ARCHIVE_PLAN.md").read_text(
            encoding="utf-8")
        self.assertIn("nada movido ou apagado", plan)
        self.assertTrue((ROOT / "LICENSE").is_file())


if __name__ == "__main__":
    unittest.main()
