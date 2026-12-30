"""Staged-CI anti-drift pin (static; executes no workflow code).

CI is not green: the automation GitHub App lacks the Workflows
permission, so the workflow lives staged at docs/ci/tests.yml for a
one-step manual install. This pin keeps the staged workflow, its
install instructions, and pyproject.toml from drifting apart, and
keeps the honesty wording (staged != installed != green) intact.
If the workflow is later installed, it must match the staged copy
byte for byte. Approves no gate; G9 reopened, no final GO.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGED = ROOT / "docs/ci/tests.yml"
INSTALLED = ROOT / ".github/workflows/tests.yml"
README = ROOT / "docs/ci/README.md"


class CiWorkflowPinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.yml = STAGED.read_text()
        cls.readme = README.read_text()
        cls.pyproject = (ROOT / "pyproject.toml").read_text()

    def test_triggers_and_runner_exact(self):
        self.assertIn("name: tests\n", self.yml)
        self.assertIn("on: [push, pull_request]\n", self.yml)
        self.assertIn("runs-on: ubuntu-latest\n", self.yml)
        self.assertRegex(self.yml, r"(?m)^\s+timeout-minutes: \d+$")

    def test_actions_major_pinned_no_secrets_no_write(self):
        uses = re.findall(r"(?m)^\s*- uses: (\S+)$", self.yml)
        self.assertEqual(uses, ["actions/checkout@v4",
                                "actions/setup-python@v5"])
        for banned in ("secrets.", "permissions:", "write-all",
                       "curl", "wget", "| sh", "| bash"):
            self.assertNotIn(banned, self.yml)

    def test_python_and_numpy_match_pyproject(self):
        self.assertIn('python-version: "3.12"', self.yml)
        self.assertIn('requires-python = ">=3.10"', self.pyproject)
        declared = set(re.findall(r'"(numpy[^"]*)"', self.pyproject))
        self.assertEqual(declared, {"numpy>=1.26,<3"})
        self.assertIn(
            'pip install "numpy>=1.26,<3" "cryptography>=51,<52"',
            self.yml)
        # No other installs: core is stdlib-only, extras stay opt-in;
        # cryptography is the pinned ML-DSA backend for CI only, so
        # the provenance tests run instead of skipping.
        self.assertEqual(self.yml.count("pip install"), 1)
        self.assertEqual(self.yml.count("cryptography"), 1)

    def test_test_command_is_full_discover(self):
        self.assertIn("run: python -m unittest discover -s tests\n",
                      self.yml)

    def test_readme_honesty_and_destination(self):
        for phrase in ("Workflows", "403", ".github/workflows/tests.yml",
                       "experiment/alloc81-83", "that is not green CI",
                       "no Actions check has passed"):
            self.assertIn(phrase, self.readme)

    def test_installed_copy_must_equal_staged(self):
        if INSTALLED.exists():
            self.assertEqual(INSTALLED.read_bytes(),
                             STAGED.read_bytes())


if __name__ == "__main__":
    unittest.main()
