"""Registration guard for the hpsi.memory integration.

The memory-core tests previously lived in research/hpsi-memory-core/,
outside CI's ``python -m unittest discover -s tests``, so CI never ran
them. This test fails if the subpackage drops out of pyproject, if the
single config (hpsi.memory.config) drifts from the historical research
values, or if importing hpsi.memory stops being stdlib-only/lazy.
"""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MEMORY_TESTS = (
    "test_arch_adapters.py",
    "test_attention_core.py",
    "test_backend.py",
    "test_codec_plugin.py",
    "test_dnm_pythia.py",
    "test_dnm_remote.py",
    "test_dnm_scheduler.py",
    "test_kv_stream.py",
    "test_moe_checkpoint.py",
    "test_moe_stream.py",
    "test_execution_core.py",
    "test_layer_stream.py",
    "test_manifest_chain.py",
    "test_memory_core.py",
    "test_p1_fixes.py",
    "test_pressure_stream.py",
    "test_universal_format.py",
    "test_weights_stream.py",
)


class MemoryPackageRegistrationTest(unittest.TestCase):
    def test_tests_registered_under_ci_discover_dir(self):
        for name in MEMORY_TESTS:
            self.assertTrue((ROOT / "tests" / name).is_file(), name)
        ci = (ROOT / ".github" / "workflows" / "tests.yml").read_text()
        self.assertIn("unittest discover -s tests", ci)

    def test_subpackage_registered_in_pyproject(self):
        try:
            import tomllib
        except ImportError:  # Python 3.10: no tomllib
            self.skipTest("tomllib unavailable")
        data = tomllib.loads((ROOT / "pyproject.toml").read_text())
        self.assertIn("hpsi.memory", data["tool"]["setuptools"]["packages"])
        extras = data["project"]["optional-dependencies"]
        self.assertIn("memory", extras)

    def test_single_config_matches_historical_values(self):
        from hpsi.memory import config
        from hpsi.memory import layer_stream, universal_format

        self.assertEqual(config.UNIVERSAL.group, 64)
        self.assertEqual(universal_format.GROUP, config.UNIVERSAL.group)
        self.assertEqual(universal_format.MAGIC, "HPSI-UNIVERSAL")
        self.assertEqual(universal_format.SUPPORTED_VERSIONS, (1, 2))
        self.assertEqual(layer_stream.TOLERANCE_RMS_REL, 0.01)
        self.assertEqual(config.PRESSURE.resident_budget, 2 * (512 << 10))
        self.assertEqual(config.PRESSURE.rss_budget, 32 << 20)
        self.assertEqual(config.EXECUTION.group, 16)
        self.assertEqual(config.EXECUTION.rss_budget, 64 << 20)
        self.assertEqual(config.ATTENTION.group, 16)
        self.assertEqual(config.ATTENTION.stochastic_seed, 20261227)
        self.assertEqual(config.ATTENTION.rss_budget, 64 << 20)

    def test_import_hpsi_memory_is_lazy_stdlib_only(self):
        code = (
            "import sys; import hpsi.memory; "
            "assert 'numpy' not in sys.modules; "
            "assert 'hpsi.memory.attention_core' not in sys.modules; "
            "from hpsi.memory.memory_core import MemoryCore; "
            "assert 'numpy' not in sys.modules; print('ok')"
        )
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ok", r.stdout)


if __name__ == "__main__":
    unittest.main()
