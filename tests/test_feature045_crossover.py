"""Feature 045: crossover helpers + CLI exit codes (G0-09 partial).

T10/T15/T17/T18 definitions are not in this main (historical lineage);
the CLI exit-code part of G0-09 is executable here and pinned below.
G0 remains NOT approved.
"""
import sys, tempfile, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
from feature045 import make_rep
from feature036 import Native
from feature041 import NativeDense
from hpsi import TensorInput, write_container
from hpsi.cli import main as cli_main
from hpsi.codec import scaled_additive_lookup_kernel

class Crossover(unittest.TestCase):
    def test_both_kernels_match_numpy_batch_2_to_7(self):
        rng = np.random.default_rng(45)
        rep = make_rep((256, 256), rng)
        for batch in range(2, 8):
            x = rng.standard_normal((batch, 256), dtype=np.float32)
            ref = scaled_additive_lookup_kernel(x, rep)
            for fn in (Native(rep), NativeDense(rep)):
                rel = np.linalg.norm(fn(x) - ref) / np.linalg.norm(ref)
                self.assertLess(rel, 1e-4, (batch, fn))

class CliExitCodes(unittest.TestCase):
    def _container(self, tmp):
        return write_container(Path(tmp) / "m.hpsi", [
            TensorInput("w", (4,), "f16", b"\x00\x3c" * 4)])

    def test_ok_paths_return_0(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._container(tmp)
            self.assertEqual(cli_main(["inspect", str(path)]), 0)
            self.assertEqual(cli_main(["inspect", "--json", str(path)]), 0)
            self.assertEqual(cli_main(["verify", str(path)]), 0)
            out = Path(tmp) / "w.bin"
            self.assertEqual(
                cli_main(["extract", str(path), "w", str(out)]), 0)
            self.assertEqual(out.read_bytes(), b"\x00\x3c" * 4)

    def test_error_paths_return_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._container(tmp)
            self.assertEqual(cli_main(["verify", str(Path(tmp) / "nope")]), 1)
            bad = Path(tmp) / "bad.hpsi"; bad.write_bytes(b"junk" * 64)
            self.assertEqual(cli_main(["verify", str(bad)]), 1)
            self.assertEqual(cli_main(
                ["extract", str(path), "missing", str(Path(tmp) / "x")]), 1)
            out = Path(tmp) / "w.bin"; out.write_bytes(b"x")
            self.assertEqual(
                cli_main(["extract", str(path), "w", str(out)]), 1)
            self.assertEqual(cli_main(
                ["inspect", "--json", "--max-json-bytes", "1", str(path)]), 1)

    def test_usage_error_exits_2(self):
        with self.assertRaises(SystemExit) as ctx:
            cli_main([])
        self.assertEqual(ctx.exception.code, 2)

if __name__ == '__main__':
    unittest.main()
