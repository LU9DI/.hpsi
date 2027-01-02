import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "hpsi_cli_ranking", Path(__file__).parents[1] / "v1" / "hpsi_cli.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


class QueryExpansionTests(unittest.TestCase):
    def test_camel_snake_dot_kebab_split_exact_weighs_more(self):
        w = cli._query_terms(
            "SlicedLowLevelWCS world_to_pixel ds._dataset fits-wcs")
        self.assertGreater(w["slicedlowlevelwcs"], w["sliced"])
        self.assertIn("world", w)
        self.assertIn("pixel", w)
        self.assertIn("dataset", w)
        self.assertIn("fits", w)

    def test_traceback_noise_dropped(self):
        w = cli._query_terms("Fm6yiwvARV tmp.Fm6yiwvARV ____________ reports")
        self.assertNotIn("fm6yiwvarv", w)
        self.assertIn("reports", w)


class RankingTests(unittest.TestCase):
    def _repo(self, tmp):
        root = Path(tmp) / "repo"
        (root / "pkg").mkdir(parents=True)
        (root / "docs").mkdir()
        (root / "testing").mkdir()
        # Right file: defines the symbol, modest term frequency.
        (root / "pkg" / "sliced_wcs.py").write_text(
            "class SlicedLowLevelWCS:\n"
            "    def world_to_pixel(self):\n        return 1\n"
            "    def pixel_to_world(self):\n        return 2\n",
            encoding="utf-8")
        # Noise: docs/tests repeating the terms many times.
        noise = "SlicedLowLevelWCS world_to_pixel pixel_to_world\n" * 30
        (root / "docs" / "guide.txt").write_text(noise, encoding="utf-8")
        (root / "testing" / "test_wcs.py").write_text(noise, encoding="utf-8")
        # Big file with many matching chunks (per-file cap check).
        (root / "pkg" / "big.py").write_text(
            "".join(f"# world pixel filler {i}\n" for i in range(400)),
            encoding="utf-8")
        quiet(cli.index, root)
        return root

    def test_symbol_file_beats_docs_and_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._repo(tmp)
            hits = quiet(cli.query, root,
                         "SlicedLowLevelWCS world_to_pixel pixel_to_world",
                         top=5)
            self.assertTrue(hits)
            self.assertEqual(hits[0]["path"], "pkg/sliced_wcs.py")
            self.assertEqual(hits[0]["line"], hits[0]["line_start"])
            self.assertLessEqual(hits[0]["line_end"] - hits[0]["line"], 2)
            self.assertRegex(hits[0]["citation_range"],
                             r"^pkg/sliced_wcs\.py:\d+-\d+$")
            self.assertLessEqual(len(hits[0]["snippet"]), 320)

    def test_snippet_keeps_context_on_both_sides(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir(parents=True)
            (root / "a.py").write_text(
                "before_context = 1\nneedle_match = 2\nafter_context = 3\n",
                encoding="utf-8")
            quiet(cli.index, root)
            hits = quiet(cli.query, root, "needle_match", top=5)
            self.assertTrue(hits)
            self.assertIn("before_context", hits[0]["snippet"])
            self.assertIn("needle_match", hits[0]["snippet"])
            self.assertIn("after_context", hits[0]["snippet"])
            self.assertEqual(hits[0]["line"], 2)
            self.assertEqual(hits[0]["citation_range"], "a.py:1-3")

    def test_per_file_cap_diversifies_topk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._repo(tmp)
            hits = quiet(cli.query, root, "world pixel", top=4)
            paths = [h["path"] for h in hits]
            # No file repeats before every candidate file appeared once.
            first_repeat = next(
                (i for i, p in enumerate(paths) if p in paths[:i]),
                len(paths))
            self.assertEqual(len(set(paths[:first_repeat])), first_repeat)
            self.assertGreaterEqual(len(set(paths)), 3)


if __name__ == "__main__":
    unittest.main()
