import contextlib
import importlib.util
import io
import re
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "hpsi_cli_lines", Path(__file__).parents[1] / "v1" / "hpsi_cli.py"
)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


class V1LineNumberTests(unittest.TestCase):
    def test_query_always_returns_real_path_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            (root / "hpsi").mkdir(parents=True)
            body = "\n".join(f"# filler {i}" for i in range(1, 60))
            (root / "hpsi" / "writer.py").write_text(
                body + "\ndef writer_header_crc32():\n    return 0\n",
                encoding="utf-8",
            )
            quiet(cli.index, root)
            results = quiet(cli.query, root, "writer header crc32", top=5)
            self.assertTrue(results)
            for hit in results:
                for key in ("line", "line_start", "line_end"):
                    self.assertIsInstance(hit[key], int, f"{key}={hit[key]!r}")
                    self.assertGreaterEqual(hit[key], 1)
                self.assertGreaterEqual(hit["line_end"], hit["line_start"])
                self.assertEqual(hit["line"], hit["line_start"])
                self.assertRegex(hit["citation"], r"^.+:\d+$")
                self.assertNotIn("None", hit["citation"])
            top = results[0]
            self.assertEqual(top["path"], "hpsi/writer.py")
            self.assertTrue(
                re.fullmatch(r"hpsi/writer\.py:\d+", top["citation"]),
                top["citation"],
            )


if __name__ == "__main__":
    unittest.main()
