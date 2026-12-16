"""inspect --json must enforce its cap without materialising output.

The cap check used to run after reader.metadata() built a dict per
tensor/block and json.dumps built the whole string, so a
hostile-but-valid file near the reader limits forced hundreds of MB
of allocation before the CLI refused output it never printed.
Streaming chunks (stopping at the cap) bounds peak extra memory by
the cap plus one entry; output bytes are unchanged.
"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import tracemalloc
import unittest
from pathlib import Path

from hpsi import TensorInput, write_container
from hpsi.cli import _metadata_json_chunks, main as cli_main
from hpsi.reader import HpsiReader

TENSORS = [
    TensorInput("weights", (4, 8), "f32", bytes(range(128))),
    TensorInput("bias", (8,), "f16", b"\x01\x02" * 8),
]


def _run(args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli_main(args)
    return rc, out.getvalue(), err.getvalue()


class InspectJsonBoundedTests(unittest.TestCase):
    def test_chunks_byte_identical_to_metadata_dumps(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, tensors in (("m.hpsi", TENSORS), ("empty.hpsi", [])):
                path = write_container(Path(tmp) / name, tensors,
                                       block_size=16)
                with HpsiReader.open(path) as reader:
                    self.assertEqual(
                        "".join(_metadata_json_chunks(reader)),
                        json.dumps(reader.metadata(), indent=2,
                                   sort_keys=True))

    def test_cli_json_unchanged_and_cap_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(Path(tmp) / "m.hpsi", TENSORS,
                                   block_size=16)
            rc, out, _ = _run(["inspect", "--json", str(path)])
            self.assertEqual(rc, 0)
            with HpsiReader.open(path) as reader:
                expected = json.dumps(reader.metadata(), indent=2,
                                      sort_keys=True) + "\n"
            self.assertEqual(out, expected)
            # Exactly at the cap passes; one byte under refuses with
            # empty stdout (valid JSON or nothing).
            size = len(expected.encode("utf-8"))
            rc, out, _ = _run(["inspect", "--json", "--max-json-bytes",
                               str(size), str(path)])
            self.assertEqual((rc, out), (0, expected))
            rc, out, err = _run(["inspect", "--json", "--max-json-bytes",
                                 str(size - 1), str(path)])
            self.assertEqual(rc, 1)
            self.assertEqual(out, "")
            self.assertIn("--max-json-bytes", err)

    def test_refusal_does_not_materialise_metadata_or_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            many = write_container(
                Path(tmp) / "many.hpsi",
                [TensorInput(f"t{i:05d}", (4,), "u8", b"abcd")
                 for i in range(20000)])
            def peak_of(args):
                tracemalloc.start()
                try:
                    result = _run(args)
                    _, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                return result, peak

            (rc, out, err), refusal_peak = peak_of(
                ["inspect", "--json", "--max-json-bytes", "1024",
                 str(many)])
            self.assertEqual(rc, 1)
            self.assertEqual(out, "")
            self.assertIn("--max-json-bytes", err)
            # Differential: both runs pay the reader's descriptors;
            # only the uncapped run also pays the full metadata
            # dicts + JSON string (>7 MB here). Refusing must not.
            (rc, out, _), full_peak = peak_of(
                ["inspect", "--json", "--max-json-bytes", "100000000",
                 str(many)])
            self.assertEqual(rc, 0)
            self.assertGreater(len(out), 7 * 1024 * 1024)
            self.assertLess(refusal_peak, full_peak - 4 * 1024 * 1024)

    def test_text_inspect_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(Path(tmp) / "m.hpsi", TENSORS,
                                   block_size=16)
            rc, out, _ = _run(["inspect", str(path)])
            self.assertEqual(rc, 0)
            self.assertIn("format: 0.2\n", out)
            self.assertIn("tensor 0: bias shape=[8] dtype=f16 codec=0 "
                          "logical_bytes=16 blocks=1\n", out)
            self.assertIn("blocks: 9\n", out)


if __name__ == "__main__":
    unittest.main()
