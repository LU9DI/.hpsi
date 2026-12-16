"""Security audit regressions: each case reproduced a real flaw first.

1. Tensor names "." / ".." / trailing-newline were accepted (path
   traversal if a consumer uses the name as a path; log/terminal
   injection via CLI inspect). NAME_RE used ``$``, which matches
   before a final newline.
2. Writer planned blocks by slicing/copying every chunk before the
   block-count limit check: a 4 MiB tensor with block_size=1 and
   max_blocks=1000 peaked at ~623 MB / 52 s before raising.
3. Codebook encode with K > 256 silently wrapped uint8 codes
   (nearest center 299 stored as 43): silent data corruption.
4. Representations built from untrusted payloads with codes outside
   the codebook crashed kernels with IndexError instead of a
   deterministic ValueError at construction.
5. Kernels silently truncated an input wider than n, accepted
   row_chunk <= 0 (returning uninitialized output for -1), and trusted
   mutable representations that could be invalidated after construction
   (audit M-05, 2026-12-11).
6. Codebooks/scales/packed accepted wrong dtypes and NaN/Inf, and
   error_metrics reported cosine 1.0 for NaN output (audit B-03).
7. Encoder/kernel integer arguments (dim/group/row_chunk/...) leaked
   ZeroDivisionError/TypeError or were silently coerced (audit B-04).
8. Writer leaked TypeError/struct.error for bytes names, float/bool
   shapes and str data (audit B-04); the reader accepted arbitrarily
   many unreferenced/hidden bytes in a known-minor file (audit B-01).
   Unknown minors stay accepted per the minor-compatibility rule
   (audit B-02 decision: mandatory features are gated by flags/codecs).
9. read_tensor_block was a linear scan per block (O(blocks^2) to read a
   tensor), inspect --json output was unbounded, and the only limits
   profile was the generous default (audit M-06).
10. Benchmark CLIs accepted --size/--batch/--trials unvalidated and
    --out-dir silently overwrote recorded evidence reports, following
    symlinks (audit B-08).
11. pyproject declared no runtime dependencies while the shipped
    package includes hpsi.codec, which imports NumPy: a clean install
    broke on `import hpsi.codec` with no hint, and the NumPy spec had
    no upper bound (audit B-09). Per spec 001/002 the core stays
    stdlib-only, so NumPy is declared as a bounded optional extra.
"""

import dataclasses
import io
import subprocess
import sys
import tempfile
import struct
import zlib
import unittest
from pathlib import Path

import numpy as np

from hpsi import (
    DEFAULT_LIMITS,
    STRICT_LIMITS,
    HpsiReader,
    Limits,
    TensorInput,
    build_container,
    write_container,
)
from hpsi import codec
from hpsi.format import CorruptFileError, LimitExceededError, WriterInputError


class TensorNameTests(unittest.TestCase):
    def test_writer_rejects_dot_and_newline_names(self):
        for name in (".", "..", "evil\n", "a\n"):
            with self.assertRaises(WriterInputError, msg=repr(name)):
                build_container([TensorInput(name, (1,), "u8", b"x")])

    def test_reader_rejects_dot_and_newline_names(self):
        # Craft containers whose tensor name is mutated in place to a
        # same-length forbidden name, bypassing the writer.
        for good, bad in (("aa", ".."), ("aa", "a\n"), ("a", ".")):
            data = bytearray(build_container(
                [TensorInput(good, (1,), "u8", b"x")], block_size=32))
            t_off = struct.unpack_from("<Q", data, 16)[0]
            name_pos = t_off + 4 + 10  # count + fixed record
            data[name_pos:name_pos + len(good)] = bad.encode("ascii")
            # Recompute directory/header CRCs (0.2) so the name rule,
            # not the checksum, is what rejects the crafted container.
            from tests.test_container import fix_directory_crc
            with self.assertRaises(CorruptFileError, msg=repr(bad)):
                HpsiReader(io.BytesIO(fix_directory_crc(data)))

    def test_normal_dotted_names_still_accepted(self):
        data = build_container(
            [TensorInput("model.layers.0.weight", (1,), "u8", b"x")])
        with HpsiReader(io.BytesIO(data)) as reader:
            self.assertEqual(reader.tensors[0].name, "model.layers.0.weight")


class WriterAllocationTests(unittest.TestCase):
    def test_block_limit_checked_before_chunking(self):
        import tracemalloc
        data = b"\x00" * (4 * 1024 * 1024)
        tracemalloc.start()
        try:
            with self.assertRaises(WriterInputError):
                build_container(
                    [TensorInput("w", (len(data),), "u8", data)],
                    block_size=1, limits=Limits(max_blocks=1000))
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        # Before the fix this peaked at ~623 MB before raising.
        self.assertLess(peak, 50 * 1024 * 1024)


class CodebookIntegrityTests(unittest.TestCase):
    def test_encode_rejects_codebook_over_256(self):
        codebook = np.zeros((300, 8), dtype=np.float16)
        codebook[299] = 10.0
        w = np.full((1, 8), 10.0, dtype=np.float32)
        with self.assertRaises(ValueError):
            codec.encode_codebook(w, codebook)

    def test_train_rejects_k_over_256(self):
        w = np.zeros((64, 8), dtype=np.float32)
        with self.assertRaises(ValueError):
            codec.train_codebook(w, k=300, sample_size=64, iterations=1)

    def test_representation_rejects_out_of_range_codes(self):
        with self.assertRaises(ValueError):
            codec.CodebookRepresentation(
                np.array([[200]], dtype=np.uint8),
                np.zeros((16, 8), dtype=np.float16), (1, 8), 8)

    def test_representation_rejects_shape_mismatch(self):
        with self.assertRaises(ValueError):
            codec.CodebookRepresentation(
                np.zeros((2, 3), dtype=np.uint8),
                np.zeros((16, 8), dtype=np.float16), (1, 8), 8)

    def test_additive_representation_rejects_out_of_range_codes(self):
        with self.assertRaises(ValueError):
            codec.AdditiveRepresentation(
                np.array([[[200]]], dtype=np.uint8),
                np.zeros((1, 16, 8), dtype=np.float16), (1, 8), 8)

    def test_int_representation_rejects_bad_bits(self):
        with self.assertRaises(ValueError):
            codec.IntRepresentation(
                3, np.zeros((1, 4), dtype=np.uint8),
                np.ones((1, 1), dtype=np.float16), (1, 128), 128)


def _small_codebook_rep():
    # K=16 so code 200 is out of range; m=4, n=16, dim=8.
    return codec.CodebookRepresentation(
        np.zeros((4, 2), dtype=np.uint8),
        np.zeros((16, 8), dtype=np.float16), (4, 16), 8)


class KernelInputTests(unittest.TestCase):
    def setUp(self):
        self.x = codec.generate_inputs(2, 16, seed=3)
        self.rep = _small_codebook_rep()

    def test_wider_or_narrower_input_rejected_not_truncated(self):
        wide = np.hstack([self.x, np.full((2, 100), 999, dtype=np.float32)])
        for kernel in (codec.codebook_kernel, codec.codebook_lookup_kernel):
            with self.assertRaises(ValueError):
                kernel(wide, self.rep)
            with self.assertRaises(ValueError):
                kernel(self.x[:, :8], self.rep)
            with self.assertRaises(ValueError):
                kernel(self.x[0], self.rep)  # 1-D

    def test_input_dtype_and_finitude_checked(self):
        with self.assertRaises(ValueError):
            codec.codebook_kernel(self.x.astype(np.float64), self.rep)
        bad = self.x.copy(); bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            codec.codebook_lookup_kernel(bad, self.rep)
        bad[0, 0] = np.inf
        with self.assertRaises(ValueError):
            codec.codebook_kernel(bad, self.rep)
        with self.assertRaises(TypeError):
            codec.codebook_kernel([[0.0] * 16], self.rep)

    def test_int_kernel_row_chunk_and_input(self):
        w = codec.generate_matrix(4, 128, seed=1)
        rep = codec.quantize_int(w, 4)
        x = codec.generate_inputs(2, 128, seed=2)
        for row_chunk in (-1, 0):
            with self.assertRaises(ValueError):
                codec.int_kernel(x, rep, row_chunk=row_chunk)
        with self.assertRaises(TypeError):
            codec.int_kernel(x, rep, row_chunk=1.5)
        with self.assertRaises(ValueError):
            codec.int_kernel(np.hstack([x, x]), rep)

    def test_additive_and_scaled_kernels_check_input(self):
        additive = codec.AdditiveRepresentation(
            np.zeros((2, 4, 2), dtype=np.uint8),
            np.zeros((2, 16, 8), dtype=np.float16), (4, 16), 8)
        scaled = codec.ScaledCodebookRepresentation(
            np.zeros((4, 4), dtype=np.uint8),
            np.zeros((16, 4), dtype=np.float16),
            np.ones((4, 1), dtype=np.float16), (4, 16), 4, 16)
        wide = np.hstack([self.x, self.x])
        for kernel, rep in ((codec.additive_kernel, additive),
                            (codec.additive_lookup_kernel, additive),
                            (codec.scaled_codebook_lookup_kernel, scaled)):
            with self.assertRaises(ValueError):
                kernel(wide, rep)
            # Correct shape still computes.
            self.assertEqual(kernel(self.x, rep).shape, (2, 4))


class RepresentationImmutabilityTests(unittest.TestCase):
    def test_representation_is_frozen_and_arrays_read_only(self):
        rep = _small_codebook_rep()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rep.dim = 4
        with self.assertRaises(ValueError):
            rep.codes[0, 0] = 200
        with self.assertRaises(ValueError):
            rep.codebook[0, 0] = np.nan

    def test_caller_array_mutation_does_not_leak_into_rep(self):
        codes = np.zeros((4, 2), dtype=np.uint8)
        codebook = np.zeros((16, 8), dtype=np.float16)
        rep = codec.CodebookRepresentation(codes, codebook, (4, 16), 8)
        codes[0, 0] = 200
        codebook[0, 0] = np.nan
        self.assertEqual(int(rep.codes[0, 0]), 0)
        self.assertTrue(np.isfinite(rep.codebook).all())

    def test_kernel_revalidates_even_if_frozen_bypassed(self):
        rep = _small_codebook_rep()
        object.__setattr__(
            rep, "codes", np.full((4, 2), 200, dtype=np.uint8))
        x = codec.generate_inputs(2, 16, seed=3)
        with self.assertRaises(ValueError):  # not IndexError
            codec.codebook_lookup_kernel(x, rep)

    def test_wrong_dtypes_and_nonfinite_rejected_at_construction(self):
        cases = [
            # codebook int64 / NaN / Inf
            lambda: codec.CodebookRepresentation(
                np.zeros((1, 1), np.uint8), np.zeros((16, 8), np.int64),
                (1, 8), 8),
            lambda: codec.CodebookRepresentation(
                np.zeros((1, 1), np.uint8),
                np.full((16, 8), np.nan, np.float16), (1, 8), 8),
            lambda: codec.CodebookRepresentation(
                np.zeros((1, 1), np.uint8),
                np.full((16, 8), np.inf, np.float16), (1, 8), 8),
            # packed float, scales object / NaN
            lambda: codec.IntRepresentation(
                4, np.zeros((1, 64), np.float32),
                np.ones((1, 1), np.float16), (1, 128), 128),
            lambda: codec.IntRepresentation(
                4, np.zeros((1, 64), np.uint8),
                np.full((1, 1), np.nan, np.float16), (1, 128), 128),
            lambda: codec.ScaledCodebookRepresentation(
                np.zeros((1, 2), np.uint8), np.zeros((16, 4), np.float16),
                np.ones((1, 1), object), (1, 8), 4, 8),
            lambda: codec.AdditiveRepresentation(
                np.zeros((1, 1, 1), np.uint8),
                np.full((1, 16, 8), np.nan, np.float16), (1, 8), 8),
            # non-array payloads and bool/float shape entries
            lambda: codec.CodebookRepresentation(
                [[0]], np.zeros((16, 8), np.float16), (1, 8), 8),
            lambda: codec.CodebookRepresentation(
                np.zeros((1, 1), np.uint8), np.zeros((16, 8), np.float16),
                (True, 8), 8),
            lambda: codec.CodebookRepresentation(
                np.zeros((1, 1), np.uint8), np.zeros((16, 8), np.float16),
                (1.0, 8), 8),
        ]
        for make in cases:
            with self.assertRaises((ValueError, TypeError)):
                make()


class ErrorMetricsTests(unittest.TestCase):
    def test_nan_never_reports_perfect_cosine(self):
        with self.assertRaises(ValueError):
            codec.error_metrics(
                np.array([[np.nan]], dtype=np.float32),
                np.array([[1.0]], dtype=np.float32))
        with self.assertRaises(ValueError):
            codec.error_metrics(
                np.array([[1.0]], dtype=np.float32),
                np.array([[np.inf]], dtype=np.float32))

    def test_shape_dtype_and_zero_reference(self):
        with self.assertRaises(ValueError):
            codec.error_metrics(np.zeros((2, 2), np.float32),
                                np.zeros((2, 3), np.float32))
        with self.assertRaises(ValueError):
            codec.error_metrics(np.zeros((0,), np.float32),
                                np.zeros((0,), np.float32))
        with self.assertRaises(ValueError):  # undefined relative error
            codec.error_metrics(np.ones((2, 2), np.float32),
                                np.zeros((2, 2), np.float32))
        both_zero = codec.error_metrics(np.zeros((2, 2), np.float32),
                                        np.zeros((2, 2), np.float32))
        self.assertEqual(both_zero["cosine"], 1.0)
        y_zero = codec.error_metrics(np.zeros((2, 2), np.float32),
                                     np.ones((2, 2), np.float32))
        self.assertEqual(y_zero["cosine"], 0.0)
        self.assertEqual(y_zero["relative_l2"], 1.0)


class EncoderArgumentTests(unittest.TestCase):
    def setUp(self):
        self.w = codec.generate_matrix(16, 128, seed=1)

    def test_zero_or_negative_dim_group_are_value_errors(self):
        for make in (
                lambda: codec.quantize_int(self.w, 4, group=0),
                lambda: codec.train_codebook(self.w, dim=0),
                lambda: codec.normalize_groups(self.w, group=0),
                lambda: codec.encode_codebook(
                    self.w, np.zeros((16, 8), np.float16), dim=0),
                lambda: codec.train_additive_codebooks(self.w, stages=0),
                lambda: codec.generate_matrix(0, 8),
                lambda: codec.generate_inputs(2, 0, seed=1)):
            with self.assertRaises(ValueError):
                make()

    def test_nonfinite_or_wrong_dtype_weights_rejected(self):
        bad = self.w.copy(); bad[0, 0] = np.nan
        for make in (lambda: codec.quantize_int(bad, 4),
                     lambda: codec.train_codebook(bad, sample_size=64,
                                                  iterations=1),
                     lambda: codec.normalize_groups(bad)):
            with self.assertRaises(ValueError):
                make()
        with self.assertRaises(ValueError):
            codec.quantize_int(self.w.astype(np.float64), 4)


def _with_trailing(data: bytes, extra: bytes, minor: int | None = None) -> bytes:
    out = bytearray(data)
    out += extra
    if minor is not None:
        struct.pack_into("<H", out, 6, minor)
    struct.pack_into("<Q", out, 48, len(out))
    struct.pack_into("<I", out, 56, 0)
    struct.pack_into("<I", out, 56, zlib.crc32(bytes(out[:64])) & 0xFFFFFFFF)
    return bytes(out)


class WriterInputTypeTests(unittest.TestCase):
    def test_wrong_types_raise_writer_input_error(self):
        cases = [
            lambda: build_container([TensorInput(b"aa", (1,), "u8", b"x")]),
            lambda: build_container([TensorInput("aa", (1.0,), "u8", b"x")]),
            lambda: build_container([TensorInput("aa", (True,), "u8", b"x")]),
            lambda: build_container([TensorInput("aa", (1,), "u8", "x")]),
            lambda: build_container([TensorInput("aa", (1,), 7, b"x")]),
            lambda: build_container(
                [TensorInput("aa", (1,), "u8", b"x")], block_size=True),
            lambda: build_container(
                [TensorInput("aa", (1,), "u8", b"x")], block_size=1.5),
            lambda: build_container("not-a-list"),
            lambda: build_container([("aa", (1,), "u8", b"x")]),
        ]
        for make in cases:
            with self.assertRaises(WriterInputError):
                make()

    def test_bytes_like_data_and_list_shape_still_accepted(self):
        data = build_container([TensorInput("aa", [2], "u8", bytearray(b"xy"))])
        with HpsiReader(io.BytesIO(data)) as reader:
            self.assertEqual(reader.verify(), 1)
            self.assertEqual(reader.read_tensor_block("aa", 0), b"xy")


class UnreferencedBytesTests(unittest.TestCase):
    def setUp(self):
        self.data = build_container(
            [TensorInput("aa", (1,), "u8", b"x")], block_size=32)

    def test_hidden_trailing_bytes_rejected_in_known_minor(self):
        crafted = _with_trailing(self.data, b"HIDDEN-DATA-HERE!!")  # 18 bytes
        with self.assertRaises(CorruptFileError):
            HpsiReader(io.BytesIO(crafted))

    def test_nonzero_padding_rejected_by_verify_not_open(self):
        # <8 trailing bytes are indistinguishable from alignment
        # padding by size; verify() requires padding to be zero.
        crafted = _with_trailing(self.data, b"XYZ")
        with HpsiReader(io.BytesIO(crafted)) as reader:  # open: dirs only
            with self.assertRaises(CorruptFileError):
                reader.verify()

    def test_zero_padding_and_writer_output_verify_clean(self):
        crafted = _with_trailing(self.data, b"\x00\x00\x00")
        with HpsiReader(io.BytesIO(crafted)) as reader:
            self.assertEqual(reader.verify(), 1)
        with HpsiReader(io.BytesIO(self.data)) as reader:
            self.assertEqual(reader.verify(), 1)

    def test_unknown_minor_tolerated_but_mandatory_flags_rejected(self):
        # B-02 decision: minor = optional additions old readers skip;
        # unreferenced regions in a newer minor may be such additions.
        crafted = _with_trailing(self.data, b"OPTIONAL-SECTION-BYTES",
                                 minor=999)
        with HpsiReader(io.BytesIO(crafted)) as reader:
            self.assertEqual(reader.metadata()["format"], "0.999")
            self.assertEqual(reader.verify(), 1)


class LimitsAndLookupTests(unittest.TestCase):
    """Audit M-06 (safe part): O(1) block index, opt-in strict profile,
    capped inspect --json. Format and default limits unchanged."""

    def test_read_tensor_block_index_correct_and_typed(self):
        data = build_container(
            [TensorInput("aa", (10,), "u8", bytes(range(10))),
             TensorInput("bb", (6,), "u8", b"abcdef")],
            block_size=3,
        )
        with HpsiReader(io.BytesIO(data)) as reader:
            joined = b"".join(
                reader.read_tensor_block("aa", i) for i in range(4))
            self.assertEqual(joined, bytes(range(10)))
            self.assertEqual(reader.read_tensor_block("bb", 1), b"def")
            for bad in (4, -1, True, 1.0, "0", None):
                with self.assertRaises(KeyError):
                    reader.read_tensor_block("aa", bad)

    def test_strict_limits_profile_is_tighter_and_opt_in(self):
        for field in dataclasses.fields(Limits):
            self.assertLessEqual(
                getattr(STRICT_LIMITS, field.name),
                getattr(DEFAULT_LIMITS, field.name), field.name)
        self.assertLess(STRICT_LIMITS.max_blocks, DEFAULT_LIMITS.max_blocks)
        # A container over the strict tensor cap still opens with the
        # (unchanged) defaults, and is refused under STRICT_LIMITS.
        many = [TensorInput(f"t{i}", (1,), "u8", b"x")
                for i in range(STRICT_LIMITS.max_tensors + 1)]
        data = build_container(many)
        with HpsiReader(io.BytesIO(data)) as reader:
            self.assertEqual(len(reader.tensors), len(many))
        with self.assertRaises(LimitExceededError):
            HpsiReader(io.BytesIO(data), limits=STRICT_LIMITS)

    def test_inspect_json_output_cap(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(
                Path(tmp) / "m.hpsi",
                [TensorInput("aa", (4,), "u8", b"wxyz")], block_size=2)
            capped = subprocess.run(
                [sys.executable, "-m", "hpsi", "inspect", "--json",
                 "--max-json-bytes", "10", str(path)],
                cwd=repo, capture_output=True, text=True)
            self.assertEqual(capped.returncode, 1)
            self.assertEqual(capped.stdout, "")
            self.assertIn("--max-json-bytes", capped.stderr)
            raised = subprocess.run(
                [sys.executable, "-m", "hpsi", "inspect", "--json",
                 "--max-json-bytes", "1000000", str(path)],
                cwd=repo, capture_output=True, text=True)
            self.assertEqual(raised.returncode, 0, raised.stderr)
            self.assertIn('"aa"', raised.stdout)
            bad = subprocess.run(
                [sys.executable, "-m", "hpsi", "inspect", "--json",
                 "--max-json-bytes", "0", str(path)],
                cwd=repo, capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2)


class BenchmarkCliGuardTests(unittest.TestCase):
    """Audit B-08: benchmark args validated; evidence not overwritten."""

    REPO = Path(__file__).resolve().parents[1]

    def _run(self, feat, *argv):
        return subprocess.run(
            [sys.executable, str(self.REPO / "benchmarks" / f"feature{feat}.py"),
             *argv],
            cwd=self.REPO, capture_output=True, text=True, timeout=120)

    def test_invalid_args_rejected_before_any_work(self):
        # Every invalid kind on feature002 (shared parser), plus one
        # wiring check per other feature (they share the same parser).
        for argv in (("--size", "0"), ("--size", "-128"),
                     ("--size", "999999"), ("--batch", "0"),
                     ("--batch", "-1"), ("--trials", "0"),
                     ("--trials", "100000")):
            out = self._run("002", *argv)
            self.assertEqual(out.returncode, 2, (argv, out.stderr))
        for feat in ("003", "004", "005", "006"):
            out = self._run(feat, "--trials", "0")
            self.assertEqual(out.returncode, 2, (feat, out.stderr))
        # size must suit the feature's grouping (128 for INT/scale groups)
        out = self._run("002", "--size", "132")
        self.assertEqual(out.returncode, 2)
        self.assertIn("multiple of 128", out.stderr)

    def test_existing_evidence_not_overwritten_without_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "results"
            out_dir.mkdir()
            sentinel = out_dir / "feature004.json"
            sentinel.write_text("RECORDED EVIDENCE\n")
            run = self._run("004", "--size", "128", "--batch", "1",
                            "--trials", "1", "--out-dir", str(out_dir))
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("--force-overwrite", run.stderr + run.stdout)
            self.assertEqual(sentinel.read_text(), "RECORDED EVIDENCE\n")
            self.assertFalse((out_dir / "feature004.md").exists())

    def test_symlinked_out_dir_refused_and_force_replaces_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            real = Path(tmp) / "real"
            real.mkdir()
            link = Path(tmp) / "link"
            link.symlink_to(real, target_is_directory=True)
            run = self._run("004", "--size", "128", "--batch", "1",
                            "--trials", "1", "--out-dir", str(link))
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("symlink", run.stderr + run.stdout)
            self.assertEqual(list(real.iterdir()), [])
            # Explicit force: run succeeds and writes through the
            # deliberately chosen directory.
            run = self._run("004", "--size", "128", "--batch", "1",
                            "--trials", "1", "--out-dir", str(link),
                            "--force-overwrite")
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertTrue((real / "feature004.json").exists())
            self.assertTrue((real / "feature004.md").exists())
            # Second run without force now refuses (evidence exists);
            # with force it replaces.
            run = self._run("004", "--size", "128", "--batch", "1",
                            "--trials", "1", "--out-dir", str(real))
            self.assertNotEqual(run.returncode, 0)


class DependencyDeclarationTests(unittest.TestCase):
    """Audit B-09: NumPy declared per spec (optional extra, bounded);
    core importable without it; codec error says how to install it."""

    REPO = Path(__file__).resolve().parents[1]

    def test_pyproject_declares_numpy_as_bounded_extra_only(self):
        import tomllib
        project = tomllib.loads(
            (self.REPO / "pyproject.toml").read_text())["project"]
        self.assertEqual(project["dependencies"], [])
        for extra in ("bench", "codec"):
            self.assertEqual(project["optional-dependencies"][extra],
                             ["numpy>=1.26,<3"], extra)
        self.assertNotIn("Feature 001)", project["description"])

    def test_core_imports_without_numpy_codec_explains(self):
        block_numpy = (
            "import sys; sys.modules['numpy'] = None\n"
            "import hpsi; print('core-ok', hpsi.STRICT_LIMITS.max_blocks)\n"
            "try:\n"
            "    import hpsi.codec\n"
            "except ImportError as exc:\n"
            "    print('codec-error:', exc)\n"
            "else:\n"
            "    raise SystemExit('codec imported without numpy')\n"
        )
        out = subprocess.run([sys.executable, "-c", block_numpy],
                             cwd=self.REPO, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("core-ok", out.stdout)
        self.assertIn("hpsi[bench]", out.stdout)


if __name__ == "__main__":
    unittest.main()
