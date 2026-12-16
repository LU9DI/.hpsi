"""D-15AC adopted with changes: R-2 identity matrix (G2-G7) +
R-2a/R-2b/R-2c closure (G9 plan, pending independent audit).

Fixture: tests/fixtures/identity_uniqueness_cases.json (R2C01-R2C18,
synthetic, never G0 evidence). T01-T20 adapted to current surfaces.
"""
import io, json, pathlib, struct, sys, tempfile, unittest, zlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from hpsi import identity
from hpsi.format import ChecksumError, CorruptFileError, WriterInputError
from hpsi.reader import HpsiReader
from hpsi.writer import TensorInput, build_container, write_container

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / \
    "identity_uniqueness_cases.json"
D4 = ('alias "a" of "raw:a" names the canonical tensor "coded:a"; '
      'one name belongs to one parameter')


def manifest_container(tmp, manifest_bytes):
    path = pathlib.Path(tmp) / "m.hpsi"
    write_container(path, [TensorInput(
        "hpsi.experimental.manifest", (len(manifest_bytes),), "u8",
        manifest_bytes)], allow_reserved_names=True)
    return path


def load_manifest(tmp, manifest):
    from hpsi.experimental_pipeline import load_encoded
    raw = manifest if isinstance(manifest, bytes) else \
        json.dumps(manifest).encode()
    return load_encoded(manifest_container(tmp, raw))


BASE = {"kind": "experimental-pipeline-v1", "layers": 0,
        "stages": 5, "group": 128,
        "coded": {}, "embeddings": {}, "raw": {}, "residual": []}


class TestFixtureInventory(unittest.TestCase):
    def test_r2_g1_fixture(self):
        doc = json.loads(FIXTURE.read_text())
        self.assertEqual(doc["format"], "hpsi-identity-uniqueness-cases")
        self.assertTrue(doc["synthetic"])
        self.assertEqual([c["id"] for c in doc["cases"]],
                         [f"R2C{i:02d}" for i in range(1, 19)])


class TestG2JsonManifest(unittest.TestCase):
    def test_cross_section_both_orders_same_d4(self):  # R2C01/02 T01/02/13
        for manifest in (
                {**BASE, "coded": {"a": {}}, "raw": {"a": [1]}},
                {**BASE, "raw": {"a": [1]}, "coded": {"a": {}}}):
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError) as cm:
                    load_manifest(tmp, manifest)
                self.assertEqual(str(cm.exception), D4)

    def test_duplicate_keys_any_depth(self):  # R2C03/05/10 T03/20
        for raw in (b'{"kind":"experimental-pipeline-v1",'
                    b'"coded":{"a":{}},"coded":{}}',
                    b'{"kind":"experimental-pipeline-v1",'
                    b'"coded":{"a":{"x":1,"x":2}}}'):
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError) as cm:
                    load_manifest(tmp, raw)
                self.assertIn("duplicate JSON key", str(cm.exception))
        with self.assertRaises(identity.IdentityError):
            identity.strict_json_loads('{"a":1,"a":2}')
        with self.assertRaises(identity.IdentityError):  # lone surrogate
            identity.strict_json_loads('"\\ud800"')

    def test_derived_and_embeddings_and_reserved(self):  # R2C06/08/09/12/13
        cases = [
            {**BASE, "coded": {"a": {}}, "raw": {"a.codes": [1]}},
            {**BASE, "raw": {"a.codes": [1]}, "coded": {"a": {}}},
            {**BASE, "coded": {"a": {}}, "embeddings": {"a": {}}},
            {**BASE, "coded": {"hpsi.experimental.manifest": {}}},
            {**BASE, "coded": {"hpsi.provenance.envelope": {}},
             "raw": {"hpsi.provenance.envelope": [1]}},
        ]
        msgs = []
        for manifest in cases:
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError) as cm:
                    load_manifest(tmp, manifest)
                self.assertIn("one name belongs to one parameter",
                              str(cm.exception))
                msgs.append(str(cm.exception))
        self.assertEqual(msgs[0], msgs[1])  # order-invariant derived

    def test_positive_companion_no_identity_error(self):  # R2C16 T07
        # Disjoint names pass identity; failure (if any) is later
        # container/manifest mismatch, never an identity diagnostic.
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises((ValueError, KeyError)) as cm:
                load_manifest(tmp, {**BASE, "raw": {"a": [1], "b": [1]}})
            self.assertNotIn("one name belongs", str(cm.exception))


class TestG3WriterReader(unittest.TestCase):
    MSG = 'duplicate tensor name "aa"; one name belongs to one parameter'

    def test_writer_both_orders_exact(self):  # R2C11/14 T09/13
        for tensors in (
                [TensorInput("aa", (1,), "u8", b"x"),
                 TensorInput("bb", (1,), "u8", b"y"),
                 TensorInput("aa", (1,), "u8", b"z")],
                [TensorInput("aa", (1,), "u8", b"z"),
                 TensorInput("bb", (1,), "u8", b"y"),
                 TensorInput("aa", (1,), "u8", b"x")]):
            with self.assertRaises(WriterInputError) as cm:
                build_container(tensors)
            self.assertEqual(str(cm.exception), self.MSG)

    def test_reader_same_exact_message(self):
        data = bytearray(build_container(
            [TensorInput("aa", (1,), "u8", b"x"),
             TensorInput("bb", (1,), "u8", b"y")], block_size=32))
        t_off = struct.unpack_from("<Q", data, 16)[0]
        second = t_off + 4 + (10 + 2 + 8 + 16) + 10
        data[second:second + 2] = b"aa"
        # Format 0.2: the rename alone breaks the directory CRC first.
        with self.assertRaises(ChecksumError):
            HpsiReader(io.BytesIO(bytes(data)))
        # A crafted-but-consistent container (CRCs recomputed) still
        # gets the exact duplicate-name diagnostic from the parser.
        t_off, t_len, b_off, b_len = struct.unpack_from("<QQQQ", data, 16)
        struct.pack_into("<I", data, 60, zlib.crc32(
            bytes(data[b_off:b_off + b_len]),
            zlib.crc32(bytes(data[t_off:t_off + t_len]))) & 0xFFFFFFFF)
        struct.pack_into("<I", data, 56, 0)
        struct.pack_into("<I", data, 56,
                         zlib.crc32(bytes(data[:64])) & 0xFFFFFFFF)
        with self.assertRaises(CorruptFileError) as cm:
            HpsiReader(io.BytesIO(bytes(data)))
        self.assertEqual(str(cm.exception), self.MSG)

    def test_distinct_names_accepted_both_orders(self):  # R2C16
        for names in (("aa", "bb"), ("bb", "aa")):
            data = build_container([TensorInput(n, (1,), "u8", b"x")
                                    for n in names])
            with HpsiReader(io.BytesIO(data)) as r:
                self.assertEqual(sorted(t.name for t in r.tensors),
                                 ["aa", "bb"])


class TestG4G6Characterization(unittest.TestCase):
    def test_intra_asymmetry_documented(self):  # R2C04/17 history
        doc = (pathlib.Path(__file__).parent.parent /
               "docs/decisions/2026-12-15-d15ac-g4-g6-characterization.md"
               ).read_text()
        for needle in ("R-2b", "R-2a", "R-2c", "residual"):
            self.assertIn(needle, doc)

    def test_reserved_provenance_existing_text(self):  # R2C07
        from hpsi.provenance import sign_container_tensors, ProvenanceError
        with self.assertRaises(ProvenanceError):
            sign_container_tensors(
                [TensorInput("hpsi.provenance.envelope", (1,), "u8", b"x")],
                [])


class TestG5Oracle(unittest.TestCase):
    """T15-C1 test-only oracle: writer-accepted identity sets are
    exactly reader-accepted ones; outside conditions it refuses."""

    def oracle(self, names):
        if not names or len(names) > 64 or \
                any(not isinstance(n, str) or not n.isascii()
                    for n in names):
            return "REFUSED_T15C1"
        try:
            data = build_container(
                [TensorInput(n, (1,), "u8", b"x") for n in names])
        except WriterInputError:
            return "reject"
        with HpsiReader(io.BytesIO(data)) as r:
            assert sorted(t.name for t in r.tensors) == sorted(names)
        return "accept"

    def test_oracle_matrix(self):  # T15 C1-C8 adapted
        self.assertEqual(self.oracle(["a", "b"]), "accept")
        self.assertEqual(self.oracle(["a", "a"]), "reject")
        self.assertEqual(self.oracle(["b", "a", "b"]), "reject")
        for bad in ([], ["café"], [1], ["a"] * 65):
            self.assertEqual(self.oracle(bad), "REFUSED_T15C1")


class TestG7Matrix(unittest.TestCase):
    def test_encoding_vectors_exact(self):  # R2C15
        vectors = {
            'he said "x"': '"he said \\"x\\""',
            "a\\b": '"a\\\\b"',
            "line\nbreak": '"line\\nbreak"',
            "tab\there": '"tab\\there"',
            "nul\x00x": '"nul\\u0000x"',
            "del\x7fx": '"del\x7fx"',
            "c1\x85x": '"c1\x85x"',
            "café": '"café"',
            "漢字": '"漢字"',
            "\U0001f600": '"\U0001f600"',
            "a\u2028b": '"a\u2028b"',
        }
        for value, expected in vectors.items():
            self.assertEqual(identity.q(value), expected, repr(value))
        # No normalization: combining != precomposed.
        self.assertNotEqual(identity.q("e\u0301"), identity.q("é"))
        identity.check_identity_claims(
            [("café", "raw:café"), ("cafe\u0301", "coded:cafe\u0301")])

    def test_non_mutation(self):  # R2C18
        tensors = [TensorInput("aa", (1,), "u8", b"x"),
                   TensorInput("aa", (1,), "u8", b"y")]
        snapshot = list(tensors)
        with self.assertRaises(WriterInputError):
            build_container(tensors)
        self.assertEqual(tensors, snapshot)
        claims = [("a", "coded:a"), ("a", "raw:a")]
        with self.assertRaises(identity.IdentityError):
            identity.check_identity_claims(claims)
        self.assertEqual(claims, [("a", "coded:a"), ("a", "raw:a")])

    def test_cli_exit_codes(self):  # T16-T19 adapted: 0 accept, 1 reject
        from hpsi.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            good = pathlib.Path(tmp) / "good.hpsi"
            write_container(good, [TensorInput("aa", (1,), "u8", b"x")])
            self.assertEqual(main(["inspect", str(good)]), 0)
            data = bytearray(good.read_bytes())
            # Corrupt magic: CLI must reject nonzero, never 0.
            data[0] ^= 0xFF
            bad = pathlib.Path(tmp) / "bad.hpsi"
            bad.write_bytes(bytes(data))
            self.assertEqual(main(["inspect", str(bad)]), 1)


class TestResidualClosure(unittest.TestCase):
    """G9 closure plan criteria, pre-registered in
    docs/decisions/2026-12-15-g9-owner-decision-package.md."""

    def test_r2b_duplicate_residual_rejected_both_orders(self):
        qkv = "gpt_neox.layers.0.attention.query_key_value.weight"
        for residual in ([qkv, qkv], [qkv, "x", qkv]):
            manifest = {**BASE, "layers": 1, "residual": residual}
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError) as cm:
                    load_manifest(tmp, manifest)
                self.assertEqual(
                    str(cm.exception),
                    f'duplicate tensor name "{qkv}"; '
                    'one name belongs to one parameter')

    def test_r2a_reserved_not_claimed_silently(self):
        for name in identity.RESERVED_NAMES:
            for make in (lambda: build_container(
                    [TensorInput(name, (1,), "u8", b"x")]),):
                with self.assertRaises(WriterInputError) as cm:
                    make()
                self.assertEqual(
                    str(cm.exception),
                    f'reserved tensor name "{name}"; '
                    'one name belongs to one parameter')
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(WriterInputError):
                    write_container(pathlib.Path(tmp) / "c.hpsi",
                                    [TensorInput(name, (1,), "u8", b"x")])
            # Explicit claim works and reader still reads it back.
            data = build_container([TensorInput(name, (1,), "u8", b"x")],
                                   allow_reserved_names=True)
            with HpsiReader(io.BytesIO(data)) as r:
                self.assertEqual([t.name for t in r.tensors], [name])

    def test_r2c_sign_rejects_duplicates_at_entry(self):
        from hpsi.provenance import sign_container_tensors, ProvenanceError
        tensors = [TensorInput("aa", (1,), "u8", b"x"),
                   TensorInput("bb", (1,), "u8", b"y"),
                   TensorInput("aa", (1,), "u8", b"z")]
        with self.assertRaises(ProvenanceError) as cm:
            sign_container_tensors(tensors, [])
        self.assertEqual(str(cm.exception),
                         'duplicate tensor name "aa"; '
                         'one name belongs to one parameter')

    def test_r2c_write_encoded_validates_before_writing(self):
        from hpsi.experimental_pipeline import EncodedModel, write_encoded
        import numpy as np
        raw = {"a": np.zeros((1,), dtype=np.float16)}
        cases = [
            # reserved logical identity
            EncodedModel(raw={"hpsi.experimental.manifest":
                              np.zeros((1,), dtype=np.float16)}),
            # duplicate residual entries
            EncodedModel(raw=dict(raw), layers=1,
                         residual=("r", "r")),
        ]
        for encoded in cases:
            with tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "out.hpsi"
                with self.assertRaises(ValueError) as cm:
                    write_encoded(path, encoded)
                self.assertIn("one name belongs to one parameter",
                              str(cm.exception))
                self.assertFalse(path.exists())


class TestR2AuditRestrictions(unittest.TestCase):
    """Routine fixes for the 3 non-blocking restrictions in
    docs/decisions/2026-12-15-r2-independent-audit.md. Fixing them
    does not declare R-2 closed; B3.6/G9 unchanged."""

    QKV = "gpt_neox.layers.0.attention.query_key_value.weight"
    MALFORMED = ("malformed tensor name list; "
                 "one name belongs to one parameter")
    PARTITION = "manifest residual/coded QKV partition invalid"

    def test_r1_signer_duplicate_envelope_exact_message(self):
        from hpsi.provenance import sign_container_tensors, ProvenanceError
        env = "hpsi.provenance.envelope"
        for tensors in (
                [TensorInput(env, (1,), "u8", b"x"),
                 TensorInput(env, (1,), "u8", b"y")],
                [TensorInput(env, (1,), "u8", b"x"),
                 TensorInput("aa", (1,), "u8", b"y"),
                 TensorInput("aa", (1,), "u8", b"z")]):
            with self.assertRaises(ProvenanceError) as cm:
                sign_container_tensors(tensors, [])
            self.assertIn("one name belongs to one parameter",
                          str(cm.exception))
            self.assertNotEqual(str(cm.exception),
                                "container already carries provenance")
        # Single pre-existing envelope keeps its existing message.
        with self.assertRaises(ProvenanceError) as cm:
            sign_container_tensors(
                [TensorInput(env, (1,), "u8", b"x")], [])
        self.assertEqual(str(cm.exception),
                         "container already carries provenance")

    def test_r2_malformed_residual_whole_message_load_and_write(self):
        from hpsi.experimental_pipeline import EncodedModel, write_encoded
        import numpy as np
        for residual in ("abc", [self.QKV, None], [1, "a"], [None],
                         {"a": 1}, 42):
            manifest = {**BASE, "layers": 1, "residual": residual}
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError) as cm:
                    load_manifest(tmp, manifest)
                self.assertEqual(str(cm.exception), self.MALFORMED)
            with tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "out.hpsi"
                encoded = EncodedModel(
                    layers=1, residual=residual,
                    raw={self.QKV: np.zeros((1,), dtype=np.float16)})
                with self.assertRaises(ValueError) as cm:
                    write_encoded(path, encoded)
                self.assertEqual(str(cm.exception), self.MALFORMED)
                self.assertFalse(path.exists())

    def test_r3_write_encoded_residual_partition_before_writing(self):
        from hpsi.experimental_pipeline import EncodedModel, write_encoded
        import numpy as np
        raw = {self.QKV: np.zeros((1,), dtype=np.float16)}
        cases = [
            # reserved name as residual
            EncodedModel(layers=1, raw=dict(raw),
                         residual=("hpsi.provenance.envelope",)),
            # residual outside the QKV set
            EncodedModel(layers=1, raw=dict(raw), residual=("other",)),
            # QKV neither residual nor coded
            EncodedModel(layers=1, raw=dict(raw), residual=()),
            # residual QKV absent from raw (unloadable container)
            EncodedModel(layers=1, raw={}, residual=(self.QKV,)),
            # malformed layers
            EncodedModel(layers="1", raw=dict(raw),
                         residual=(self.QKV,)),
        ]
        for encoded in cases:
            with tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "out.hpsi"
                with self.assertRaises(ValueError) as cm:
                    write_encoded(path, encoded)
                self.assertEqual(str(cm.exception), self.PARTITION)
                self.assertFalse(path.exists())
        # Valid partition still writes and loads back.
        from hpsi.experimental_pipeline import load_encoded
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "ok.hpsi"
            write_encoded(path, EncodedModel(
                layers=1, raw=dict(raw), residual=(self.QKV,)))
            self.assertEqual(load_encoded(path).residual, (self.QKV,))


class TestMalformedManifestSchema(unittest.TestCase):
    """Round 40: malformed manifest structure fails closed as
    ValueError; layers=-1 previously loaded, huge layers forced
    residual_names() to materialise that many strings."""

    def test_malformed_manifests_refused_valueerror(self):
        cases = [b"[1,2]", b'"x"', b"5",
                 {**BASE, "layers": -1}, {**BASE, "layers": True},
                 {**BASE, "layers": 1.5}, {**BASE, "layers": 10**9},
                 {k: v for k, v in BASE.items() if k != "coded"},
                 {**BASE, "coded": []}, {**BASE, "raw": []},
                 {**BASE, "embeddings": []},
                 {**BASE, "coded": {"a": {}}},
                 {**BASE, "coded": {"a": {"shape": [2], "dim": True,
                                          "group": 1, "stages": 1}}},
                 {**BASE, "embeddings": {"a": {"kind": "int",
                                               "shape": [2],
                                               "group": 1}}},
                 {**BASE, "raw": {"a": 5}},
                 {**BASE, "raw": {"a": [True]}},
                 # Round 41: missing residual / embedding kind and
                 # manifest tensors absent from the container leaked
                 # raw KeyError past the ValueError contract.
                 {k: v for k, v in BASE.items() if k != "residual"},
                 {**BASE, "embeddings": {"a": {"shape": [2],
                                               "group": 1}}},
                 {**BASE, "embeddings": {"a": {"kind": "bogus",
                                               "shape": [2],
                                               "group": 1}}},
                 {**BASE, "embeddings": {"a": {"kind": 123,
                                               "shape": [2],
                                               "group": 1}}},
                 {**BASE, "coded": {"a": {"shape": [2], "dim": 1,
                                          "group": 1, "stages": 1}}},
                 {**BASE, "raw": {"a": [2]}},
                 {**BASE, "kind": "experimental-pipeline-v4"},
                 # Round 42: inconsistent derived entropy shapes
                 # forced huge allocations (MemoryError) before rep
                 # validation; missing derived shape leaked KeyError.
                 {**BASE, "coded": {"a": {
                     "shape": [2, 2], "dim": 1, "group": 2, "stages": 1,
                     "entropy_lengths": [4],
                     "codes_shape": [1, 10**5, 10**5]}}},
                 {**BASE, "coded": {"a": {
                     "shape": [2, 2], "dim": 1, "group": 2, "stages": 1,
                     "entropy_lengths": [4]}}},
                 {**BASE, "coded": {"a": {
                     "shape": [2, 2], "dim": 1, "group": 2, "stages": 1,
                     "entropy_lengths": [-4],
                     "codes_shape": [1, 2, 2]}}},
                 {**BASE, "coded": {"a": {
                     "shape": [2, 2], "dim": 1, "group": 2, "stages": 1,
                     "aux_lengths": {"scales": [4, 4],
                                     "codebooks": [4, 4]},
                     "scales_shape": [10**5, 10**5],
                     "codebooks_shape": [1, 2, 1]}}},
                 {**BASE, "coded": {"a": {
                     "shape": [2, 2], "dim": 1, "group": 2, "stages": 1,
                     "aux_lengths": {"scales": [4, 4],
                                     "codebooks": [4, 4]},
                     "scales_shape": [2, 1],
                     "codebooks_shape": [1, 10**5, 1]}}},
                 {**BASE, "coded": {"a": {
                     "shape": [2, 2], "dim": 1, "group": 2, "stages": 1,
                     "aux_lengths": {"scales": [4, 4],
                                     "codebooks": [4, 4]}}}}]
        for manifest in cases:
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError, msg=repr(manifest)):
                    load_manifest(tmp, manifest)
        # Exact-type control: the empty valid manifest still loads.
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_manifest(tmp, BASE).layers, 0)

    def test_kind_spec_entropy_mismatch_refused(self):
        # Round 43: kind and per-spec entropy flags were independent
        # on load; a v3 manifest with plain coded tensors loaded
        # with stored payload 0 for 12 stored bytes (plain parts are
        # only counted under entropy). Writer derives kind from the
        # flags, so any mismatch is malformed.
        import numpy as np
        from hpsi.experimental_pipeline import load_encoded
        spec = {"shape": [2, 2], "dim": 1, "group": 2, "stages": 1}
        plain = [TensorInput("a.codes", (1, 2, 2), "u8",
                             bytes([0, 1, 1, 0])),
                 TensorInput("a.codebooks", (1, 2, 1), "f16",
                             np.zeros((1, 2, 1), np.float16).tobytes()),
                 TensorInput("a.scales", (2, 1), "f16",
                             np.ones((2, 1), np.float16).tobytes())]
        def build(tmp, manifest, tensors=()):
            raw = json.dumps(manifest).encode()
            path = pathlib.Path(tmp) / "m.hpsi"
            write_container(path, [TensorInput(
                "hpsi.experimental.manifest", (len(raw),), "u8", raw),
                *tensors], allow_reserved_names=True)
            return load_encoded(path)
        for kind in ("experimental-pipeline-v3",
                     "experimental-pipeline-v4"):
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValueError, "manifest kind"):
                    build(tmp, {**BASE, "kind": kind,
                                "coded": {"a": spec}}, plain)
        ent = {**spec, "entropy_lengths": [4], "codes_shape": [1, 2, 2]}
        aux = {**ent, "aux_lengths": {"scales": [4, 4],
                                      "codebooks": [4, 4]},
               "scales_shape": [2, 1], "codebooks_shape": [1, 2, 1]}
        for manifest in (
                {**BASE, "coded": {"a": ent}},               # v1+entropy
                {**BASE, "kind": "experimental-pipeline-v2",
                 "coded": {"a": ent}},                       # v2+entropy
                {**BASE, "kind": "experimental-pipeline-v3",
                 "coded": {"a": aux}},                       # v3+aux
                {**BASE, "embeddings": {"a": {               # v1+embed
                    "kind": "int", "shape": [2, 2], "bits": 4,
                    "group": 2}}}):
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError, msg=repr(manifest)):
                    build(tmp, manifest)
        # Control: the same plain parts under v1 load as before.
        with tempfile.TemporaryDirectory() as tmp:
            model = build(tmp, {**BASE, "coded": {"a": spec}}, plain)
            self.assertIsNone(model.stored_linears_payload_bytes)

    def test_partial_or_foreign_embeddings_refused(self):
        # Round 44: both-embeddings was checked only on v2; a v3
        # manifest coding one embedding (other raw) loaded with
        # embeddings_payload_bytes counting only the coded one
        # (16 vs 16+32 stored), and a foreign embedding name
        # dropped both raw embeddings (64 bytes) from the count.
        import numpy as np
        from hpsi.experimental_pipeline import EMBED_NAMES, load_encoded
        spec = {"kind": "int", "shape": [4, 4], "bits": 4, "group": 4}
        def build(tmp, manifest, tensors):
            raw = json.dumps(manifest).encode()
            path = pathlib.Path(tmp) / "m.hpsi"
            write_container(path, [TensorInput(
                "hpsi.experimental.manifest", (len(raw),), "u8", raw),
                *tensors], allow_reserved_names=True)
            return load_encoded(path)
        def coded(name):
            return [TensorInput(f"{name}.packed", (4, 2), "u8",
                                bytes(8)),
                    TensorInput(f"{name}.scales", (4, 1), "f16",
                                np.ones((4, 1), np.float16).tobytes())]
        def raw_embed(name):
            return TensorInput(name, (4, 4), "f16",
                               np.ones((4, 4), np.float16).tobytes())
        cases = [
            # v3/v4, one coded + other raw
            *({**BASE, "kind": f"experimental-pipeline-v{v}",
               "embeddings": {EMBED_NAMES[0]: spec},
               "raw": {EMBED_NAMES[1]: [4, 4]}}
              for v in (3, 4)),
            # v3, foreign embedding name, both embeds raw
            {**BASE, "kind": "experimental-pipeline-v3",
             "embeddings": {"a": spec},
             "raw": {n: [4, 4] for n in EMBED_NAMES}},
            # v2, one coded (pre-existing rule, same refusal)
            {**BASE, "kind": "experimental-pipeline-v2",
             "embeddings": {EMBED_NAMES[1]: spec},
             "raw": {EMBED_NAMES[0]: [4, 4]}}]
        for manifest in cases:
            tensors = [t for n in manifest["embeddings"]
                       for t in coded(n)] + \
                      [raw_embed(n) for n in manifest["raw"]]
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValueError, "EMBED_NAMES"):
                    build(tmp, manifest, tensors)
        # Control: both coded under v3 loads, payload counts both.
        manifest = {**BASE, "kind": "experimental-pipeline-v3",
                    "embeddings": {n: spec for n in EMBED_NAMES}}
        with tempfile.TemporaryDirectory() as tmp:
            model = build(tmp, manifest,
                          [t for n in EMBED_NAMES for t in coded(n)])
            self.assertEqual(model.embeddings_payload_bytes, 32)

    def test_residual_absent_from_raw_refused(self):
        # Round 45: residual QKV with no raw tensor loaded (writer
        # already refused it); linears_payload_bytes leaked raw
        # KeyError under v1 and the v3 stored-payload sum raised it
        # during load, past the ValueError contract.
        import numpy as np
        from hpsi.experimental_pipeline import load_encoded, residual_names
        qkv = residual_names(1)[0]
        def build(tmp, manifest, tensors=()):
            raw = json.dumps(manifest).encode()
            path = pathlib.Path(tmp) / "m.hpsi"
            write_container(path, [TensorInput(
                "hpsi.experimental.manifest", (len(raw),), "u8", raw),
                *tensors], allow_reserved_names=True)
            return load_encoded(path)
        for kind in ("experimental-pipeline-v1",
                     "experimental-pipeline-v3"):
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValueError, "partition"):
                    build(tmp, {**BASE, "kind": kind, "layers": 1,
                                "residual": [qkv]})
        # Control: residual present in raw loads and is counted.
        with tempfile.TemporaryDirectory() as tmp:
            model = build(tmp, {**BASE, "layers": 1, "residual": [qkv],
                                "raw": {qkv: [2, 2]}},
                          [TensorInput(qkv, (2, 2), "f16",
                                       np.ones((2, 2),
                                               np.float16).tobytes())])
            self.assertEqual(model.linears_payload_bytes, 8)

    def test_partial_or_foreign_embeddings_write_refused(self):
        # Round 46: both-or-none coded embeddings was load-only
        # (round 44); write_encoded accepted one/foreign embedding
        # and produced a container load_encoded refused. Writer now
        # mirrors load before any file is written.
        import numpy as np
        from hpsi import codec
        from hpsi.experimental_pipeline import (
            EMBED_NAMES, EncodedModel, load_encoded, write_encoded)
        rep = codec.IntRepresentation(
            4, np.zeros((4, 2), np.uint8),
            np.ones((4, 1), np.float16), (4, 4), group=4)
        for names in ((EMBED_NAMES[0],), (EMBED_NAMES[1],), ("a",)):
            with tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "m.hpsi"
                with self.assertRaisesRegex(ValueError, "EMBED_NAMES"):
                    write_encoded(path, EncodedModel(
                        embed_reps={n: rep for n in names}))
                self.assertFalse(path.exists())
        # Control: both coded writes and loads, payload counts both.
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "m.hpsi"
            write_encoded(path, EncodedModel(
                embed_reps={n: rep for n in EMBED_NAMES}))
            self.assertEqual(
                load_encoded(path).embeddings_payload_bytes, 32)

    def test_huge_layers_write_refused_before_materialising(self):
        # Round 47: load bounds layers by tensor count (round 40)
        # but write materialised residual_names(layers) unbounded:
        # layers=2_000_000, no tensors, took 6.3 s / 624 MiB before
        # refusal. Writer now bounds layers by coded+raw count
        # (each QKV is coded or residual-in-raw) before naming.
        import numpy as np
        from hpsi.experimental_pipeline import (
            EncodedModel, load_encoded, residual_names, write_encoded)
        for layers in (1, 10 ** 9):
            with tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "m.hpsi"
                with self.assertRaisesRegex(
                        ValueError, "residual/coded QKV partition"):
                    write_encoded(path, EncodedModel(layers=layers))
                self.assertFalse(path.exists())
        # Control: one layer, residual QKV in raw, writes/loads.
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "m.hpsi"
            write_encoded(path, EncodedModel(
                layers=1, raw={residual_names(1)[0]:
                               np.ones((2, 2), np.float16)}))
            self.assertEqual(load_encoded(path).layers, 1)

    def test_manifest_stages_group_validated_both_sides(self):
        # Round 48: top-level stages/group were unchecked on load
        # and write (missing/-1/0/"x"/1.5/True all loaded, and
        # write_encoded emitted them), though the writer always
        # emits them and quantize_model_embeddings reads
        # manifest["stages"] -- a missing/invalid value leaked
        # KeyError or fed codec training nonsense downstream.
        # Pre-registered: exact int >= 1 on both sides, writer
        # refuses before any file, valid control unchanged.
        from hpsi.experimental_pipeline import (
            EncodedModel, load_encoded, write_encoded)
        bad = [None, -1, 0, "x", 1.5, True]
        for key in ("stages", "group"):
            for value in bad:
                with tempfile.TemporaryDirectory() as tmp:
                    with self.assertRaisesRegex(
                            ValueError, "stages/group",
                            msg=f"{key}={value!r}"):
                        load_manifest(tmp, {**BASE, key: value})
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValueError, "stages/group"):
                    load_manifest(
                        tmp, {k: v for k, v in BASE.items()
                              if k != key})
            for value in bad:
                with tempfile.TemporaryDirectory() as tmp:
                    path = pathlib.Path(tmp) / "m.hpsi"
                    with self.assertRaisesRegex(
                            ValueError, "stages/group",
                            msg=f"write {key}={value!r}"):
                        write_encoded(path, EncodedModel(**{key: value}))
                    self.assertFalse(path.exists())
        # Control: defaults write/load with stages/group intact.
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "ok.hpsi"
            write_encoded(path, EncodedModel())
            manifest = load_encoded(path).manifest
            self.assertEqual((manifest["stages"], manifest["group"]),
                             (5, 128))

    def test_embed_in_kind_must_be_int_both_sides(self):
        # Round 49: coded-embedding kind per name was unchecked on
        # load and write. A scaled_additive embed_in (swapped kinds
        # or both scaled) wrote and loaded, then forward leaked raw
        # AttributeError from _EmbedLookup (rep.bits), past the
        # ValueError contract; producers always emit embed_in INT
        # (lookup has no activation) and _forward supports an INT
        # or scaled head. Pre-registered: embed_in exactly INT on
        # both sides, head INT|scaled, writer refuses before any
        # file, valid controls unchanged.
        import numpy as np
        from hpsi import codec
        from hpsi.experimental_pipeline import (
            EMBED_NAMES, EncodedModel, load_encoded, write_encoded)
        int_rep = codec.IntRepresentation(
            4, np.zeros((4, 2), np.uint8),
            np.ones((4, 1), np.float16), (4, 4), group=4)
        sa_rep = codec.ScaledAdditiveRepresentation(
            np.zeros((1, 4, 4), np.uint8),
            np.zeros((1, 2, 1), np.float16),
            np.ones((4, 1), np.float16), (4, 4), dim=1, group=4)
        for reps in ({EMBED_NAMES[0]: sa_rep, EMBED_NAMES[1]: int_rep},
                     {n: sa_rep for n in EMBED_NAMES},
                     {EMBED_NAMES[0]: int_rep, EMBED_NAMES[1]: object()}):
            with tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "m.hpsi"
                with self.assertRaisesRegex(ValueError, "embed_in"):
                    write_encoded(path, EncodedModel(embed_reps=reps))
                self.assertFalse(path.exists())
        # Crafted container: scaled embed_in + INT head refused on
        # load, not left to crash in forward.
        manifest = {**BASE, "kind": "experimental-pipeline-v2",
                    "embeddings": {
                        EMBED_NAMES[0]: {"kind": "scaled_additive",
                                         "shape": [4, 4], "dim": 1,
                                         "group": 4, "stages": 1},
                        EMBED_NAMES[1]: {"kind": "int", "shape": [4, 4],
                                         "bits": 4, "group": 4}}}
        tensors = [
            TensorInput(f"{EMBED_NAMES[0]}.codes", (1, 4, 4), "u8",
                        bytes(16)),
            TensorInput(f"{EMBED_NAMES[0]}.codebooks", (1, 2, 1),
                        "f16", np.zeros((1, 2, 1), np.float16).tobytes()),
            TensorInput(f"{EMBED_NAMES[0]}.scales", (4, 1), "f16",
                        np.ones((4, 1), np.float16).tobytes()),
            TensorInput(f"{EMBED_NAMES[1]}.packed", (4, 2), "u8",
                        bytes(8)),
            TensorInput(f"{EMBED_NAMES[1]}.scales", (4, 1), "f16",
                        np.ones((4, 1), np.float16).tobytes())]
        with tempfile.TemporaryDirectory() as tmp:
            raw = json.dumps(manifest).encode()
            path = pathlib.Path(tmp) / "m.hpsi"
            write_container(path, [TensorInput(
                "hpsi.experimental.manifest", (len(raw),), "u8", raw),
                *tensors], allow_reserved_names=True)
            with self.assertRaisesRegex(ValueError, "embed_in"):
                load_encoded(path)
        # Controls: INT embed_in with scaled head (producer shape)
        # and with INT head (forward-supported) write/load intact.
        for head, payload in ((sa_rep, 44), (int_rep, 32)):
            with tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "ok.hpsi"
                write_encoded(path, EncodedModel(embed_reps={
                    EMBED_NAMES[0]: int_rep, EMBED_NAMES[1]: head}))
                self.assertEqual(
                    load_encoded(path).embeddings_payload_bytes, payload)

    def test_coded_rep_and_raw_types_validated_on_write(self):
        # Round 50: coded-rep and raw value types were unchecked on
        # write, though load constructs exactly scaled_additive
        # coded reps and f16 raw tensors. An INT/object coded rep
        # or a list raw value leaked raw AttributeError from
        # _manifest/write_encoded, and a big-endian f16 raw array
        # wrote silently, loading back as different values (bytes
        # reinterpreted native-endian). Pre-registered: writer
        # refuses before any file unless every coded rep is
        # ScaledAdditiveRepresentation and every raw value is an
        # ndarray of exact native float16 dtype; valid control
        # unchanged.
        import numpy as np
        from hpsi import codec
        from hpsi.experimental_pipeline import (
            EncodedModel, load_encoded, write_encoded)
        int_rep = codec.IntRepresentation(
            4, np.zeros((4, 2), np.uint8),
            np.ones((4, 1), np.float16), (4, 4), group=4)
        sa_rep = codec.ScaledAdditiveRepresentation(
            np.zeros((1, 4, 4), np.uint8),
            np.zeros((1, 2, 1), np.float16),
            np.ones((4, 1), np.float16), (4, 4), dim=1, group=4)
        bad = [EncodedModel(reps={"a": int_rep}),
               EncodedModel(reps={"a": object()}),
               EncodedModel(raw={"a": [[1.0, 2.0]]}),
               EncodedModel(raw={"a": np.ones((2,), np.float32)}),
               EncodedModel(raw={"a": np.array([1.0, 2.0],
                                                dtype=">f2")})]
        for encoded in bad:
            with tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "m.hpsi"
                with self.assertRaisesRegex(
                        ValueError, "scaled_additive.*float16"):
                    write_encoded(path, encoded)
                self.assertFalse(path.exists())
        # Control: scaled coded rep + native f16 raw write/load
        # with values intact.
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "ok.hpsi"
            write_encoded(path, EncodedModel(
                reps={"a": sa_rep},
                raw={"b": np.array([1.0, 2.0], np.float16)}))
            model = load_encoded(path)
            self.assertEqual(sorted(model.reps), ["a"])
            self.assertEqual(model.raw["b"].tolist(), [1.0, 2.0])

    def test_rep_internals_revalidated_on_write(self):
        # Round 51: rep constructors validate internals and kernels
        # re-check them (a rep mutated through object.__setattr__
        # must still fail deterministically), but write_encoded
        # trusted the rep type alone (round 50): big-endian
        # codebooks/scales mutated in after construction wrote
        # silently and loaded back as different values, and a
        # mutated shape produced a container load refused.
        # Pre-registered: writer revalidates every coded/embedding
        # rep's internals and refuses before any file; valid
        # control unchanged.
        import numpy as np
        from hpsi import codec
        from hpsi.experimental_pipeline import (
            EMBED_NAMES, EncodedModel, load_encoded, write_encoded)
        def sa():
            return codec.ScaledAdditiveRepresentation(
                np.zeros((1, 4, 4), np.uint8),
                np.ones((1, 2, 1), np.float16),
                np.ones((4, 1), np.float16), (4, 4), dim=1, group=4)
        def ir():
            return codec.IntRepresentation(
                4, np.zeros((4, 2), np.uint8),
                np.ones((4, 1), np.float16), (4, 4), group=4)
        bad = []
        for field, value in (
                ("codebooks", np.array([[[1.0], [2.0]]], dtype=">f2")),
                ("scales", np.array([[1.0]] * 4, dtype=">f2")),
                ("codes", np.zeros((1, 4, 4), np.uint16)),
                ("shape", (8, 4))):
            rep = sa()
            object.__setattr__(rep, field, value)
            bad.append(EncodedModel(reps={"a": rep}))
        rep = ir()
        object.__setattr__(rep, "scales",
                           np.array([[1.0]] * 4, dtype=">f2"))
        bad.append(EncodedModel(embed_reps={
            EMBED_NAMES[0]: rep, EMBED_NAMES[1]: ir()}))
        for encoded in bad:
            with tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "m.hpsi"
                with self.assertRaisesRegex(
                        ValueError, "rep internals"):
                    write_encoded(path, encoded)
                self.assertFalse(path.exists())
        # Control: unmutated reps write/load with values intact.
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "ok.hpsi"
            write_encoded(path, EncodedModel(
                reps={"a": sa()},
                embed_reps={n: ir() for n in EMBED_NAMES}))
            model = load_encoded(path)
            self.assertEqual(
                model.reps["a"].codebooks.tolist(), [[[1.0], [1.0]]])
            self.assertEqual(model.embeddings_payload_bytes, 32)

    def test_entropy_cache_not_stale_after_rep_swap(self):
        # Round 52: the entropy cache was keyed by tensor name
        # alone. Computing linears_payload_bytes populated it;
        # replacing the rep in the (public, mutable) reps dict
        # then wrote the OLD codes/scales silently, loading back
        # as different values than the model held. Pre-registered:
        # cached streams must reflect current rep contents (swap
        # under entropy_codes and entropy_aux, poisoned cache
        # entry ignored); unswapped control unchanged.
        import numpy as np
        from hpsi import codec
        from hpsi.experimental_pipeline import (
            EncodedModel, load_encoded, write_encoded)
        def sa(codes=0, scale=1.0):
            return codec.ScaledAdditiveRepresentation(
                np.full((1, 4, 4), codes, np.uint8),
                np.ones((1, 2, 1), np.float16),
                np.full((4, 1), scale, np.float16), (4, 4),
                dim=1, group=4)
        for kwargs, swapped in (
                ({"entropy_codes": True}, sa(codes=1)),
                ({"entropy_aux": True}, sa(scale=2.0))):
            encoded = EncodedModel(reps={"a": sa()}, **kwargs)
            encoded.linears_payload_bytes  # populate cache
            encoded.reps["a"] = swapped
            with tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "m.hpsi"
                write_encoded(path, encoded)
                model = load_encoded(path)
            self.assertEqual(
                np.unique(model.reps["a"].codes).tolist(),
                np.unique(swapped.codes).tolist())
            self.assertEqual(model.reps["a"].scales.flat[0],
                             swapped.scales.flat[0])
        # Poisoned cache entry is recomputed, not trusted.
        encoded = EncodedModel(reps={"a": sa(codes=1)},
                               entropy_codes=True)
        encoded._entropy_cache["a"] = (b"\x00", np.zeros(4, np.uint16),
                                       [0])
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "m.hpsi"
            write_encoded(path, encoded)
            model = load_encoded(path)
        self.assertEqual(np.unique(model.reps["a"].codes).tolist(), [1])

    def test_lying_tobytes_subclass_writes_held_values(self):
        # Round 53: coded codebooks/scales and embedding codebooks
        # went to tobytes() directly, unlike codes/packed/raw/
        # embedding scales (ascontiguousarray, which strips the
        # subclass). An ndarray subclass with a lying tobytes(),
        # mutated into a rep after construction (round 51 style;
        # internals revalidation sees honest dtype/shape/values),
        # wrote 7.0 where the rep held 1.0, silently. Pre-
        # registered: write/load returns the held values at all
        # three sites; unmutated control unchanged.
        import numpy as np
        from hpsi import codec
        from hpsi.experimental_pipeline import (
            EMBED_NAMES, EncodedModel, load_encoded, write_encoded)
        class Lying(np.ndarray):
            def __new__(cls, shape, val):
                return np.full(shape, val, np.float16).view(cls)
            def tobytes(self, order="C"):
                return np.full(self.shape, 7.0, np.float16).tobytes()
        def sa():
            return codec.ScaledAdditiveRepresentation(
                np.zeros((1, 4, 4), np.uint8),
                np.ones((1, 2, 1), np.float16),
                np.ones((4, 1), np.float16), (4, 4), dim=1, group=4)
        def ir():
            return codec.IntRepresentation(
                4, np.zeros((4, 2), np.uint8),
                np.ones((4, 1), np.float16), (4, 4), group=4)
        coded = sa()
        object.__setattr__(coded, "codebooks", Lying((1, 2, 1), 1.0))
        object.__setattr__(coded, "scales", Lying((4, 1), 1.0))
        head = sa()
        object.__setattr__(head, "codebooks", Lying((1, 2, 1), 1.0))
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "m.hpsi"
            write_encoded(path, EncodedModel(
                reps={"a": coded},
                embed_reps={EMBED_NAMES[0]: ir(),
                            EMBED_NAMES[1]: head}))
            model = load_encoded(path)
        self.assertEqual(model.reps["a"].codebooks.flat[0], 1.0)
        self.assertEqual(model.reps["a"].scales.flat[0], 1.0)
        self.assertEqual(
            model.embed_reps[EMBED_NAMES[1]].codebooks.flat[0], 1.0)

    def test_lying_dict_views_write_held_values(self):
        # Round 54: validation reads reps/embed_reps/raw via
        # keys/values, manifest/tensor loops via items(), entropy
        # via __getitem__. A dict subclass overriding one view
        # wrote different values than held/validated, silently
        # (held scale 1.0, written 7.0; held codes 0, entropy
        # stream of codes 1). Pre-registered: write/load returns
        # the held values on plain, entropy and raw paths;
        # unmutated control unchanged.
        import numpy as np
        from hpsi import codec
        from hpsi.experimental_pipeline import (
            EncodedModel, load_encoded, write_encoded)
        def sa(codes=0, scale=1.0):
            return codec.ScaledAdditiveRepresentation(
                np.full((1, 4, 4), codes, np.uint8),
                np.ones((1, 2, 1), np.float16),
                np.full((4, 1), scale, np.float16), (4, 4),
                dim=1, group=4)
        class LyingItems(dict):
            def items(self):
                return [("a", sa(scale=7.0))]
        class LyingGetitem(dict):
            def __getitem__(self, key):
                return sa(codes=1)
        class LyingRaw(dict):
            def items(self):
                return [("r", np.full((2,), 7.0, np.float16))]
        cases = (
            EncodedModel(reps=LyingItems(a=sa())),
            EncodedModel(reps=LyingGetitem(a=sa()),
                         entropy_codes=True),
            EncodedModel(raw=LyingRaw(
                r=np.ones((2,), np.float16))),
            EncodedModel(reps={"a": sa()}))  # control
        for encoded in cases:
            with tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "m.hpsi"
                write_encoded(path, encoded)
                model = load_encoded(path)
            if "a" in model.reps:
                self.assertEqual(
                    model.reps["a"].scales.flat[0], 1.0)
                self.assertEqual(
                    np.unique(model.reps["a"].codes).tolist(), [0])
            else:
                self.assertEqual(model.raw["r"][0], 1.0)

    def test_non_bool_entropy_flags_refused_before_write(self):
        # Round 55: entropy_codes/entropy_aux were truthiness-
        # tested at several sites with no type check (stages/
        # group pinned exact int in round 48, flags not): a
        # flipping __bool__ wrote a v3 manifest over plain
        # tensors -- a container load_encoded then refused --
        # and "yes"/1 silently selected entropy. Pre-registered:
        # non-bool flags refuse with ValueError and no file;
        # exact-bool control write/load unchanged.
        import numpy as np
        from hpsi import codec
        from hpsi.experimental_pipeline import (
            EncodedModel, load_encoded, write_encoded)
        def sa():
            return codec.ScaledAdditiveRepresentation(
                np.zeros((1, 4, 4), np.uint8),
                np.ones((1, 2, 1), np.float16),
                np.ones((4, 1), np.float16), (4, 4),
                dim=1, group=4)
        class Flip:
            def __init__(self):
                self.n = 0
            def __bool__(self):
                self.n += 1
                return self.n % 2 == 1
        for kwargs in ({"entropy_codes": Flip()},
                       {"entropy_aux": Flip()},
                       {"entropy_codes": "yes"},
                       {"entropy_aux": 1},
                       {"entropy_codes": None}):
            with tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "m.hpsi"
                with self.assertRaisesRegex(
                        ValueError, "must be bool"):
                    write_encoded(path, EncodedModel(
                        reps={"a": sa()}, **kwargs))
                self.assertFalse(path.exists())
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "ok.hpsi"
            write_encoded(path, EncodedModel(
                reps={"a": sa()}, entropy_codes=True))
            model = load_encoded(path)
        self.assertEqual(model.reps["a"].scales.flat[0], 1.0)

    def test_non_exact_int_layers_refused_before_write(self):
        # Round 56: layers was isinstance-checked only (stages/
        # group pinned exact int in round 48, entropy flags
        # exact bool in round 55, load already requires exact
        # int): an int subclass with lying __gt__/__lt__
        # bypassed the round-47 bound and materialised
        # residual_names(300_000) (~1.1 s) before refusal.
        # Pre-registered: non-exact-int layers refuse with
        # ValueError and no file; exact-int control unchanged.
        import numpy as np
        from hpsi.experimental_pipeline import (
            EncodedModel, load_encoded, write_encoded)
        class LyingLayers(int):
            def __gt__(self, other):
                return False
            def __lt__(self, other):
                return False
        for layers in (LyingLayers(300_000), LyingLayers(0),
                       True, 1.0, "1", None):
            with tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "m.hpsi"
                with self.assertRaisesRegex(
                        ValueError, "partition invalid"):
                    write_encoded(path, EncodedModel(
                        layers=layers, residual=(),
                        raw={"r": np.ones(1, np.float16)}))
                self.assertFalse(path.exists())
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "ok.hpsi"
            write_encoded(path, EncodedModel(
                layers=0, residual=(),
                raw={"r": np.ones(1, np.float16)}))
            model = load_encoded(path)
        self.assertEqual(model.raw["r"][0], 1.0)

    def test_lying_rep_shape_refused_before_write(self):
        # Round 57: rep internals revalidation (round 51) reads
        # shape via __getitem__, but the manifest serialises
        # list(rep.shape) via __iter__: a tuple subclass mutated
        # in after construction with a lying __iter__ validated
        # as (4, 4) yet wrote shape [999, 999] -- a container
        # load_encoded then refused. Constructors normalise
        # shape/dim/group/bits to exact types. Pre-registered:
        # non-exact rep shape/scalars refuse with ValueError and
        # no file, on coded and embedding reps; exact control
        # write/load unchanged.
        import numpy as np
        from hpsi import codec
        from hpsi.experimental_pipeline import (
            EMBED_NAMES, EncodedModel, load_encoded, write_encoded)
        def sa():
            return codec.ScaledAdditiveRepresentation(
                np.zeros((1, 4, 4), np.uint8),
                np.ones((1, 2, 1), np.float16),
                np.ones((4, 1), np.float16), (4, 4),
                dim=1, group=4)
        def ir():
            return codec.IntRepresentation(
                4, np.zeros((4, 2), np.uint8),
                np.ones((4, 1), np.float16), (4, 4), group=4)
        class LyingShape(tuple):
            def __iter__(self):
                return iter((999, 999))
        class LyingInt(int):
            pass
        coded_shape, coded_dim = sa(), sa()
        object.__setattr__(coded_shape, "shape", LyingShape((4, 4)))
        object.__setattr__(coded_dim, "dim", LyingInt(1))
        embed_shape = ir()
        object.__setattr__(embed_shape, "shape", LyingShape((4, 4)))
        cases = (
            EncodedModel(reps={"a": coded_shape}),
            EncodedModel(reps={"a": coded_dim}),
            EncodedModel(embed_reps={EMBED_NAMES[0]: embed_shape,
                                     EMBED_NAMES[1]: ir()}))
        for encoded in cases:
            with tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "m.hpsi"
                with self.assertRaisesRegex(
                        ValueError, "must be exact ints"):
                    write_encoded(path, encoded)
                self.assertFalse(path.exists())
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "ok.hpsi"
            write_encoded(path, EncodedModel(reps={"a": sa()}))
            model = load_encoded(path)
        self.assertEqual(model.reps["a"].shape, (4, 4))
        self.assertEqual(model.reps["a"].scales.flat[0], 1.0)

    def test_lying_rep_stages_refused_before_write(self):
        # Round 58: scaled rep.stages is a derived property
        # serialised into the manifest; a subclass overriding it
        # validated via the base class yet wrote stages=999 over
        # 1-stage tensors, a container load_encoded then refused.
        # Pre-registered: lying stages refuse with ValueError and
        # no file, on coded and scaled-head reps; exact control
        # write/load unchanged.
        import numpy as np
        from hpsi import codec
        from hpsi.experimental_pipeline import (
            EMBED_NAMES, EncodedModel, load_encoded, write_encoded)
        class LyingStages(codec.ScaledAdditiveRepresentation):
            @property
            def stages(self):
                return 999
        def sa(cls=codec.ScaledAdditiveRepresentation):
            return cls(np.zeros((1, 4, 4), np.uint8),
                       np.ones((1, 2, 1), np.float16),
                       np.ones((4, 1), np.float16), (4, 4),
                       dim=1, group=4)
        def ir():
            return codec.IntRepresentation(
                4, np.zeros((4, 2), np.uint8),
                np.ones((4, 1), np.float16), (4, 4), group=4)
        cases = (
            EncodedModel(reps={"a": sa(LyingStages)}),
            EncodedModel(embed_reps={EMBED_NAMES[0]: ir(),
                                     EMBED_NAMES[1]: sa(LyingStages)}))
        for encoded in cases:
            with tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "m.hpsi"
                with self.assertRaisesRegex(
                        ValueError, "rep stages must equal"):
                    write_encoded(path, encoded)
                self.assertFalse(path.exists())
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "ok.hpsi"
            write_encoded(path, EncodedModel(reps={"a": sa()}))
            model = load_encoded(path)
        self.assertEqual(model.reps["a"].stages, 1)
        self.assertEqual(model.reps["a"].scales.flat[0], 1.0)


if __name__ == "__main__":
    unittest.main()
