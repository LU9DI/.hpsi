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


if __name__ == "__main__":
    unittest.main()
