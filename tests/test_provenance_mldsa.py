"""Hybrid Ed25519+ML-DSA provenance (opt-in, fail-closed).

Synthetic containers only. Crypto tests skip when ``cryptography``
with ML-DSA is absent (the runtime then fails closed, which is
itself tested); run with an interpreter that has it to exercise
sign/verify. Default unsigned behaviour must stay byte-identical.
"""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from hpsi import identity, provenance
from hpsi.provenance import (
    ProvenanceError,
    ProvenancePolicy,
    ProvenanceUnavailableError,
)
from hpsi.reader import HpsiReader
from hpsi.writer import TensorInput, build_container, write_container


def _crypto_available() -> bool:
    try:
        provenance._load_crypto()
        return True
    except ProvenanceUnavailableError:
        return False


CRYPTO = _crypto_available()


def _tensors(payload: bytes = b"\x01\x02\x03\x04" * 64):
    return [
        TensorInput("a.weight", (len(payload),), "u8", payload),
        TensorInput("b.bias", (4,), "u8", b"\x05\x06\x07\x08"),
    ]


def _reader(data: bytes) -> HpsiReader:
    return HpsiReader(io.BytesIO(data))


@unittest.skipUnless(CRYPTO, "cryptography+ML-DSA not installed")
class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.keys = provenance.generate_signing_keys()
        self.trusted = provenance.public_keys(self.keys)
        self.policy = ProvenancePolicy()
        self.signed = build_container(provenance.sign_container_tensors(
            _tensors(), self.keys, claims={"producer": "test"}),
            allow_reserved_names=True)

    def test_hybrid_roundtrip(self):
        with _reader(self.signed) as reader:
            manifest = provenance.verify_container_reader(
                reader, self.trusted, self.policy)
        self.assertEqual(manifest["claims"], {"producer": "test"})
        self.assertEqual(manifest["tensor_count"], 2)

    def test_tampered_tensor_rejected(self):
        tensors = _tensors(b"\x09" * 256)
        envelope = [t for t in provenance.sign_container_tensors(
            _tensors(), self.keys)
            if t.name == provenance.PROVENANCE_TENSOR_NAME]
        with _reader(build_container(tensors + envelope,
                                     allow_reserved_names=True)) as reader:
            with self.assertRaises(ProvenanceError):
                provenance.verify_container_reader(
                    reader, self.trusted, self.policy)

    def _mutated_envelope(self, mutate):
        signed = provenance.sign_container_tensors(_tensors(), self.keys)
        out = []
        for tensor in signed:
            if tensor.name == provenance.PROVENANCE_TENSOR_NAME:
                envelope = json.loads(tensor.data)
                mutate(envelope)
                data = json.dumps(envelope, sort_keys=True).encode()
                tensor = TensorInput(tensor.name, (len(data),), "u8", data)
            out.append(tensor)
        return build_container(out, allow_reserved_names=True)

    def test_tampered_manifest_rejected(self):
        data = self._mutated_envelope(
            lambda e: e["manifest"].update(tensor_count=999))
        with _reader(data) as reader:
            with self.assertRaises(ProvenanceError):
                provenance.verify_container_reader(
                    reader, self.trusted, self.policy)

    def test_tampered_signature_rejected(self):
        def flip(envelope):
            import base64
            entry = envelope["signatures"][1]
            raw = bytearray(base64.b64decode(entry["signature"]))
            raw[0] ^= 1
            entry["signature"] = base64.b64encode(bytes(raw)).decode()
        with _reader(self._mutated_envelope(flip)) as reader:
            with self.assertRaises(ProvenanceError):
                provenance.verify_container_reader(
                    reader, self.trusted, self.policy)

    def test_downgrade_stripped_mldsa_rejected(self):
        def strip(envelope):
            envelope["algorithm"] = "ed25519"
            envelope["signatures"] = envelope["signatures"][:1]
        with _reader(self._mutated_envelope(strip)) as reader:
            with self.assertRaises(ProvenanceError):
                provenance.verify_container_reader(
                    reader, self.trusted, self.policy)
            # Even a policy allowing ed25519 alone cannot accept the
            # relabelled envelope: the algorithm is inside the
            # signed bytes, so the kept signature no longer verifies.
            with self.assertRaises(ProvenanceError):
                provenance.verify_container_reader(
                    reader, self.trusted,
                    ProvenancePolicy(("ed25519",), require_hybrid=False))

    def test_unsigned_rejected_under_policy(self):
        with _reader(build_container(_tensors())) as reader:
            with self.assertRaises(ProvenanceError):
                provenance.verify_container_reader(
                    reader, self.trusted, self.policy)

    def test_wrong_key_rejected(self):
        other = provenance.public_keys(
            provenance.generate_signing_keys())
        with _reader(self.signed) as reader:
            with self.assertRaises(ProvenanceError):
                provenance.verify_container_reader(
                    reader, other, self.policy)

    def test_no_trusted_keys_rejected(self):
        with _reader(self.signed) as reader:
            with self.assertRaises(ProvenanceError):
                provenance.verify_container_reader(
                    reader, (), self.policy)

    def test_overhead_exact_vs_unsigned(self):
        unsigned = build_container(_tensors())
        with _reader(self.signed) as reader:
            overhead = provenance.provenance_overhead_bytes(reader)
        self.assertEqual(overhead, len(self.signed) - len(unsigned))
        self.assertGreater(overhead, 3309)  # ML-DSA-65 signature alone

    def test_sign_container_file_binds_experimental_manifest(self):
        # Regression: R-2 reserved-name hardening must not make the
        # unsigned experimental pipeline container unsignable. Its
        # manifest is an internal tensor to bind, not a provenance
        # envelope claim.
        manifest = b'{"kind":"experimental"}'
        tensors = _tensors() + [TensorInput(
            "hpsi.experimental.manifest", (len(manifest),), "u8",
            manifest)]
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "a.hpsi", Path(tmp) / "b.hpsi"
            write_container(src, tensors, allow_reserved_names=True)
            provenance.sign_container_file(src, dst, self.keys)
            signed = provenance.verify_container_file(
                dst, self.trusted, self.policy)
            self.assertEqual(signed["tensor_count"], 3)

    def test_sign_refuses_provenance_envelope_name(self):
        # Issue #134: pin each reserved name's signing behavior.
        # The experimental manifest binds (test above); the
        # provenance envelope name is refused, never re-signed.
        tensors = _tensors() + [TensorInput(
            identity.PROVENANCE_ENVELOPE_NAME, (4,), "u8",
            b"\x01\x02\x03\x04")]
        with self.assertRaises(ProvenanceError):
            provenance.sign_container_tensors(tensors, self.keys)

    def test_sign_container_file_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "a.hpsi", Path(tmp) / "b.hpsi"
            write_container(src, _tensors())
            provenance.sign_container_file(src, dst, self.keys)
            manifest = provenance.verify_container_file(
                dst, self.trusted, self.policy)
            self.assertEqual(manifest["tensor_count"], 2)
            with self.assertRaises(ProvenanceError):
                provenance.verify_container_file(
                    src, self.trusted, self.policy)


class ProvenanceFailClosedTests(unittest.TestCase):
    def test_unavailable_crypto_fails_closed(self):
        with mock.patch.object(
                provenance, "_load_crypto",
                side_effect=ProvenanceUnavailableError("absent")):
            with self.assertRaises(ProvenanceUnavailableError):
                provenance.generate_signing_keys()
            # Round 30: malformed envelope refused as malformed
            # before crypto; a schema-valid one still fails closed
            # as unavailable when the backend is absent.
            with self.assertRaises(ProvenanceError):
                provenance.verify_envelope({}, ())
            with self.assertRaises(ProvenanceUnavailableError):
                provenance.verify_envelope(
                    {"kind": provenance.ENVELOPE_KIND, "version": 1,
                     "algorithm": "ed25519+mldsa65", "manifest": {},
                     "signatures": [{}, {}]}, ())

    def test_reserved_name_constants_pinned(self):
        # Issue #134: explicit names, order-independent refusal set.
        self.assertEqual(identity.EXPERIMENTAL_MANIFEST_NAME,
                         "hpsi.experimental.manifest")
        self.assertEqual(identity.PROVENANCE_ENVELOPE_NAME,
                         "hpsi.provenance.envelope")
        self.assertEqual(
            set(identity.RESERVED_NAMES),
            {identity.EXPERIMENTAL_MANIFEST_NAME,
             identity.PROVENANCE_ENVELOPE_NAME})
        self.assertEqual(provenance.PROVENANCE_TENSOR_NAME,
                         identity.PROVENANCE_ENVELOPE_NAME)
        self.assertEqual(
            provenance._SIGNING_REFUSED_RESERVED_NAMES,
            frozenset({identity.PROVENANCE_ENVELOPE_NAME}))
        self.assertNotIn(identity.EXPERIMENTAL_MANIFEST_NAME,
                         provenance._SIGNING_REFUSED_RESERVED_NAMES)

    def test_hybrid_policy_rejects_single_algorithm_config(self):
        with self.assertRaises(ValueError):
            ProvenancePolicy(("ed25519",), require_hybrid=True)


@unittest.skipUnless(CRYPTO, "cryptography+ML-DSA not installed")
class PipelineProvenanceTests(unittest.TestCase):
    """write_encoded/load_encoded opt-in; unsigned default intact."""

    def _encoded(self):
        import numpy as np
        from hpsi.experimental_pipeline import EncodedModel
        qkv = "gpt_neox.layers.0.attention.query_key_value.weight"
        return EncodedModel(
            reps={}, layers=1, residual=(qkv,),
            raw={qkv: np.zeros((4, 4), np.float16)})

    def test_unsigned_default_and_signed_opt_in(self):
        from hpsi.experimental_pipeline import load_encoded, write_encoded
        keys = provenance.generate_signing_keys()
        trusted = provenance.public_keys(keys)
        with tempfile.TemporaryDirectory() as tmp:
            unsigned = Path(tmp) / "u.hpsi"
            signed = Path(tmp) / "s.hpsi"
            encoded = self._encoded()
            write_encoded(unsigned, encoded)
            self.assertEqual(encoded.provenance_overhead_bytes, 0)
            model = load_encoded(unsigned)
            self.assertIsNone(model.provenance_manifest)
            self.assertEqual(model.provenance_overhead_bytes, 0)
            with self.assertRaises(ProvenanceError):
                load_encoded(unsigned, provenance_policy=ProvenancePolicy(),
                             trusted_public_keys=trusted)

            write_encoded(signed, encoded, provenance_private_keys=keys,
                          provenance_claims={"producer": "test"})
            self.assertGreater(encoded.provenance_overhead_bytes, 0)
            self.assertEqual(
                signed.stat().st_size - unsigned.stat().st_size,
                encoded.provenance_overhead_bytes)
            # Default load tolerates but does not verify the envelope;
            # overhead is counted in the honest payload either way.
            model = load_encoded(signed)
            self.assertIsNone(model.provenance_manifest)
            self.assertEqual(model.linears_payload_bytes,
                             32 + encoded.provenance_overhead_bytes)
            model = load_encoded(
                signed, provenance_policy=ProvenancePolicy(),
                trusted_public_keys=trusted)
            self.assertEqual(model.provenance_manifest["claims"],
                             {"producer": "test"})


if __name__ == "__main__":
    unittest.main()
