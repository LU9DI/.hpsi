"""Hybrid X25519+ML-KEM-768 sealed artifacts (opt-in, fail-closed).

Synthetic bytes only; no container format, compression gate or
provenance behaviour is exercised or changed here. Crypto tests skip
when ``cryptography`` with ML-KEM is absent (the runtime then fails
closed, which is itself tested).
"""
from __future__ import annotations

import unittest

from hpsi.sealed_artifact import (
    MAGIC, SealedArtifactError, generate_sealing_keypair,
    open_sealed_artifact, recipient_fingerprint, seal_artifact,
    sealed_artifact_available)

CRYPTO = sealed_artifact_available()
DATA = b"\x00hpsi-synthetic-checkpoint\xff" * 128


@unittest.skipUnless(CRYPTO, "cryptography without ML-KEM")
class SealedArtifactTests(unittest.TestCase):
    def setUp(self):
        self.recipient = generate_sealing_keypair()
        self.blob = seal_artifact(
            DATA, self.recipient.public_keys(), label="checkpoint")

    def test_roundtrip_label_and_overhead(self):
        opened = open_sealed_artifact(
            self.blob, self.recipient, expected_label="checkpoint")
        self.assertEqual(opened, DATA)
        self.assertTrue(self.blob.startswith(MAGIC))
        self.assertNotIn(b"synthetic-checkpoint", self.blob)
        overhead = len(self.blob) - len(DATA)
        # Header + ML-KEM-768 ciphertext + GCM tag: real, declared
        # bytes -- never hidden inside a compression measurement.
        self.assertGreater(overhead, 1088)
        self.assertLess(overhead, 4096)
        again = seal_artifact(
            DATA, self.recipient.public_keys(), label="checkpoint")
        self.assertNotEqual(again, self.blob)  # fresh ephemeral/KEM

    def test_tamper_truncate_and_wrong_recipient_rejected(self):
        for index in (len(MAGIC) + 10, len(self.blob) // 2,
                      len(self.blob) - 1):
            mutant = bytearray(self.blob)
            mutant[index] ^= 1
            with self.assertRaises(SealedArtifactError):
                open_sealed_artifact(bytes(mutant), self.recipient)
        with self.assertRaises(SealedArtifactError):
            open_sealed_artifact(self.blob[:-8], self.recipient)
        with self.assertRaises(SealedArtifactError):
            open_sealed_artifact(DATA, self.recipient)  # unsealed input
        with self.assertRaises(SealedArtifactError):
            open_sealed_artifact(
                self.blob, generate_sealing_keypair())
        with self.assertRaises(SealedArtifactError):
            open_sealed_artifact(
                self.blob, self.recipient, expected_label="container")

    def test_downgrade_and_single_component_recipient_rejected(self):
        public = self.recipient.public_keys()
        self.assertEqual(
            len(recipient_fingerprint(public)), 128)  # SHA-512 hex
        for dropped in ("x25519", "mlkem768"):
            partial = {k: v for k, v in public.items() if k != dropped}
            with self.assertRaises(SealedArtifactError):
                seal_artifact(DATA, partial, label="checkpoint")
        # Relabelling the algorithm inside the authenticated header
        # breaks decryption even at the same length.
        mutant = self.blob.replace(b"mlkem768", b"mlkem000", 1)
        self.assertNotEqual(mutant, self.blob)
        with self.assertRaises(SealedArtifactError):
            open_sealed_artifact(mutant, self.recipient)
        with self.assertRaises(SealedArtifactError):
            seal_artifact(DATA, public, label="")


if __name__ == "__main__":
    unittest.main()
