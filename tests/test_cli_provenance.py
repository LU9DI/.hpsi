"""CLI provenance keygen/sign/verify-provenance + key-file format.

Synthetic container only. Skips crypto paths when ``cryptography``
with ML-DSA is absent (CLI must then fail closed, exit 1, no files
left looking valid). Private key file must be 0600, never
overwritten, and refused at sign time if group/other accessible.
"""
from __future__ import annotations

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from hpsi import cli, provenance
from hpsi.provenance import ProvenanceError, ProvenanceUnavailableError
from hpsi.writer import TensorInput, write_container


def _crypto_available() -> bool:
    try:
        provenance._load_crypto()
        return True
    except ProvenanceUnavailableError:
        return False


CRYPTO = _crypto_available()


@unittest.skipUnless(CRYPTO, "cryptography+ML-DSA not installed")
class CliProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.container = self.dir / "model.hpsi"
        write_container(self.container, [
            TensorInput("a.weight", (256,), "u8", bytes(range(256))),
            TensorInput("b.bias", (4,), "u8", b"\x05\x06\x07\x08"),
        ])
        self.priv = self.dir / "keys.private.json"
        self.pub = self.dir / "keys.public.json"
        self.signed = self.dir / "model.signed.hpsi"

    def tearDown(self):
        self.tmp.cleanup()

    def _keygen(self):
        return cli.main(["provenance-keygen",
                         "--private-key-out", str(self.priv),
                         "--public-key-out", str(self.pub)])

    def _sign(self):
        return cli.main(["sign", str(self.container), str(self.signed),
                         "--private-key", str(self.priv),
                         "--claim", "producer=test"])

    def _verify(self, path=None, pub=None):
        return cli.main(["verify-provenance", str(path or self.signed),
                         "--public-key", str(pub or self.pub)])

    def test_keygen_sign_verify_roundtrip(self):
        self.assertEqual(self._keygen(), 0)
        if os.name == "posix":
            self.assertEqual(
                stat.S_IMODE(self.priv.stat().st_mode), 0o600)
        self.assertEqual(self._sign(), 0)
        self.assertEqual(self._verify(), 0)
        self.assertEqual(cli.main(
            ["verify-provenance", str(self.signed),
             "--public-key", str(self.pub), "--json"]), 0)

    def test_keygen_refuses_overwrite(self):
        self.assertEqual(self._keygen(), 0)
        before = self.priv.read_bytes()
        self.assertEqual(self._keygen(), 1)
        self.assertEqual(self.priv.read_bytes(), before)

    def test_sign_refuses_overwrite_and_same_path(self):
        self.assertEqual(self._keygen(), 0)
        self.assertEqual(self._sign(), 0)
        self.assertEqual(self._sign(), 1)
        self.assertEqual(cli.main(
            ["sign", str(self.container), str(self.container),
             "--private-key", str(self.priv)]), 1)

    def test_verify_unsigned_and_wrong_key_rejected(self):
        self.assertEqual(self._keygen(), 0)
        self.assertEqual(self._verify(path=self.container), 1)
        self.assertEqual(self._sign(), 0)
        other_priv = self.dir / "other.private.json"
        other_pub = self.dir / "other.public.json"
        self.assertEqual(cli.main(
            ["provenance-keygen", "--private-key-out", str(other_priv),
             "--public-key-out", str(other_pub)]), 0)
        self.assertEqual(self._verify(pub=other_pub), 1)

    def test_sign_refuses_world_readable_private_key(self):
        if os.name != "posix":
            self.skipTest("posix modes only")
        self.assertEqual(self._keygen(), 0)
        os.chmod(self.priv, 0o644)
        self.assertEqual(self._sign(), 1)
        self.assertFalse(self.signed.exists())

    def test_key_file_roundtrip_and_tamper_rejected(self):
        keys = provenance.generate_signing_keys()
        priv_doc = provenance.export_private_keys(keys)
        pub_doc = provenance.export_public_keys(
            provenance.public_keys(keys))
        loaded_priv = provenance.load_private_keys(
            json.loads(json.dumps(priv_doc)))
        loaded_pub = provenance.load_public_keys(
            json.loads(json.dumps(pub_doc)))
        self.assertEqual(
            [provenance.key_fingerprint(k.public_key())
             for k in loaded_priv],
            [provenance.key_fingerprint(k) for k in loaded_pub])
        # Fingerprint tamper, kind confusion, truncation: fail closed.
        bad = json.loads(json.dumps(pub_doc))
        bad["keys"][0]["key_fingerprint"] = "0" * 64
        with self.assertRaises(ProvenanceError):
            provenance.load_public_keys(bad)
        with self.assertRaises(ProvenanceError):
            provenance.load_public_keys(priv_doc)
        with self.assertRaises(ProvenanceError):
            provenance.load_private_keys(pub_doc)
        bad2 = json.loads(json.dumps(priv_doc))
        bad2["keys"] = bad2["keys"][:1]
        with self.assertRaises(ProvenanceError):
            provenance.load_private_keys(bad2)


if __name__ == "__main__":
    unittest.main()
