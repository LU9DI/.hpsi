"""Hash-chain prev_sha256: seal/verify, universal generations, MoE manifest."""
import json
import tempfile
import unittest
from pathlib import Path

from hpsi.memory.manifest_chain import (
    GENESIS_SHA256, ManifestChainError, seal_manifest, verify_chain,
    verify_manifest)
from hpsi.memory.memory_core import IntegrityError
from hpsi.memory.moe_checkpoint import MoECheckpoint
from hpsi.memory.universal_format import (
    UniversalSource, verify_generation_chain, write_universal)
from tests.test_moe_checkpoint import gen_checkpoint, write_safetensors
from tests.test_weights_stream import make_file


class ManifestChainTest(unittest.TestCase):
    def test_seal_verify_chain_and_tamper(self):
        a = seal_manifest({"n": 1})
        b = seal_manifest({"n": 2}, a["manifest_sha256"])
        self.assertEqual(a["prev_sha256"], GENESIS_SHA256)
        self.assertEqual(verify_chain([a, b]), b["manifest_sha256"])
        self.assertEqual(verify_chain([]), GENESIS_SHA256)
        with self.assertRaises(ManifestChainError):  # reorder
            verify_chain([b, a])
        with self.assertRaises(ManifestChainError):  # gap
            verify_chain([b])
        tampered = dict(b, n=3)
        with self.assertRaises(ManifestChainError):  # content tamper
            verify_manifest(tampered)
        relinked = dict(b, prev_sha256=GENESIS_SHA256)
        with self.assertRaises(ManifestChainError):  # linkage tamper
            verify_manifest(relinked)
        with self.assertRaises(ManifestChainError):  # bad prev format
            seal_manifest({"n": 1}, "xyz")
        legacy = {"n": 1}
        from hpsi.memory.manifest_chain import manifest_sha256
        legacy["manifest_sha256"] = manifest_sha256(legacy)
        with self.assertRaises(ManifestChainError):  # unchained rejected
            verify_manifest(legacy)
        self.assertEqual(verify_manifest(legacy, allow_legacy=True),
                         legacy["manifest_sha256"])

    def test_universal_generations_chain(self):
        with tempfile.TemporaryDirectory() as td:
            src_path = make_file(td)
            out = Path(td) / "uni"
            m1 = write_universal(src_path, out, tensors=["w"],
                                 chunk_bytes=1024,
                                 prev_sha256=GENESIS_SHA256)
            # Second generation, different content, chained onto m1.
            m2 = write_universal(src_path, out, tensors=["big"],
                                 chunk_bytes=1024,
                                 prev_sha256=m1["manifest_sha256"])
            self.assertEqual(m2["prev_sha256"], m1["manifest_sha256"])
            reopened = UniversalSource(out)
            self.assertEqual(reopened.prev_sha256, m1["manifest_sha256"])
            self.assertEqual(reopened.manifest()["manifest_sha256"],
                             m2["manifest_sha256"])
            chain = verify_generation_chain(out)
            self.assertEqual([c["manifest_sha256"] for c in chain],
                             [m1["manifest_sha256"], m2["manifest_sha256"]])
            self.assertEqual(verify_chain(chain), m2["manifest_sha256"])
            # Tamper ancestor seal -> chain walk fails closed.
            anc = out / "generations" / m1["manifest_sha256"] / "manifest.json"
            data = json.loads(anc.read_text())
            data["payload_bytes"] += 1
            anc.write_text(json.dumps(data))
            with self.assertRaises(IntegrityError):
                verify_generation_chain(out)

    def test_universal_legacy_unchained_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            src_path = make_file(td)
            out = Path(td) / "uni"
            m = write_universal(src_path, out, tensors=["w"],
                                chunk_bytes=1024)
            self.assertNotIn("prev_sha256", m)
            self.assertIsNone(UniversalSource(out).prev_sha256)
            self.assertEqual(len(verify_generation_chain(out)), 1)
            with self.assertRaises(ManifestChainError):
                write_universal(src_path, out, tensors=["w"],
                                prev_sha256="not-a-hash")

    def test_moe_checkpoint_manifest_chains(self):
        with tempfile.TemporaryDirectory() as td:
            tensors, _ = gen_checkpoint("mixtral")
            path = Path(td) / "moe.safetensors"
            write_safetensors(path, tensors)
            ckpt = MoECheckpoint(path, budget_bytes=1 << 20, topk=2)
            ckpt.forward_token([0.01] * ckpt.hidden)
            m1 = ckpt.checkpoint_manifest()
            self.assertEqual(m1["format"], "HPSI-MOE-CHECKPOINT")
            self.assertEqual(m1["layout"], "mixtral")
            self.assertIsNone(m1["gate_claim"])
            self.assertGreater(m1["blocks_pinned"], 0)
            self.assertLessEqual(m1["blocks_pinned"], m1["blocks_total"])
            m2 = ckpt.checkpoint_manifest(m1["manifest_sha256"])
            self.assertEqual(verify_chain([m1, m2]), m2["manifest_sha256"])


if __name__ == "__main__":
    unittest.main()
