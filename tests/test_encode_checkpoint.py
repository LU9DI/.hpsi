import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from hpsi.encode_checkpoint import (
    CheckpointError, EncodeCheckpoint, run_resumable)

NAMES = [f"model.layers.{i}.mlp.gate_proj.weight" for i in range(28)]


def fake_encode(name):
    return hashlib.sha256(("payload:" + name).encode()).digest() * 4


class TestEncodeCheckpoint(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "staging"

    def tearDown(self):
        self.tmp.cleanup()

    def test_interrupt_then_resume_encodes_only_remaining(self):
        calls = []

        def dying(name):
            if len(calls) == 10:
                raise RuntimeError("session limit")
            calls.append(name)
            return fake_encode(name)

        with self.assertRaises(RuntimeError):
            run_resumable(EncodeCheckpoint(self.dir, NAMES), dying)
        self.assertEqual(len(calls), 10)

        resumed = []
        stats = run_resumable(
            EncodeCheckpoint(self.dir, NAMES),
            lambda n: resumed.append(n) or fake_encode(n))
        self.assertEqual(stats.skipped_verified, 10)
        self.assertEqual(stats.encoded, 18)
        self.assertEqual(resumed, NAMES[10:])

    def test_resumed_manifest_identical_to_uninterrupted(self):
        other = Path(self.tmp.name) / "clean"
        run_resumable(EncodeCheckpoint(other, NAMES), fake_encode)
        calls = {"n": 0}

        def dying(name):
            calls["n"] += 1
            if calls["n"] > 7:
                raise RuntimeError("kill")
            return fake_encode(name)

        with self.assertRaises(RuntimeError):
            run_resumable(EncodeCheckpoint(self.dir, NAMES), dying)
        run_resumable(EncodeCheckpoint(self.dir, NAMES), fake_encode)
        self.assertEqual(
            (self.dir / "checkpoint-manifest.json").read_bytes(),
            (other / "checkpoint-manifest.json").read_bytes())

    def test_corrupt_payload_fails_closed_by_default(self):
        run_resumable(EncodeCheckpoint(self.dir, NAMES), fake_encode)
        ckpt = EncodeCheckpoint(self.dir, NAMES)
        path = ckpt.payload_path(NAMES[3])
        path.write_bytes(b"x" * path.stat().st_size)
        with self.assertRaises(CheckpointError):
            run_resumable(EncodeCheckpoint(self.dir, NAMES), fake_encode)

    def test_corrupt_payload_reencode_opt_in_only_that_tensor(self):
        run_resumable(EncodeCheckpoint(self.dir, NAMES), fake_encode)
        ckpt = EncodeCheckpoint(self.dir, NAMES)
        ckpt.payload_path(NAMES[3]).write_bytes(b"corrupt!")
        redone = []
        stats = run_resumable(
            EncodeCheckpoint(self.dir, NAMES),
            lambda n: redone.append(n) or fake_encode(n),
            on_corrupt="reencode")
        self.assertEqual(redone, [NAMES[3]])
        self.assertEqual(stats.reencoded_corrupt, 1)
        self.assertEqual(stats.skipped_verified, 27)

    def test_missing_payload_and_foreign_manifest_fail_closed(self):
        run_resumable(EncodeCheckpoint(self.dir, NAMES), fake_encode)
        ckpt = EncodeCheckpoint(self.dir, NAMES)
        ckpt.payload_path(NAMES[0]).unlink()
        with self.assertRaises(CheckpointError):
            run_resumable(EncodeCheckpoint(self.dir, NAMES), fake_encode)
        with self.assertRaises(CheckpointError):  # extra tensor in manifest
            EncodeCheckpoint(self.dir, NAMES[1:])

    def test_corrupt_manifest_json_and_schema_fail_closed(self):
        self.dir.mkdir(parents=True)
        (self.dir / "checkpoint-manifest.json").write_text("{not json")
        with self.assertRaises(CheckpointError):
            EncodeCheckpoint(self.dir, NAMES)
        (self.dir / "checkpoint-manifest.json").write_text(
            json.dumps({"schema": "other/9", "tensors": {}}))
        with self.assertRaises(CheckpointError):
            EncodeCheckpoint(self.dir, NAMES)

    def test_validation(self):
        with self.assertRaises(ValueError):
            EncodeCheckpoint(self.dir, [])
        with self.assertRaises(ValueError):
            EncodeCheckpoint(self.dir, ["a", "a"])
        with self.assertRaises(ValueError):
            EncodeCheckpoint(self.dir, ["bad\x00name"])
        ckpt = EncodeCheckpoint(self.dir, NAMES)
        with self.assertRaises(ValueError):
            ckpt.record(NAMES[0], b"")
        with self.assertRaises(ValueError):
            ckpt.record("not.in.job", b"x")
        with self.assertRaises(ValueError):
            run_resumable(ckpt, fake_encode, on_corrupt="ignore")

    def test_tensor_name_never_becomes_path(self):
        evil = ["../../etc/passwd", "a/b/c"]
        ckpt = EncodeCheckpoint(self.dir, evil)
        run_resumable(ckpt, fake_encode)
        for name in evil:
            self.assertEqual(ckpt.payload_path(name).parent, self.dir)
        self.assertTrue(ckpt.is_complete())
        self.assertEqual(ckpt.remaining(), [])


if __name__ == "__main__":
    unittest.main()
