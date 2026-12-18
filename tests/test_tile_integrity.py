"""Tests for hpsi_tile_integrity (night24 local staging, synthetic only)."""
import hashlib
import random
import unittest

from hpsi.tile_integrity import (
    IntegrityError,
    Manifest,
    ManifestBuilder,
    TileRecord,
    inclusion_proof,
    manifest_from_dict,
    manifest_to_canonical_json,
    manifest_to_dict,
    redownload_plan,
    verify_proof,
    verify_tiles,
)


def chunks_of(data: bytes, size: int):
    return [data[i:i + size] for i in range(0, len(data), size)] or [b""]


def build(tiles, **kw):
    b = ManifestBuilder(enabled=True, **kw)
    for tid, data in tiles:
        b.add_tile(tid, chunks_of(data, 7))
    return b.finalize()


class TestBuilder(unittest.TestCase):
    def test_opt_in_required(self):
        with self.assertRaises(IntegrityError):
            ManifestBuilder()
        m = build([("a", b"x")])
        with self.assertRaises(IntegrityError):
            verify_tiles(m, {"a": [b"x"]})
        with self.assertRaises(IntegrityError):
            inclusion_proof(m, "a")
        with self.assertRaises(IntegrityError):
            manifest_from_dict(manifest_to_dict(m))

    def test_digest_matches_hashlib_and_chunking_invariant(self):
        data = bytes(range(256)) * 40
        for size in (1, 3, 7, 1024, len(data)):
            b = ManifestBuilder(enabled=True, max_chunk_bytes=len(data))
            rec = b.add_tile("t", chunks_of(data, size))
            self.assertEqual(rec.sha256, hashlib.sha256(data).hexdigest())
            self.assertEqual(rec.length, len(data))

    def test_oversized_chunk_rejected_without_mutation(self):
        b = ManifestBuilder(enabled=True, max_chunk_bytes=8)
        b.add_tile("ok", [b"12345678"])
        with self.assertRaises(IntegrityError):
            b.add_tile("bad", [b"123456789"])
        self.assertEqual(b.tile_count, 1)
        b.add_tile("bad", [b"1234", b"5678"])  # id reusable after failure
        self.assertEqual(b.tile_count, 2)

    def test_non_bytes_chunk_and_duplicate_and_bad_id(self):
        b = ManifestBuilder(enabled=True)
        with self.assertRaises(IntegrityError):
            b.add_tile("a", ["text"])
        b.add_tile("a", [b"x"])
        with self.assertRaises(IntegrityError):
            b.add_tile("a", [b"y"])
        for bad in ("", "a\x00b", "x" * 513, 3):
            with self.assertRaises(IntegrityError):
                b.add_tile(bad, [b"x"])

    def test_max_tiles_and_max_tile_bytes(self):
        b = ManifestBuilder(enabled=True, max_tiles=1)
        b.add_tile("a", [b"x"])
        with self.assertRaises(IntegrityError):
            b.add_tile("b", [b"x"])
        b2 = ManifestBuilder(enabled=True, max_tile_bytes=3)
        with self.assertRaises(IntegrityError):
            b2.add_tile("a", [b"ab", b"cd"])
        self.assertEqual(b2.tile_count, 0)

    def test_empty_tile_and_empty_manifest(self):
        m = build([("empty", b"")])
        self.assertEqual(m.records[0].sha256, hashlib.sha256(b"").hexdigest())
        empty = ManifestBuilder(enabled=True).finalize()
        self.assertEqual((empty.records, empty.total_bytes), ((), 0))
        self.assertTrue(verify_tiles(empty, {}, enabled=True).ok)
        with self.assertRaises(IntegrityError):
            inclusion_proof(empty, "x", enabled=True)

    def test_finalize_twice_add_rejected(self):
        b = ManifestBuilder(enabled=True)
        b.add_tile("a", [b"x"])
        b.finalize()
        with self.assertRaises(IntegrityError):
            b.add_tile("b", [b"x"])


class TestMerkle(unittest.TestCase):
    def test_incremental_root_matches_manifest_rederivation(self):
        # Manifest.__post_init__ re-derives root naively; builder uses the
        # O(log n) stack. Agreement for n=0..70 cross-checks both.
        rng = random.Random(24)
        for n in range(71):
            tiles = [(f"t{i}", rng.randbytes(rng.randrange(0, 50))) for i in range(n)]
            m = build(tiles)
            self.assertEqual(m.total_bytes, sum(len(d) for _, d in tiles))
            b = ManifestBuilder(enabled=True, retain_records=False)
            for tid, data in tiles:
                b.add_tile(tid, chunks_of(data, 5))
                self.assertLessEqual(b.stack_depth, max(1, b.tile_count.bit_length()))
            root, count, total = b.finalize_root()
            self.assertEqual((root, count, total), (m.merkle_root, n, m.total_bytes))

    def test_root_binds_id_length_and_order(self):
        base = build([("a", b"1234"), ("b", b"5678")]).merkle_root
        self.assertNotEqual(base, build([("a", b"1234"), ("c", b"5678")]).merkle_root)
        self.assertNotEqual(base, build([("b", b"5678"), ("a", b"1234")]).merkle_root)
        self.assertNotEqual(base, build([("a", b"12345"), ("b", b"5678")]).merkle_root)
        self.assertNotEqual(base, build([("a", b"5678"), ("b", b"1234")]).merkle_root)

    def test_proofs_verify_for_every_leaf(self):
        rng = random.Random(7)
        for n in list(range(1, 34)) + [64, 65, 100]:
            tiles = [(f"t{i}", rng.randbytes(20)) for i in range(n)]
            m = build(tiles)
            for rec in m.records:
                proof = inclusion_proof(m, rec.tile_id, enabled=True)
                self.assertTrue(verify_proof(m.merkle_root, rec, proof, enabled=True),
                                (n, rec.tile_id))

    def test_tampered_proof_record_root_fail(self):
        m = build([(f"t{i}", bytes([i]) * 10) for i in range(9)])
        rec = m.records[3]
        proof = inclusion_proof(m, "t3", enabled=True)
        forged = TileRecord("t3", rec.length, hashlib.sha256(b"evil").hexdigest())
        self.assertFalse(verify_proof(m.merkle_root, forged, proof, enabled=True))
        self.assertFalse(verify_proof("0" * 64, rec, proof, enabled=True))
        bad = tuple(("R", "f" * 64) if s[0] != "P" else s for s in proof)
        self.assertFalse(verify_proof(m.merkle_root, rec, bad, enabled=True))
        self.assertFalse(verify_proof(m.merkle_root, rec, (("X", None),), enabled=True))
        self.assertFalse(verify_proof(m.merkle_root, rec, (("L", "zz"),), enabled=True))
        with self.assertRaises(IntegrityError):
            inclusion_proof(m, "nope", enabled=True)


class TestVerify(unittest.TestCase):
    def setUp(self):
        self.tiles = [(f"t{i}", bytes([i]) * (100 + i)) for i in range(6)]
        self.m = build(self.tiles)
        self.src = {tid: chunks_of(d, 16) for tid, d in self.tiles}

    def test_all_ok_mapping_and_callable(self):
        r = verify_tiles(self.m, self.src, enabled=True)
        self.assertTrue(r.ok)
        self.assertEqual(r.checked_tiles, 6)
        r2 = verify_tiles(self.m, lambda tid: self.src.get(tid), enabled=True)
        self.assertTrue(r2.ok)

    def test_corrupt_missing_extra_localized(self):
        src = dict(self.src)
        src["t1"] = [b"\x01" * 100]          # truncated
        src["t2"] = [b"\xff" * 102]          # same length, wrong bytes
        del src["t4"]
        src["zzz"] = [b"extra"]
        r = verify_tiles(self.m, src, enabled=True)
        self.assertFalse(r.ok)
        self.assertEqual(r.corrupt_ids, ("t1", "t2"))
        self.assertEqual(r.missing_ids, ("t4",))
        self.assertEqual(r.extra_ids, ("zzz",))
        plan = redownload_plan(self.m, r)
        expect = 101 + 102 + 104
        self.assertEqual(plan["tile_ids"], ["t1", "t2", "t4"])
        self.assertEqual(plan["refetch_bytes"], expect)
        self.assertEqual(plan["saved_bytes"], self.m.total_bytes - expect)

    def test_fail_fast_raises(self):
        src = dict(self.src)
        src["t0"] = [b"wrong"]
        with self.assertRaises(IntegrityError):
            verify_tiles(self.m, src, enabled=True, fail_fast=True)
        with self.assertRaises(IntegrityError):
            verify_tiles(self.m, {}, enabled=True, fail_fast=True)

    def test_oversized_chunk_in_verify_rejected(self):
        with self.assertRaises(IntegrityError):
            verify_tiles(self.m, self.src, enabled=True, max_chunk_bytes=8)


class TestSerialization(unittest.TestCase):
    def test_roundtrip_and_canonical_json_stable(self):
        m = build([("a", b"hello"), ("b", b"world!")])
        m2 = manifest_from_dict(manifest_to_dict(m), enabled=True)
        self.assertEqual(m, m2)
        self.assertEqual(manifest_to_canonical_json(m), manifest_to_canonical_json(m2))

    def test_tampered_manifest_rejected(self):
        m = build([("a", b"hello"), ("b", b"world!")])
        for mutate in (
            lambda d: d.update(merkle_root="0" * 64),
            lambda d: d.update(total_bytes=999),
            lambda d: d["records"][0].update(length=999),
            lambda d: d["records"][0].update(sha256="0" * 64),
            lambda d: d["records"].reverse(),
            lambda d: d.update(version=2),
            lambda d: d.update(extra=1),
            lambda d: d["records"][0].update(extra=1),
            lambda d: d["records"].append(dict(d["records"][0])),
        ):
            d = manifest_to_dict(m)
            mutate(d)
            with self.assertRaises(IntegrityError):
                manifest_from_dict(d, enabled=True)

    def test_manifest_constructor_rejects_bad_root(self):
        rec = TileRecord("a", 1, hashlib.sha256(b"x").hexdigest())
        with self.assertRaises(IntegrityError):
            Manifest((rec,), "0" * 64, 1)


if __name__ == "__main__":
    unittest.main()
