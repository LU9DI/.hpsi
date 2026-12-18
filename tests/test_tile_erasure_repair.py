import itertools
import random
import unittest

from hpsi.tile_erasure_repair import (
    HEADER_BYTES,
    TileErasureRepairError,
    encode_shards,
    plan_parity,
    repair_payload,
    repair_shard_set,
)

E = {"enabled": True}


class TileErasureRepairTests(unittest.TestCase):
    def test_opt_in_strict_everywhere(self):
        enc = encode_shards(b"abc", 2, 1, **E)
        for bad in (False, 1, "yes", None):
            with self.assertRaises(TileErasureRepairError):
                encode_shards(b"abc", 2, 1, enabled=bad)
            with self.assertRaises(TileErasureRepairError):
                repair_payload(enc.shards, enabled=bad)
            with self.assertRaises(TileErasureRepairError):
                plan_parity(4, max_losses=1, max_overhead_ratio=2.0,
                            enabled=bad)

    def test_exact_recovery_every_loss_pattern_up_to_m(self):
        payload = bytes(range(256)) * 3 + b"tail!"
        enc = encode_shards(payload, 6, 3, **E)
        for keep in range(6, 10):
            for idxs in itertools.combinations(range(9), keep):
                got = repair_payload([enc.shards[i] for i in idxs], **E)
                self.assertEqual(got, payload)
        # None placeholders count as erasures too
        holed = [None, enc.shards[1], None, enc.shards[3], enc.shards[4],
                 enc.shards[5], enc.shards[6], None, enc.shards[8]]
        self.assertEqual(repair_payload(holed, **E), payload)

    def test_more_than_m_losses_fail_closed(self):
        enc = encode_shards(b"x" * 100, 6, 3, **E)
        with self.assertRaises(TileErasureRepairError):
            repair_payload(list(enc.shards[:5]), **E)
        with self.assertRaises(TileErasureRepairError):
            repair_payload([None] * 9, **E)
        with self.assertRaises(TileErasureRepairError):
            repair_payload([], **E)

    def test_corrupt_shards_are_erasures_not_wrong_data(self):
        payload = random.Random(7).randbytes(4096)
        enc = encode_shards(payload, 8, 2, **E)
        shards = list(enc.shards)
        shards[0] = shards[0][:-1] + bytes([shards[0][-1] ^ 0xFF])  # body rot
        shards[3] = shards[3][:HEADER_BYTES - 5]  # truncated
        self.assertEqual(repair_payload(shards, **E), payload)
        shards[5] = b"\x00" * len(shards[5])  # third loss > m=2
        with self.assertRaises(TileErasureRepairError):
            repair_payload(shards, **E)

    def test_mixed_sets_and_conflicting_duplicates_rejected(self):
        a = encode_shards(b"payload-a" * 10, 4, 2, **E)
        b = encode_shards(b"payload-b" * 10, 4, 2, **E)
        with self.assertRaises(TileErasureRepairError):
            repair_payload([a.shards[0], b.shards[1], a.shards[2],
                            a.shards[3]], **E)
        # duplicate identical shard is harmless; crafted conflicting
        # shard with a valid CRC for the same index is not
        self.assertEqual(
            repair_payload([a.shards[0], a.shards[0], a.shards[1],
                            a.shards[2], a.shards[3]], **E),
            b"payload-a" * 10)
        import zlib
        evil = bytearray(a.shards[0])
        evil[-1] ^= 1
        crc = zlib.crc32(bytes(evil[HEADER_BYTES:])) & 0xFFFFFFFF
        evil[HEADER_BYTES - 4:HEADER_BYTES] = crc.to_bytes(4, "big")
        with self.assertRaises(TileErasureRepairError):
            repair_payload([a.shards[0], bytes(evil), a.shards[1],
                            a.shards[2], a.shards[3]], **E)

    def test_crafted_parity_fails_sha256_not_silent(self):
        import zlib
        payload = b"honest payload" * 8
        enc = encode_shards(payload, 4, 2, **E)
        evil = bytearray(enc.shards[5])  # parity shard, valid CRC, wrong body
        evil[-1] ^= 1
        crc = zlib.crc32(bytes(evil[HEADER_BYTES:])) & 0xFFFFFFFF
        evil[HEADER_BYTES - 4:HEADER_BYTES] = crc.to_bytes(4, "big")
        with self.assertRaises(TileErasureRepairError):
            repair_payload([enc.shards[0], enc.shards[1], enc.shards[2],
                            bytes(evil)], **E)

    def test_repair_shard_set_regenerates_identical_set(self):
        payload = random.Random(11).randbytes(1000)
        enc = encode_shards(payload, 5, 3, **E)
        rebuilt = repair_shard_set(list(enc.shards[3:]), **E)
        self.assertEqual(rebuilt.shards, enc.shards)

    def test_edge_payloads_and_parameter_validation(self):
        for payload in (b"", b"a", b"ab", b"abc"):
            enc = encode_shards(payload, 4, 2, **E)
            self.assertEqual(repair_payload(list(enc.shards[2:]), **E),
                             payload)
        for k, m in ((0, 1), (1, 0), (200, 56), (-1, 2), (True, 2),
                     (4, 2.0)):
            with self.assertRaises(TileErasureRepairError):
                encode_shards(b"data", k, m, **E)
        with self.assertRaises(TileErasureRepairError):
            encode_shards("not-bytes", 2, 1, **E)
        with self.assertRaises(TileErasureRepairError):
            repair_payload([123, None], **E)

    def test_plan_parity_budget_fail_closed(self):
        plan = plan_parity(16, max_losses=4, max_overhead_ratio=1.25, **E)
        self.assertEqual((plan.m, plan.tolerable_losses), (4, 4))
        self.assertAlmostEqual(plan.overhead_ratio, 1.25)
        with self.assertRaises(TileErasureRepairError):
            plan_parity(16, max_losses=5, max_overhead_ratio=1.25, **E)
        with self.assertRaises(TileErasureRepairError):
            plan_parity(16, max_losses=0, max_overhead_ratio=2.0, **E)

    def test_overhead_accounting_includes_headers(self):
        enc = encode_shards(b"x" * 16000, 16, 4, **E)
        self.assertEqual(enc.stored_bytes,
                         20 * (1000 + HEADER_BYTES))
        self.assertAlmostEqual(enc.overhead_ratio,
                               20 * 1056 / 16000)


if __name__ == "__main__":
    unittest.main()
