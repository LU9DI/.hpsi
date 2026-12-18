import math
import random
import struct
import unittest

from hpsi.kivi_kv import (KiviError, KiviKVCache, block_bytes,
                          decode_block, encode_block)


def f16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def rand_block(rng, group=32, dim=64, k_chan_scale=None):
    k = [[rng.gauss(0, (k_chan_scale or {}).get(ch, 1.0))
          for ch in range(dim)] for _ in range(group)]
    v = [[rng.gauss(0, 1.0) for _ in range(dim)] for _ in range(group)]
    return k, v


class TestKivi(unittest.TestCase):
    def test_opt_in_strict(self):
        k, v = rand_block(random.Random(1))
        for bad in (False, 1, "yes", None):
            with self.assertRaises(KiviError):
                encode_block(k, v, enabled=bad)
            with self.assertRaises(KiviError):
                KiviKVCache(64, enabled=bad)

    def test_config_fail_closed(self):
        k, v = rand_block(random.Random(1))
        for kw in ({"bits": 3}, {"bits": True}, {"group": 7},
                   {"group": 32.0}):
            with self.assertRaises(KiviError):
                encode_block(k, v, enabled=True, **kw)
        with self.assertRaises(KiviError):      # wrong token count
            encode_block(k[:16], v[:16], enabled=True)
        with self.assertRaises(KiviError):      # dim % group != 0
            encode_block([r[:48] for r in k], [r[:48] for r in v],
                         enabled=True)
        bad = [row[:] for row in k]
        bad[0][0] = float("nan")
        with self.assertRaises(KiviError):
            encode_block(bad, v, enabled=True)
        bad[0][0] = True
        with self.assertRaises(KiviError):
            encode_block(bad, v, enabled=True)

    def test_constant_block_exact(self):
        k = [[1.5] * 64 for _ in range(32)]
        v = [[-0.25] * 64 for _ in range(32)]
        e = encode_block(k, v, bits=2, enabled=True)
        dk, dv = decode_block(e, enabled=True)
        self.assertEqual(dk, k)
        self.assertEqual(dv, v)

    def test_error_bound_per_group(self):
        # |err| <= scale/2 + fp16 min rounding slack, per group scale
        rng = random.Random(2)
        k, v = rand_block(rng, k_chan_scale={3: 20.0, 40: 15.0})
        e = encode_block(k, v, bits=2, enabled=True)
        dk, dv = decode_block(e, enabled=True)
        for ch in range(64):
            col = [k[t][ch] for t in range(32)]
            scale = (max(col) - min(col)) / 3
            for t in range(32):
                self.assertLessEqual(abs(dk[t][ch] - k[t][ch]),
                                     scale / 2 + 0.01 * max(1, abs(k[t][ch])))
        for t in range(32):
            for g0 in (0, 32):
                seg = v[t][g0:g0 + 32]
                scale = (max(seg) - min(seg)) / 3
                for ch in range(g0, g0 + 32):
                    self.assertLessEqual(abs(dv[t][ch] - v[t][ch]),
                                         scale / 2 + 0.01)

    def test_channel_outlier_isolated_in_k(self):
        # The KIVI point: a 50x outlier channel must not hurt other
        # K channels (per-channel grouping), unlike per-token schemes.
        rng = random.Random(3)
        k, v = rand_block(rng, k_chan_scale={0: 50.0})
        e = encode_block(k, v, bits=2, enabled=True)
        dk, _ = decode_block(e, enabled=True)
        err_clean = max(abs(dk[t][ch] - k[t][ch])
                        for t in range(32) for ch in range(1, 64))
        col0 = [k[t][0] for t in range(32)]
        self.assertLess(err_clean, (max(col0) - min(col0)) / 30)

    def test_bytes_exact(self):
        k, v = rand_block(random.Random(4))
        e2 = encode_block(k, v, bits=2, group=32, enabled=True)
        # codes: 2 * 32*64 * 2bit = 1024 B; meta: K 64*4 + V 32*2*4
        self.assertEqual(block_bytes(e2), 1024 + 256 + 256)
        e4 = encode_block(k, v, bits=4, group=32, enabled=True)
        self.assertEqual(block_bytes(e4), 2048 + 256 + 256)

    def test_corrupt_entry_fail_closed(self):
        k, v = rand_block(random.Random(5))
        e = encode_block(k, v, enabled=True)
        for mut in ({"format": "x"}, {"bits": 4}, {"dim": 32},
                    {"k_codes": e["k_codes"][:-1]},
                    {"k_meta": b"\x00" * 8},
                    {"v_meta": struct.pack("<ee", -1.0, 0.0)
                     + e["v_meta"][4:]}):
            bad = dict(e, **mut)
            with self.assertRaises(KiviError):
                decode_block(bad, enabled=True)
        with self.assertRaises(KiviError):
            decode_block(e)                      # no opt-in

    def test_cache_residual_and_flush(self):
        rng = random.Random(6)
        c = KiviKVCache(64, bits=2, group=32, residual=32, enabled=True)
        toks = []
        for _ in range(100):
            k = [rng.gauss(0, 1) for _ in range(64)]
            v = [rng.gauss(0, 1) for _ in range(64)]
            toks.append((k, v))
            c.append(k, v)
        self.assertEqual(c.tokens, 100)
        self.assertEqual(len(c.blocks), 2)       # 64 quantized
        self.assertEqual(len(c.residual), 36)    # 32 cap + remainder
        self.assertEqual(c.stored_bytes(),
                         2 * block_bytes(c.blocks[0]) + 36 * 64 * 4)
        self.assertEqual(c.dense_materialized, 0)

    def test_residual_only_attention_exact(self):
        # Everything still in residual -> attend == exact attention
        # over fp16-rounded K/V.
        rng = random.Random(7)
        c = KiviKVCache(64, bits=2, group=32, residual=1000, enabled=True)
        toks = []
        for _ in range(50):
            k = [f16(rng.gauss(0, 1)) for _ in range(64)]
            v = [f16(rng.gauss(0, 1)) for _ in range(64)]
            toks.append((k, v))
            c.append(k, v)
        q = [rng.gauss(0, 1) for _ in range(64)]
        got = c.attend(q)
        s = [sum(a * b for a, b in zip(q, k)) / 8.0 for k, _ in toks]
        mx = max(s)
        w = [math.exp(x - mx) for x in s]
        exp = [sum(w[t] * toks[t][1][i] for t in range(50)) / sum(w)
               for i in range(64)]
        for a, b in zip(got, exp):
            self.assertAlmostEqual(a, b, places=12)

    def test_attend_matches_decoded_blocks(self):
        rng = random.Random(8)
        c = KiviKVCache(64, bits=4, group=32, residual=0, enabled=True)
        for _ in range(64):
            c.append([rng.gauss(0, 1) for _ in range(64)],
                     [rng.gauss(0, 1) for _ in range(64)])
        q = [rng.gauss(0, 1) for _ in range(64)]
        got = c.attend(q)
        rows = []
        for e in c.blocks:
            dk, dv = decode_block(e, enabled=True)
            rows.extend(zip(dk, dv))
        s = [sum(a * b for a, b in zip(q, k)) / 8.0 for k, _ in rows]
        mx = max(s)
        w = [math.exp(x - mx) for x in s]
        exp = [sum(w[t] * rows[t][1][i] for t in range(64)) / sum(w)
               for i in range(64)]
        for a, b in zip(got, exp):
            self.assertAlmostEqual(a, b, places=12)

    def test_cache_fail_closed(self):
        c = KiviKVCache(64, enabled=True)
        with self.assertRaises(KiviError):
            c.attend([0.0] * 64)                 # empty
        with self.assertRaises(KiviError):
            c.append([0.0] * 63, [0.0] * 64)
        with self.assertRaises(KiviError):
            c.append([float("inf")] * 64, [0.0] * 64)
        self.assertEqual(c.tokens, 0)            # no partial write
        with self.assertRaises(KiviError):
            KiviKVCache(48, group=32, enabled=True)
        with self.assertRaises(KiviError):
            KiviKVCache(64, residual=-1, enabled=True)

    def test_determinism(self):
        k, v = rand_block(random.Random(9))
        a = encode_block(k, v, enabled=True)
        b = encode_block(k, v, enabled=True)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
