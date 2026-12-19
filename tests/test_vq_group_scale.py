import unittest

import numpy as np

from hpsi.vq_group_scale import VqGroupScaleError, decode, encode

rng = np.random.default_rng(7)
W = rng.normal(0, 0.05, (64, 256)).astype(np.float32)
A = np.exp(rng.normal(0, 1.0, 256))


class TestVqGroupScale(unittest.TestCase):
    def test_g64_fp16_same_scale_bytes_as_base(self):
        base = encode(W, A, group=128, scale_dtype=np.float32)
        g64 = encode(W, A, group=64, scale_dtype=np.float16)
        self.assertEqual(g64.byte_plan()["scales"], base.byte_plan()["scales"])
        self.assertEqual(g64.byte_plan()["total_bytes"],
                         base.byte_plan()["total_bytes"])
        self.assertTrue(np.isfinite(decode(g64, W.shape)).all())

    def test_g128_fp16_fewer_bytes(self):
        base = encode(W, A, group=128, scale_dtype=np.float32)
        fp16 = encode(W, A, group=128, scale_dtype=np.float16)
        self.assertLess(fp16.byte_plan()["total_bytes"],
                        base.byte_plan()["total_bytes"])

    def test_awq_never_worse_than_base_on_calibration(self):
        base = encode(W, A, group=128, scale_dtype=np.float32)
        awq = encode(W, A, group=128, scale_dtype=np.float32, awq=True)
        self.assertIsNotNone(awq.channel_scale)
        self.assertLessEqual(awq.weighted_rel_mse,
                             base.weighted_rel_mse * 1.0001)
        self.assertEqual(awq.byte_plan()["channel_scale_fp16"],
                         2 * W.shape[1])

    def test_fail_closed(self):
        with self.assertRaises(VqGroupScaleError):
            encode(W, -A)
        with self.assertRaises(VqGroupScaleError):
            encode(W, A, group=96)
        with self.assertRaises(VqGroupScaleError):
            decode(encode(W, A), (32, 256))


if __name__ == "__main__":
    unittest.main()
