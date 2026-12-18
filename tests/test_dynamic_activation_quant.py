import math
import random
import unittest

from hpsi.dynamic_activation_quant import (
    DynamicActivationQuantError,
    decode,
    dequantize,
    encode,
    matvec,
    quantize_activation,
)

E = {"enabled": True}


def token(dim=256, seed=1, outliers=4, outlier_scale=30.0):
    rng = random.Random(seed)
    x = [rng.gauss(0, 1) for _ in range(dim)]
    for i in rng.sample(range(dim), outliers):
        x[i] = rng.gauss(0, outlier_scale)
    return x


class TestDynamicActivationQuant(unittest.TestCase):
    def test_opt_in_strict(self):
        x = token()
        for bad in (False, 1, "yes", None):
            with self.assertRaises(DynamicActivationQuantError):
                quantize_activation(x, enabled=bad)
        q = quantize_activation(x, outlier_count=4, **E)
        for fn in (lambda: dequantize(q), lambda: encode(q),
                   lambda: decode(encode(q, **E)), lambda: matvec([[0.0] * 256], q)):
            with self.assertRaises(DynamicActivationQuantError):
                fn()

    def test_certificate_exact_and_outliers_fp32(self):
        x = token()
        q = quantize_activation(x, bits=8, group_size=64, outlier_count=4, **E)
        deq = dequantize(q, **E)
        mse = sum((a - b) ** 2 for a, b in zip(deq, x)) / len(x)
        self.assertAlmostEqual(q.exact_mse, mse, places=15)
        self.assertAlmostEqual(q.exact_l2_error, math.sqrt(mse * len(x)), places=12)
        top4 = sorted(range(len(x)), key=lambda i: (-abs(x[i]), i))[:4]
        self.assertEqual(set(q.outlier_indices), set(top4))
        for i in q.outlier_indices:  # fp32 side channel, near-exact
            self.assertAlmostEqual(deq[i], x[i], delta=abs(x[i]) * 1e-6 + 1e-9)
        self.assertEqual(q.stored_bytes, len(encode(q, **E)))

    def test_clip_never_worse_than_minmax_same_token(self):
        # group_size=dim, no outliers: clip search includes ratio 1.00.
        x = token(outliers=0)
        q = quantize_activation(x, bits=4, group_size=256, outlier_count=0, **E)
        qmax, scale = 7, max(abs(v) for v in x) / 7
        minmax_mse = sum((max(-qmax, min(qmax, round(v / scale))) * scale - v) ** 2
                         for v in x) / len(x)
        self.assertLessEqual(q.exact_mse, minmax_mse * 1.000001)

    def test_certificate_gate_fail_closed(self):
        x = token()
        q = quantize_activation(x, outlier_count=4, **E)
        with self.assertRaises(DynamicActivationQuantError):
            quantize_activation(x, outlier_count=4,
                                max_l2_error=q.exact_l2_error / 2, **E)
        ok = quantize_activation(x, outlier_count=4,
                                 max_l2_error=q.exact_l2_error, **E)
        self.assertEqual(ok.exact_l2_error, q.exact_l2_error)
        with self.assertRaises(DynamicActivationQuantError):
            quantize_activation(x, max_l2_error=-1, **E)

    def test_encode_decode_roundtrip_all_bits_groups(self):
        x = token(dim=200, seed=3)
        for bits in (2, 3, 4, 8):
            for group in (1, 16, 64, 200, 256):
                q = quantize_activation(x, bits=bits, group_size=group,
                                        outlier_count=5, **E)
                r = decode(encode(q, **E), **E)
                self.assertEqual((r.scales, r.codes, r.outlier_indices,
                                  r.outlier_values),
                                 (q.scales, q.codes, q.outlier_indices,
                                  q.outlier_values))
                self.assertIsNone(r.exact_mse)
                self.assertEqual(dequantize(r, **E), dequantize(q, **E))

    def test_matvec_matches_oracle_and_bound_holds(self):
        rng = random.Random(9)
        x = token(dim=128, seed=5)
        W = [[rng.gauss(0, 0.1) for _ in range(128)] for _ in range(16)]
        q = quantize_activation(x, bits=8, group_size=32, outlier_count=4, **E)
        res = matvec(W, q, **E)
        deq = dequantize(q, **E)
        for row, y, bound in zip(W, res.values, res.error_bounds):
            oracle = sum(w * d for w, d in zip(row, deq))
            exact = sum(w * v for w, v in zip(row, x))
            self.assertAlmostEqual(y, oracle, places=9)
            self.assertLessEqual(abs(y - exact), bound + 1e-9)
        self.assertEqual(res.dense_materialized, 0)
        with self.assertRaises(DynamicActivationQuantError):
            matvec(W, q, max_output_error_bound=max(res.error_bounds) / 2, **E)
        r = decode(encode(q, **E), **E)  # no certificate after decode
        self.assertIsNone(matvec(W, r, **E).error_bounds)
        with self.assertRaises(DynamicActivationQuantError):
            matvec(W, r, max_output_error_bound=1e9, **E)

    def test_zero_and_constant_and_determinism(self):
        q = quantize_activation([0.0] * 64, outlier_count=3, **E)
        self.assertEqual(q.exact_mse, 0.0)
        self.assertEqual(dequantize(decode(encode(q, **E), **E), **E), [0.0] * 64)
        x = token()
        a = quantize_activation(x, outlier_count=4, **E)
        b = quantize_activation(list(x), outlier_count=4, **E)
        self.assertEqual(encode(a, **E), encode(b, **E))

    def test_invalid_inputs(self):
        x = token()
        for kw in ({"bits": 5}, {"bits": True}, {"group_size": 0},
                   {"outlier_count": 256}, {"outlier_count": -1}):
            with self.assertRaises(DynamicActivationQuantError):
                quantize_activation(x, **kw, **E)
        for bad in ([], [float("nan")] * 8, [float("inf")] * 8, [True] * 8,
                    "abc", [1e300] * 8):
            with self.assertRaises(DynamicActivationQuantError):
                quantize_activation(bad, outlier_count=1, **E)
        q = quantize_activation(x, outlier_count=4, **E)
        with self.assertRaises(DynamicActivationQuantError):
            matvec([[0.0] * 10], q, **E)
        with self.assertRaises(DynamicActivationQuantError):
            matvec([[float("nan")] * 256], q, **E)

    def test_corrupt_blobs_rejected(self):
        x = token(dim=64, seed=2)
        q = quantize_activation(x, bits=4, group_size=16, outlier_count=2, **E)
        blob = encode(q, **E)
        variants = [b"", b"XXXXX" + blob[5:], blob[:-1], blob + b"\x00",
                    blob[:5] + b"\xc0\x00" + blob[6:]]  # non-minimal varint
        # flip a padding bit: dim=64,bits=4 -> no padding; use dim=63
        q2 = quantize_activation(token(dim=63, seed=2), bits=4, group_size=16,
                                 outlier_count=2, **E)
        b2 = bytearray(encode(q2, **E))
        # last packed byte sits before outlier deltas/values (2 deltas + 8B)
        b2[-11] |= 0xF0
        variants.append(bytes(b2))
        # invalid packed code 0xF in first code nibble
        b3 = bytearray(blob)
        header = 5 + 1 + 1 + 1 + 1 + 2 * 4  # magic,dim,bits,group,k,fp16 scales
        b3[header] = (b3[header] & 0xF0) | 0x0F
        variants.append(bytes(b3))
        for v in variants:
            with self.assertRaises(DynamicActivationQuantError, msg=repr(v[:16])):
                decode(v, **E)


if __name__ == "__main__":
    unittest.main()
