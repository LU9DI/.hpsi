"""Tests for hpsi_linear_attention_state (stdlib unittest, synthetic)."""
import copy
import math
import random
import unittest

from hpsi.linear_attention_state import (
    LinearAttentionError,
    LinearAttentionState,
    breakeven_tokens,
    kv_cache_bytes,
    parallel_reference,
    phi,
    state_bytes,
)


def stream(rng, t, d):
    return ([[rng.gauss(0, 1) for _ in range(d)] for _ in range(t)],
            [[rng.gauss(0, 1) for _ in range(d)] for _ in range(t)],
            [[rng.gauss(0, 1) for _ in range(d)] for _ in range(t)])


class TestLinearAttentionState(unittest.TestCase):
    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(LinearAttentionError):
                LinearAttentionState(4, enabled=bad)
        with self.assertRaises(LinearAttentionError):
            parallel_reference([[0.0]], [[0.0]], [[0.0]])

    def test_phi_positive(self):
        for x in (-100.0, -1.0, 0.0, 1.0, 100.0):
            self.assertGreater(phi(x), 0.0)
        self.assertEqual(phi(0.0), 1.0)
        with self.assertRaises(LinearAttentionError):
            phi(float("nan"))

    def test_recurrent_equals_parallel_no_decay(self):
        rng = random.Random(91)
        qs, ks, vs = stream(rng, 40, 8)
        st = LinearAttentionState(8, enabled=True)
        got = []
        for q, k, v in zip(qs, ks, vs):
            st.update(k, v)
            got.append(st.query(q))
        ref = parallel_reference(qs, ks, vs, enabled=True)
        for a, b in zip(got, ref):
            for x, y in zip(a, b):
                self.assertAlmostEqual(x, y, places=12)

    def test_recurrent_equals_parallel_with_decay(self):
        rng = random.Random(92)
        qs, ks, vs = stream(rng, 40, 8)
        st = LinearAttentionState(8, decay=0.9, enabled=True)
        got = []
        for q, k, v in zip(qs, ks, vs):
            st.update(k, v)
            got.append(st.query(q))
        ref = parallel_reference(qs, ks, vs, decay=0.9, enabled=True)
        for a, b in zip(got, ref):
            for x, y in zip(a, b):
                self.assertAlmostEqual(x, y, places=12)

    def test_single_token_output_is_value(self):
        # One token: weights cancel, o == v exactly (any q, any decay).
        st = LinearAttentionState(3, decay=0.5, enabled=True)
        st.update([0.3, -1.2, 2.0], [1.5, -0.5, 0.25])
        for x, y in zip(st.query([9.0, -9.0, 0.0]), [1.5, -0.5, 0.25]):
            self.assertAlmostEqual(x, y, places=12)

    def test_empty_query_fails_closed(self):
        st = LinearAttentionState(4, enabled=True)
        with self.assertRaises(LinearAttentionError):
            st.query([0.0] * 4)

    def test_invalid_inputs(self):
        for dim in (0, -1, 513, True, 4.0, "4"):
            with self.assertRaises(LinearAttentionError):
                LinearAttentionState(dim, enabled=True)
        for decay in (0.0, -0.5, 1.5, True, float("inf"), float("nan")):
            with self.assertRaises(LinearAttentionError):
                LinearAttentionState(4, decay=decay, enabled=True)
        st = LinearAttentionState(3, enabled=True)
        for bad in ([0.0, 0.0], [0.0, 0.0, float("nan")],
                    [0.0, 0.0, True], "abc", None):
            with self.assertRaises(LinearAttentionError):
                st.update(bad, [0.0] * 3)
            with self.assertRaises(LinearAttentionError):
                st.update([0.0] * 3, bad)
        self.assertEqual(st.count, 0)  # no partial update

    def test_bytes_and_breakeven(self):
        self.assertEqual(state_bytes(64, 2), 16 + (64 * 64 + 64) * 2)
        self.assertEqual(kv_cache_bytes(4096, 64, 2), 2 * 4096 * 64 * 2)
        for d in (8, 32, 64, 128):
            t = breakeven_tokens(d, 2)
            self.assertGreater(kv_cache_bytes(t, d, 2), state_bytes(d, 2))
            self.assertLessEqual(kv_cache_bytes(t - 1, d, 2),
                                 state_bytes(d, 2))
        with self.assertRaises(LinearAttentionError):
            state_bytes(64, 3)
        with self.assertRaises(LinearAttentionError):
            kv_cache_bytes(-1, 64)

    def test_certificate_bound_holds(self):
        rng = random.Random(93)
        _, ks, vs = stream(rng, 200, 16)
        for decay in (1.0, 0.95, 0.8):
            st = LinearAttentionState(16, decay=decay, enabled=True)
            for k, v in zip(ks, vs):
                st.update(k, v)
            cert = st.certificate()
            self.assertLessEqual(cert["state_frobenius_norm"],
                                 cert["state_norm_bound"] + 1e-9)
            self.assertEqual(cert["downloaded_bytes"], 0)
            self.assertEqual(cert["count"], 200)
        cert = LinearAttentionState(16, decay=0.95, enabled=True).certificate()
        self.assertAlmostEqual(cert["effective_horizon"], 20.0)

    def test_entry_roundtrip(self):
        rng = random.Random(94)
        qs, ks, vs = stream(rng, 10, 6)
        st = LinearAttentionState(6, decay=0.9, enabled=True)
        for k, v in zip(ks, vs):
            st.update(k, v)
        back = LinearAttentionState.from_entry(st.to_entry(), enabled=True)
        self.assertEqual(back.count, 10)
        for x, y in zip(back.query(qs[0]), st.query(qs[0])):
            self.assertEqual(x, y)

    def test_entry_tampering_rejected(self):
        st = LinearAttentionState(4, enabled=True)
        st.update([0.1, -0.2, 0.3, 0.0], [1.0, 0.0, -1.0, 0.5])
        entry = st.to_entry()
        for mutate in (
                lambda e: e.update(kind="other"),
                lambda e: e.update(version=2),
                lambda e: e.update(shadow=False),
                lambda e: e.update(downloaded_bytes=1),
                lambda e: e.update(checksum="0" * 64),
                lambda e: e["s"][0].__setitem__(0, 999.0),
                lambda e: e.update(dim=5),
                lambda e: e.update(count=-1),
        ):
            bad = copy.deepcopy(entry)
            mutate(bad)
            with self.assertRaises(LinearAttentionError):
                LinearAttentionState.from_entry(bad, enabled=True)
        with self.assertRaises(LinearAttentionError):
            LinearAttentionState.from_entry(entry)  # no opt-in
        with self.assertRaises(LinearAttentionError):
            LinearAttentionState.from_entry("nope", enabled=True)

    def test_entry_consistency_invariants(self):
        # Forge entries with a *valid* checksum but impossible state:
        # z <= 0 with count > 0, and non-zero state with count == 0.
        import hashlib
        import json

        def resign(e):
            body = {k: v for k, v in e.items() if k != "checksum"}
            e["checksum"] = hashlib.sha256(json.dumps(
                body, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            return e

        st = LinearAttentionState(3, enabled=True)
        st.update([0.0, 0.0, 0.0], [1.0, 2.0, 3.0])
        bad = st.to_entry()
        bad["z"][0] = -1.0
        with self.assertRaises(LinearAttentionError):
            LinearAttentionState.from_entry(resign(bad), enabled=True)
        bad2 = LinearAttentionState(3, enabled=True).to_entry()
        bad2["s"][0][0] = 1.0
        with self.assertRaises(LinearAttentionError):
            LinearAttentionState.from_entry(resign(bad2), enabled=True)

    def test_parallel_reference_validation(self):
        with self.assertRaises(LinearAttentionError):
            parallel_reference([], [], [], enabled=True)
        with self.assertRaises(LinearAttentionError):
            parallel_reference([[0.0]], [[0.0], [0.0]], [[0.0]],
                               enabled=True)
        with self.assertRaises(LinearAttentionError):
            parallel_reference([[0.0, 0.0]], [[0.0]], [[0.0, 0.0]],
                               enabled=True)

    def test_decay_forgets_old_tokens(self):
        # alpha -> 0+: output tends to the latest value only.
        st = LinearAttentionState(2, decay=1e-9, enabled=True)
        st.update([0.0, 0.0], [100.0, 100.0])
        st.update([0.0, 0.0], [1.0, 2.0])
        out = st.query([0.0, 0.0])
        self.assertAlmostEqual(out[0], 1.0, places=6)
        self.assertAlmostEqual(out[1], 2.0, places=6)
        self.assertTrue(math.isfinite(out[0]))


if __name__ == "__main__":
    unittest.main()
