"""Tests: exact sequence packing (varlen) reference. Stdlib unittest."""

import math
import random
import unittest

from hpsi.sequence_packing import (
    PackedBatch,
    Segment,
    SequencePackingError,
    activation_bytes,
    pack_sequences,
    packed_causal_attention,
    unpack_rows,
)


def dense_causal_attention(q, k, v):
    """Independent per-sequence oracle (dense scores, plain softmax)."""
    d = len(q[0])
    scale = 1.0 / math.sqrt(d)
    out = []
    for i in range(len(q)):
        scores = [
            scale * sum(a * b for a, b in zip(q[i], k[j]))
            for j in range(i + 1)
        ]
        m = max(scores)
        ws = [math.exp(s - m) for s in scores]
        denom = sum(ws)
        out.append(
            tuple(
                sum(ws[j] * v[j][t] for j in range(i + 1)) / denom
                for t in range(len(v[0]))
            )
        )
    return out


class TestPackingPlan(unittest.TestCase):
    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(SequencePackingError):
                pack_sequences([4, 4], 8, enabled=bad)

    def test_first_fit_decreasing_deterministic(self):
        batch = pack_sequences([3, 8, 2, 5, 8], 10, enabled=True)
        self.assertEqual(batch.total_tokens, 26)
        self.assertEqual(len(batch.rows), 3)  # 8+2, 8, 5+3
        self.assertEqual(batch.packed_slots, 30)
        self.assertEqual(batch.padded_baseline_slots, 40)
        again = pack_sequences([3, 8, 2, 5, 8], 10, enabled=True)
        self.assertEqual(batch, again)
        seen = sorted(s.seq_index for row in batch.rows for s in row)
        self.assertEqual(seen, [0, 1, 2, 3, 4])

    def test_position_ids_restart_per_segment(self):
        batch = pack_sequences([3, 2], 8, enabled=True)
        self.assertEqual(len(batch.rows), 1)
        # Longest first: seq0 (len3) then seq1 (len2); positions restart.
        self.assertEqual(batch.position_ids(0), (0, 1, 2, 0, 1))
        with self.assertRaises(SequencePackingError):
            batch.position_ids(1)

    def test_fail_closed(self):
        for lengths, max_len in (
            ([], 8),
            ([0], 8),
            ([-1], 8),
            ([True], 8),
            ([2.5], 8),
            ([9], 8),  # longer than max_len: reject, never truncate
            ([4], 0),
            ([4], True),
            ("abc", 8),
        ):
            with self.assertRaises(SequencePackingError):
                pack_sequences(lengths, max_len, enabled=True)

    def test_homogeneous_lengths_gain_nothing(self):
        # Honest negative: uniform lengths -> packed == padded baseline.
        batch = pack_sequences([512] * 8, 512, enabled=True)
        self.assertEqual(batch.packed_slots, batch.padded_baseline_slots)
        self.assertEqual(batch.slot_saving_fraction, 0.0)


class TestPackedAttentionExactness(unittest.TestCase):
    def _run_case(self, lengths, max_len, d=8, seed=7):
        rng = random.Random(seed)
        seqs = []
        for length in lengths:
            seqs.append(
                (
                    [[rng.gauss(0, 1) for _ in range(d)] for _ in range(length)],
                    [[rng.gauss(0, 1) for _ in range(d)] for _ in range(length)],
                    [[rng.gauss(0, 1) for _ in range(d)] for _ in range(length)],
                )
            )
        batch = pack_sequences(lengths, max_len, enabled=True)
        row_outputs = []
        for row in batch.rows:
            q, k, v = [], [], []
            for seg in row:
                sq, sk, sv = seqs[seg.seq_index]
                q += sq
                k += sk
                v += sv
            row_outputs.append(
                packed_causal_attention(q, k, v, row, enabled=True)
            )
        per_seq = unpack_rows(batch, row_outputs)
        max_err = 0.0
        for i, (sq, sk, sv) in enumerate(seqs):
            oracle = dense_causal_attention(sq, sk, sv)
            self.assertEqual(len(per_seq[i]), len(oracle))
            for got, want in zip(per_seq[i], oracle):
                for a, b in zip(got, want):
                    max_err = max(max_err, abs(a - b))
        return max_err

    def test_exact_vs_per_sequence_oracle(self):
        err = self._run_case([1, 5, 3, 8, 2, 7, 4], 16)
        self.assertLessEqual(err, 1e-12)

    def test_exact_single_sequence_and_full_rows(self):
        self.assertLessEqual(self._run_case([16], 16), 1e-12)
        self.assertLessEqual(self._run_case([16, 16, 16], 16), 1e-12)

    def test_no_cross_segment_leakage(self):
        # A huge key in segment A must not affect segment B at all.
        q = [[0.0], [1.0]]
        k = [[1000.0], [0.0]]
        v = [[5.0], [7.0]]
        out = packed_causal_attention(
            q, k, v, [Segment(0, 0, 1), Segment(1, 1, 1)], enabled=True
        )
        self.assertEqual(out[1], (7.0,))

    def test_fail_closed(self):
        q = [[1.0, 0.0], [0.0, 1.0]]
        good = [Segment(0, 0, 2)]
        with self.assertRaises(SequencePackingError):  # opt-in
            packed_causal_attention(q, q, q, good)
        with self.assertRaises(SequencePackingError):  # gap in tiling
            packed_causal_attention(
                q, q, q, [Segment(0, 1, 1)], enabled=True
            )
        with self.assertRaises(SequencePackingError):  # over-cover
            packed_causal_attention(
                q, q, q, [Segment(0, 0, 3)], enabled=True
            )
        with self.assertRaises(SequencePackingError):  # NaN
            packed_causal_attention(
                [[float("nan"), 0.0]] + q[1:], q, q, good, enabled=True
            )
        with self.assertRaises(SequencePackingError):  # ragged
            packed_causal_attention(
                [[1.0], [0.0, 1.0]], q, q, good, enabled=True
            )
        with self.assertRaises(SequencePackingError):  # bad scale
            packed_causal_attention(
                q, q, q, good, scale=0.0, enabled=True
            )

    def test_unpack_fail_closed(self):
        batch = pack_sequences([3, 2], 8, enabled=True)
        with self.assertRaises(SequencePackingError):
            unpack_rows(batch, [tuple(range(4))])  # need 5
        with self.assertRaises(SequencePackingError):
            unpack_rows(batch, [])
        self.assertIsInstance(batch, PackedBatch)

    def test_activation_bytes(self):
        self.assertEqual(activation_bytes(100, 4096), 100 * 4096 * 2)
        with self.assertRaises(SequencePackingError):
            activation_bytes(0, 4096)


if __name__ == "__main__":
    unittest.main()
