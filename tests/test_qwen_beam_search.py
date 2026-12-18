import itertools
import math
import random
import unittest

from hpsi.qwen_beam_search import BeamSearch

EOS = 99


def make(**kw):
    kw.setdefault("beam_width", 2)
    kw.setdefault("eos_token_ids", [EOS])
    kw.setdefault("max_new_tokens", 8)
    kw.setdefault("enabled", True)
    return BeamSearch(**kw)


class TestBeamSearch(unittest.TestCase):
    def test_opt_in_and_validation(self):
        with self.assertRaises(ValueError):
            BeamSearch(beam_width=2, eos_token_ids=[EOS], max_new_tokens=4)
        for bad in (dict(beam_width=0), dict(beam_width=65),
                    dict(max_new_tokens=0), dict(length_penalty=-1.0),
                    dict(eos_token_ids=[]), dict(min_new_tokens=99),
                    dict(vocab_size=10, eos_token_ids=[10])):
            with self.assertRaises(ValueError, msg=str(bad)):
                make(**bad)

    def test_greedy_equivalence_width1(self):
        bs = make(beam_width=1)
        s = bs.step([[(1, -0.1), (2, -0.5), (EOS, -2.0)]])
        self.assertEqual(s.live[0].tokens, (1,))
        s = bs.step([[(3, -0.2), (EOS, -0.05)]])
        # EOS best -> finished, next live is token 3.
        self.assertEqual(s.finished[0].tokens, (1, EOS))
        self.assertEqual(s.live[0].tokens, (1, 3))
        self.assertEqual(bs.best(1)[0].tokens, (1, EOS))

    def test_pruning_ties_and_parent_indices(self):
        bs = make(beam_width=2)
        s = bs.step([[(5, -0.3), (4, -0.3), (6, -0.9)]])
        self.assertEqual([h.tokens for h in s.live], [(4,), (5,)])  # tie: id
        s = bs.step([[(7, -0.1), (8, -1.0)], [(7, -0.05), (9, -2.0)]])
        # (5,7)=-0.35 beats (4,7)=-0.40; parent_indices expose KV reorder.
        self.assertEqual([h.tokens for h in s.live], [(5, 7), (4, 7)])
        self.assertEqual(s.parent_indices, (1, 0))

    def test_length_penalty_changes_ranking(self):
        rows_seq = [[(1, -0.6), (EOS, -0.7)],
                    [(2, -0.6), (EOS, -0.1)],
                    [(EOS, -0.6)]]
        plain = make(beam_width=1, length_penalty=0.0)
        for rows in rows_seq:
            plain.step([rows])
        # finished: (EOS,)=-0.7 len1; (1,EOS)=-0.7 len2 tie -> tokens order;
        # live (1,2) then EOS -> (1,2,EOS)=-1.8
        self.assertEqual(plain.best(1)[0].cum_logprob, -0.7)
        penalized = make(beam_width=1, length_penalty=1.0)
        for rows in rows_seq:
            penalized.step([rows])
        best = penalized.best(1)[0]
        self.assertEqual(best.tokens, (1, EOS))  # longer wins under GNMT
        self.assertAlmostEqual(best.score, -0.7 / (7 / 6))

    def test_min_new_tokens_suppresses_eos(self):
        bs = make(beam_width=1, min_new_tokens=2)
        s = bs.step([[(EOS, -0.01), (1, -0.5)]])
        self.assertEqual(s.live[0].tokens, (1,))
        self.assertEqual(s.finished, ())
        s = bs.step([[(EOS, -0.01)]])
        self.assertEqual(s.finished[0].tokens, (1, EOS))
        self.assertTrue(s.done)  # no live beams
        with self.assertRaises(ValueError):
            bs.step([[(1, -0.1)]])

    def test_fail_closed_atomic(self):
        bs = make(beam_width=2)
        bs.step([[(1, -0.1), (2, -0.2)]])
        before = (bs.live, bs.finished, bs.done)
        bad_rows = [
            [[(1, -0.1)]],                                  # wrong row count
            [[(1, -0.1)], [(1, -0.1), (1, -0.2)]],          # duplicate
            [[(1, 0.5)], [(2, -0.1)]],                      # logprob > 0
            [[(1, float("nan"))], [(2, -0.1)]],             # nan
            [[(-1, -0.1)], [(2, -0.1)]],                    # token range
            [[], [(2, -0.1)]],                              # empty row
        ]
        for rows in bad_rows:
            with self.assertRaises(ValueError, msg=str(rows)):
                bs.step(rows)
            self.assertEqual((bs.live, bs.finished, bs.done), before)

    def test_max_tokens_and_early_stopping(self):
        bs = make(beam_width=1, max_new_tokens=2)
        bs.step([[(1, -0.1)]])
        s = bs.step([[(1, -0.1)]])
        self.assertTrue(s.done)
        bs = make(beam_width=2, early_stopping=True)
        bs.step([[(1, -0.1), (2, -0.2), (EOS, -0.05)]])
        s = bs.step([[(EOS, -0.01), (3, -5.0)], [(EOS, -0.01), (4, -5.0)]])
        self.assertTrue(s.done)  # >=2 finished, best finished >= best live

    def test_exact_vs_brute_force_wide_beam(self):
        # Seeded synthetic per-prefix log-probs over vocab 5 (+EOS);
        # beam wide enough to keep every prefix => best finished must
        # equal exhaustive search over all sequences up to horizon.
        rng = random.Random(20261218)
        vocab, horizon = [0, 1, 2, 3, 4], 3  # 25 live prefixes <= beam 64
        table = {}

        def row(prefix):
            if prefix not in table:
                raw = [rng.random() + 0.01 for _ in vocab + [EOS]]
                z = sum(raw)
                table[prefix] = [(t, math.log(p / z))
                                 for t, p in zip(vocab + [EOS], raw)]
            return table[prefix]

        best = None
        for length in range(1, horizon + 1):
            for seq in itertools.product(vocab, repeat=length - 1):
                cum = 0.0
                for i, tok in enumerate(seq + (EOS,)):
                    cum += dict(row(seq[:i]))[tok]
                if best is None or cum > best[0]:
                    best = (cum, seq + (EOS,))

        bs = make(beam_width=64, max_new_tokens=horizon)
        prefixes = [()]
        for _ in range(horizon):
            s = bs.step([row(p) for p in prefixes])
            prefixes = [h.tokens for h in s.live]
            if s.done:
                break
        got = bs.best(1)[0]
        self.assertTrue(got.finished)
        self.assertEqual(got.tokens, best[1])
        self.assertAlmostEqual(got.cum_logprob, best[0], places=12)

    def test_vocab_bound(self):
        bs = make(vocab_size=10, eos_token_ids=[9])
        with self.assertRaises(ValueError):
            bs.step([[(10, -0.1)]])


if __name__ == "__main__":
    unittest.main()
