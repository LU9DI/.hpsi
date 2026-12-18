import random
import unittest

from hpsi.ngram_draft import NGramDraft, NGramDraftError


def make(**kw):
    return NGramDraft(enabled=True, **kw)


class TestNGramDraft(unittest.TestCase):
    def test_opt_in_required(self):
        with self.assertRaises(NGramDraftError):
            NGramDraft()
        with self.assertRaises(NGramDraftError):
            NGramDraft(enabled=False)

    def test_bad_config(self):
        for kw in (dict(min_n=0), dict(max_n=1, min_n=2),
                   dict(max_draft=0), dict(max_index_entries=0),
                   dict(min_n=True)):
            with self.assertRaises(NGramDraftError, msg=str(kw)):
                make(**kw)

    def test_basic_prompt_lookup(self):
        d = make(min_n=2, max_n=3, max_draft=4)
        d.extend([10, 11, 12, 13, 14, 99, 10, 11, 12])
        p = d.propose()
        self.assertEqual(p.tokens, (13, 14, 99, 10))
        self.assertEqual(p.matched_n, 3)
        self.assertEqual(p.source_pos, 0)

    def test_longest_match_wins(self):
        d = make(min_n=2, max_n=5, max_draft=3)
        # bigram (7,8) last followed by 1; trigram (6,7,8) followed by 2
        d.extend([6, 7, 8, 2, 7, 8, 1, 6, 7, 8])
        p = d.propose()
        self.assertEqual(p.matched_n, 3)
        self.assertEqual(p.tokens[0], 2)

    def test_most_recent_occurrence_preferred(self):
        d = make(min_n=2, max_n=2, max_draft=2)
        d.extend([1, 2, 30, 1, 2, 31, 1, 2])
        self.assertEqual(d.propose().tokens, (31, 1))

    def test_no_match_empty_proposal(self):
        d = make()
        d.extend([1, 2, 3, 4, 5])
        p = d.propose()
        self.assertEqual(p.tokens, ())
        self.assertEqual(p.matched_n, 0)
        self.assertEqual(p.source_pos, -1)

    def test_suffix_itself_not_used(self):
        # Unique sequence: only occurrence of suffix is itself.
        d = make(min_n=2, max_n=5)
        d.extend(list(range(50)))
        self.assertEqual(d.propose().tokens, ())

    def test_incremental_extend_matches_batch(self):
        seq = [random.Random(7).randrange(20) for _ in range(0)]
        rng = random.Random(7)
        seq = [rng.randrange(20) for _ in range(300)]
        a, b = make(), make()
        a.extend(seq)
        for i in range(0, len(seq), 17):
            b.extend(seq[i:i + 17])
        self.assertEqual(a.propose(), b.propose())
        self.assertEqual(a.stats()["index_entries"],
                         b.stats()["index_entries"])

    def test_k_bounds_and_cap(self):
        d = make(max_draft=4)
        d.extend([1, 2, 3, 1, 2])
        self.assertEqual(len(d.propose(2).tokens), 2)
        for bad in (0, 5, True, 1.5):
            with self.assertRaises(NGramDraftError):
                d.propose(bad)

    def test_invalid_tokens_no_mutation(self):
        d = make()
        d.extend([1, 2, 3, 1, 2])
        before = d.stats()
        for bad in ([4, -1], [True], ["x"], [1.0]):
            with self.assertRaises(NGramDraftError):
                d.extend(bad)
        after = d.stats()
        self.assertEqual(before["sequence_len"], after["sequence_len"])
        self.assertEqual(before["index_entries"], after["index_entries"])

    def test_index_cap_saturates_honestly(self):
        d = make(min_n=2, max_n=2, max_index_entries=10)
        d.extend(list(range(200)))
        st = d.stats()
        self.assertLessEqual(st["index_entries"], 10)
        self.assertTrue(st["saturated"])

    def test_acceptance_accounting(self):
        d = make(min_n=2, max_n=2, max_draft=4)
        d.extend([1, 2, 3, 4, 5, 1, 2])
        p = d.propose()
        self.assertEqual(len(p.tokens), 4)
        d.record_outcome(3)
        self.assertAlmostEqual(d.stats()["acceptance_rate"], 0.75)
        with self.assertRaises(NGramDraftError):
            d.record_outcome(2)  # exceeds proposed
        with self.assertRaises(NGramDraftError):
            d.record_outcome(-1)

    def test_reset(self):
        d = make()
        d.extend([1, 2, 3, 1, 2])
        d.propose()
        d.reset()
        st = d.stats()
        self.assertEqual(st["sequence_len"], 0)
        self.assertEqual(st["index_entries"], 0)
        self.assertEqual(d.propose().tokens, ())

    def test_fuzz_proposal_is_real_continuation(self):
        rng = random.Random(42)
        # Copy-heavy stream: chunks drawn from a small pool.
        pool = [[rng.randrange(500) for _ in range(rng.randrange(5, 20))]
                for _ in range(30)]
        seq = []
        for _ in range(200):
            seq.extend(rng.choice(pool))
        d = make()
        hits = 0
        for i in range(0, len(seq) - 10, 7):
            d.extend(seq[i:i + 7] if i else seq[:i + 7])
            p = d.propose()
            if p.tokens:
                hits += 1
                # Proposed tokens must literally follow source_pos+n.
                start = p.source_pos + p.matched_n
                self.assertEqual(
                    list(p.tokens),
                    d._seq[start:start + len(p.tokens)])
                self.assertLess(p.source_pos + p.matched_n,
                                d.stats()["sequence_len"])
        self.assertGreater(hits, 0)


if __name__ == "__main__":
    unittest.main()
