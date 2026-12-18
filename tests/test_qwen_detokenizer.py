import random
import unittest

from hpsi.qwen_detokenizer import IncrementalDetokenizer


def pieces_for(text_chunks):
    return {i: c.encode("utf-8") for i, c in enumerate(text_chunks)}


class TestOptInAndValidation(unittest.TestCase):
    def test_opt_in_required(self):
        with self.assertRaises(ValueError):
            IncrementalDetokenizer({0: b"a"})
        with self.assertRaises(ValueError):
            IncrementalDetokenizer({0: b"a"}, enabled=1)

    def test_bad_construction(self):
        for kwargs in ({"stop_strings": ("",)},
                       {"stop_strings": ("x", "x")},
                       {"stop_strings": ("x" * 257,)},
                       {"stop_strings": tuple(str(i) for i in range(33))}):
            with self.assertRaises(ValueError):
                IncrementalDetokenizer({0: b"a"}, enabled=True, **kwargs)
        with self.assertRaises(ValueError):
            IncrementalDetokenizer({}, enabled=True)

    def test_bad_feed_is_fail_closed_no_mutation(self):
        d = IncrementalDetokenizer({0: b"ab", 1: "é".encode()[:1],
                                    2: "é".encode()[1:], 3: b"",
                                    4: "not-bytes"},
                                   stop_strings=("STOP",), enabled=True)
        self.assertEqual(d.feed(0), "ab")
        for bad in (-1, True, "0", 99, 3, 4):
            with self.assertRaises(ValueError):
                d.feed(bad)
            self.assertEqual((d.tokens_fed, d.chars_emitted), (1, 2))
        # Stream still usable and exact after rejected feeds.
        self.assertEqual(d.feed(1), "")
        self.assertEqual(d.feed(2), "é")
        self.assertEqual(d.flush(), "")


class TestUtf8Splitting(unittest.TestCase):
    def test_multibyte_split_across_tokens(self):
        raw = "aé€😀b".encode("utf-8")  # 1+2+3+4+1 bytes
        pieces = {i: raw[i:i + 1] for i in range(len(raw))}
        d = IncrementalDetokenizer(pieces, enabled=True)
        out = "".join(d.feed(i) for i in range(len(raw)))
        out += d.flush()
        self.assertEqual(out, "aé€😀b")
        self.assertNotIn("�", out)
        self.assertLessEqual(d.peak_pending_bytes, 3)

    def test_invalid_utf8_raises_without_mutation(self):
        d = IncrementalDetokenizer({0: b"ok", 1: b"\xff", 2: b"!"},
                                   enabled=True)
        self.assertEqual(d.feed(0), "ok")
        with self.assertRaises(ValueError):
            d.feed(1)
        self.assertEqual(d.feed(2), "!")
        self.assertEqual(d.flush(), "")

    def test_flush_mid_character_raises_then_recovers(self):
        e = "é".encode()
        d = IncrementalDetokenizer({0: e[:1], 1: e[1:]}, enabled=True)
        self.assertEqual(d.feed(0), "")
        with self.assertRaises(ValueError):
            d.flush()
        self.assertEqual(d.feed(1), "é")  # flush failure did not close it
        self.assertEqual(d.flush(), "")
        self.assertEqual(d.flush(), "")
        with self.assertRaises(RuntimeError):
            d.feed(1)


class TestStopStrings(unittest.TestCase):
    def test_stop_spanning_tokens_never_leaks(self):
        chunks = ["hello ST", "OP", " world"]
        d = IncrementalDetokenizer(pieces_for(chunks),
                                   stop_strings=("STOP",), enabled=True)
        self.assertEqual(d.feed(0), "hello ")   # "ST" held back
        self.assertEqual(d.holdback_chars, 2)
        self.assertEqual(d.feed(1), "")          # stop completes, truncated
        self.assertTrue(d.stopped)
        self.assertEqual(d.flush(), "")
        with self.assertRaises(RuntimeError):
            d.feed(2)

    def test_held_prefix_that_diverges_is_emitted(self):
        chunks = ["a ST", "X b"]
        d = IncrementalDetokenizer(pieces_for(chunks),
                                   stop_strings=("STOP",), enabled=True)
        self.assertEqual(d.feed(0), "a ")
        self.assertEqual(d.feed(1), "STX b")
        self.assertFalse(d.stopped)

    def test_flush_emits_uncompleted_stop_prefix(self):
        d = IncrementalDetokenizer(pieces_for(["end ST"]),
                                   stop_strings=("STOP",), enabled=True)
        self.assertEqual(d.feed(0), "end ")
        self.assertEqual(d.flush(), "ST")

    def test_earliest_stop_wins_and_feed_many_stops_consuming(self):
        chunks = ["abENDcd", "STOP", "more"]
        d = IncrementalDetokenizer(pieces_for(chunks),
                                   stop_strings=("STOP", "END"),
                                   enabled=True)
        self.assertEqual(d.feed_many([0, 1, 2]), "ab")
        self.assertTrue(d.stopped)
        self.assertEqual(d.tokens_fed, 1)

    def test_overlapping_partial_prefixes(self):
        # "aaa" is a proper prefix of "aaab": hold all of it; next "a"
        # keeps suffix "aaa" held (emits one "a"); then "b" completes stop.
        d = IncrementalDetokenizer(pieces_for(["aaa", "a", "b"]),
                                   stop_strings=("aaab",), enabled=True)
        self.assertEqual(d.feed(0), "")
        self.assertEqual(d.feed(1), "a")
        self.assertEqual(d.feed(2), "")
        self.assertTrue(d.stopped)

    def test_holdback_bounded_by_longest_stop(self):
        stop = "0123456789"
        d = IncrementalDetokenizer({0: stop[:9].encode(), 1: b"x"},
                                   stop_strings=(stop,), enabled=True)
        for _ in range(50):
            d.feed(0)
            self.assertLessEqual(d.holdback_chars, 9)
            d.feed(1)  # diverge, flushes holdback
        self.assertLessEqual(d.peak_holdback_chars, d.max_holdback_chars)


class TestOracleEquivalence(unittest.TestCase):
    def test_random_streams_match_full_decode_oracle(self):
        rng = random.Random(20261218)
        alphabet = "abc é€😀\nSTOP"
        stops = ("STOP", "\n\n")
        for trial in range(200):
            text = "".join(rng.choice(alphabet)
                           for _ in range(rng.randrange(0, 120)))
            raw = text.encode("utf-8")
            if not raw:
                continue
            # Random byte-level tokenisation (splits characters freely).
            cuts = sorted(rng.sample(range(1, len(raw)),
                                     min(len(raw) - 1, rng.randrange(0, 30)))
                          ) if len(raw) > 1 else []
            bounds = [0, *cuts, len(raw)]
            pieces = {i: raw[bounds[i]:bounds[i + 1]]
                      for i in range(len(bounds) - 1)}
            d = IncrementalDetokenizer(pieces, stop_strings=stops,
                                       enabled=True)
            out = d.feed_many(range(len(pieces)))
            if not d.stopped:
                out += d.flush()
            # Oracle: truncate full text at earliest stop occurrence.
            cut = min([text.find(s) for s in stops if s in text],
                      default=len(text))
            self.assertEqual(out, text[:cut], f"trial {trial}")
            self.assertLessEqual(d.peak_holdback_chars, 3)
            self.assertLessEqual(d.peak_pending_bytes, 3)

    def test_reset_reuses(self):
        d = IncrementalDetokenizer(pieces_for(["hi STOP", "yo"]),
                                   stop_strings=("STOP",), enabled=True)
        self.assertEqual(d.feed(0), "hi ")
        self.assertTrue(d.stopped)
        d.reset()
        self.assertFalse(d.stopped)
        self.assertEqual(d.feed(1), "yo")
        self.assertEqual(d.flush(), "")


if __name__ == "__main__":
    unittest.main()
