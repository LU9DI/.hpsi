import random
import unittest

from hpsi.bpe_encoder import BPEEncoder, BPEError


def make_encoder(merges=(), special=None, extra_pieces=()):
    vocab = {bytes([b]): b for b in range(256)}
    nxt = 256
    for a, b in merges:
        if a + b not in vocab:
            vocab[a + b] = nxt
            nxt += 1
    for piece in extra_pieces:
        if piece not in vocab:
            vocab[piece] = nxt
            nxt += 1
    return BPEEncoder(vocab, list(merges), special), vocab


class TestConstruction(unittest.TestCase):
    def test_missing_byte_rejected(self):
        vocab = {bytes([b]): b for b in range(255)}
        with self.assertRaises(BPEError):
            BPEEncoder(vocab, [])

    def test_duplicate_id_rejected(self):
        vocab = {bytes([b]): b for b in range(256)}
        vocab[b"ab"] = 0
        with self.assertRaises(BPEError):
            BPEEncoder(vocab, [])

    def test_bool_id_rejected(self):
        vocab = {bytes([b]): b for b in range(256)}
        vocab[b"\x00"] = True
        with self.assertRaises(BPEError):
            BPEEncoder(vocab, [])

    def test_merge_part_not_in_vocab_rejected(self):
        with self.assertRaises(BPEError):
            make_encoder(merges=[(b"ab", b"c")], extra_pieces=[b"abc"])

    def test_merge_result_not_in_vocab_rejected(self):
        vocab = {bytes([b]): b for b in range(256)}
        vocab[b"a"] = 97
        with self.assertRaises(BPEError):
            BPEEncoder(vocab, [(b"a", b"b")])  # b"ab" absent

    def test_duplicate_merge_rejected(self):
        with self.assertRaises(BPEError):
            make_encoder(merges=[(b"a", b"b"), (b"a", b"b")])

    def test_special_id_collision_rejected(self):
        with self.assertRaises(BPEError):
            make_encoder(special={"<eos>": 5})

    def test_empty_vocab_rejected(self):
        with self.assertRaises(BPEError):
            BPEEncoder({}, [])


class TestEncode(unittest.TestCase):
    def test_no_merges_is_bytes(self):
        enc, _ = make_encoder()
        self.assertEqual(enc.encode("abc"), [97, 98, 99])
        self.assertEqual(enc.encode(""), [])

    def test_utf8_roundtrip_bytes(self):
        enc, vocab = make_encoder(merges=[(b"a", b"b"), (b"ab", b"c")])
        inv = {i: p for p, i in vocab.items()}
        for text in ["olá, mundo!", "日本語テスト", "emoji 🚀🔥", "aabcab"]:
            ids = enc.encode(text)
            self.assertEqual(b"".join(inv[i] for i in ids), text.encode("utf-8"))

    def test_lowest_rank_first(self):
        # "abc": merge bc (rank 0) beats ab (rank 1) -> [a, bc]
        enc, vocab = make_encoder(merges=[(b"b", b"c"), (b"a", b"b")])
        self.assertEqual(enc.encode("abc"), [97, vocab[b"bc"]])

    def test_leftmost_on_tie(self):
        # "aaa" with merge aa: leftmost pair merges -> [aa, a]
        enc, vocab = make_encoder(merges=[(b"a", b"a")])
        self.assertEqual(enc.encode("aaa"), [vocab[b"aa"], 97])
        self.assertEqual(enc.encode("aaaa"), [vocab[b"aa"], vocab[b"aa"]])

    def test_chained_merges(self):
        enc, vocab = make_encoder(
            merges=[(b"h", b"e"), (b"he", b"l"), (b"hel", b"l"), (b"hell", b"o")]
        )
        self.assertEqual(enc.encode("hello"), [vocab[b"hello"]])

    def test_stats(self):
        enc, _ = make_encoder(merges=[(b"a", b"b")])
        ids, stats = enc.encode_with_stats("abab")
        self.assertEqual(len(ids), 2)
        self.assertEqual(stats.input_bytes, 4)
        self.assertEqual(stats.merges_applied, 2)
        self.assertEqual(stats.bytes_per_token, 2.0)

    def test_chunks_block_cross_boundary_merges(self):
        enc, vocab = make_encoder(merges=[(b"a", b"b")])
        self.assertEqual(enc.encode_chunks(["a", "b"]), [97, 98])
        self.assertEqual(enc.encode("ab"), [vocab[b"ab"]])

    def test_encode_bytes_and_type_errors(self):
        enc, _ = make_encoder()
        self.assertEqual(enc.encode_bytes(b"\x00\xff"), [0, 255])
        with self.assertRaises(BPEError):
            enc.encode_bytes("abc")  # type: ignore[arg-type]
        with self.assertRaises(BPEError):
            enc.encode(b"abc")  # type: ignore[arg-type]

    def test_matches_naive_reference_random(self):
        merges = [
            (b"a", b"b"), (b"b", b"c"), (b"ab", b"c"), (b"a", b"bc"),
            (b" ", b"a"), (b"c", b" "), (b"abc", b"abc"),
        ]
        # abcabc merge needs abc in vocab: provided via earlier merges.
        enc, vocab = make_encoder(merges=merges)
        rank = {p: i for i, p in enumerate(merges)}

        def naive(data: bytes):
            toks = [data[i:i + 1] for i in range(len(data))]
            while len(toks) > 1:
                pairs = [(rank.get((toks[i], toks[i + 1]), 10**9), i)
                         for i in range(len(toks) - 1)]
                best_rank, best_i = min(pairs)
                if best_rank == 10**9:
                    break
                toks[best_i:best_i + 2] = [toks[best_i] + toks[best_i + 1]]
            return [vocab[t] for t in toks]

        rng = random.Random(20261218)
        alphabet = b"abc "
        for _ in range(300):
            data = bytes(rng.choice(alphabet) for _ in range(rng.randrange(0, 40)))
            self.assertEqual(enc.encode_bytes(data), naive(data), data)


class TestSpecial(unittest.TestCase):
    def setUp(self):
        self.enc, self.vocab = make_encoder(
            merges=[(b"a", b"b")],
            special={"<|endoftext|>": 1000, "<|end|>": 1001},
        )

    def test_special_rejected_by_default(self):
        with self.assertRaises(BPEError):
            self.enc.encode("hi<|endoftext|>")

    def test_special_atomic_when_allowed(self):
        ids = self.enc.encode("ab<|endoftext|>ab", allow_special=True)
        self.assertEqual(ids, [self.vocab[b"ab"], 1000, self.vocab[b"ab"]])

    def test_longest_match_wins(self):
        # "<|endoftext|>" must not be split via any shorter special.
        ids = self.enc.encode("<|endoftext|>", allow_special=True)
        self.assertEqual(ids, [1000])
        ids = self.enc.encode("<|end|><|endoftext|>", allow_special=True)
        self.assertEqual(ids, [1001, 1000])

    def test_partial_special_is_plain_text(self):
        ids = self.enc.encode("<|endoftext", allow_special=True)
        self.assertNotIn(1000, ids)
        self.assertEqual(len(ids), len("<|endoftext"))

    def test_no_specials_configured(self):
        enc, _ = make_encoder()
        self.assertEqual(enc.encode("<|endoftext|>")[:1], [ord("<")])


if __name__ == "__main__":
    unittest.main()
