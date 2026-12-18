"""Local tests for the night-21 constrained-decoding slice (stdlib only)."""

import math
import unittest

from hpsi.constrained_decoding import (
    ConstrainedDecodingError,
    TileMask,
    allowed_token_ids_for_json,
    build_json_tile_mask,
    classify_json_prefix,
)


class TileMaskTests(unittest.TestCase):
    def test_partition_dedupe_and_skip_plan(self):
        mask = TileMask.from_allowed_ids([9, 1, 1, 4, 17], vocab_size=20, tile_size=8)
        self.assertEqual(mask.num_tiles, 3)
        self.assertEqual(mask.allowed_count, 4)
        self.assertEqual(mask.tiles, ((1, 4), (1,), (1,)))
        self.assertEqual(mask.touched_tile_count, 3)
        self.assertEqual(mask.skipped_tile_count, 0)
        self.assertEqual(mask.dense_mask_materialized, 0)
        self.assertEqual(mask.allowed_ids_in_tile(2), (17,))

    def test_untouched_tiles_are_skipped_in_plan(self):
        mask = TileMask.from_allowed_ids([2, 30], vocab_size=64, tile_size=16)
        plan = list(mask.iter_tile_plan())
        self.assertEqual([p[0] for p in plan], [0, 1])
        self.assertEqual(mask.skipped_tile_count, 2)
        self.assertEqual(mask.stored_offset_count, 2)

    def test_last_tile_narrower(self):
        mask = TileMask.from_allowed_ids([19], vocab_size=20, tile_size=8)
        self.assertEqual(mask.tile_range(2), (16, 20))
        out = mask.apply_to_logits_tile([1.0, 2.0, 3.0, 4.0], 2)
        self.assertEqual(out[:3], [-math.inf] * 3)
        self.assertEqual(out[3], 4.0)

    def test_apply_masks_without_mutating_input(self):
        mask = TileMask.from_allowed_ids([0, 2], vocab_size=4, tile_size=4)
        logits = [0.5, 9.0, -1.0, 3.0]
        out = mask.apply_to_logits_tile(logits, 0)
        self.assertEqual(out, [0.5, -math.inf, -1.0, -math.inf])
        self.assertEqual(logits, [0.5, 9.0, -1.0, 3.0])

    def test_is_allowed(self):
        mask = TileMask.from_allowed_ids([5, 6, 40], vocab_size=64, tile_size=16)
        self.assertTrue(mask.is_allowed(6))
        self.assertTrue(mask.is_allowed(40))
        self.assertFalse(mask.is_allowed(7))
        with self.assertRaises(ConstrainedDecodingError):
            mask.is_allowed(64)

    def test_intersect_and_union(self):
        a = TileMask.from_allowed_ids([1, 2, 20], vocab_size=32, tile_size=16)
        b = TileMask.from_allowed_ids([2, 3, 20], vocab_size=32, tile_size=16)
        self.assertEqual(a.intersect(b).allowed_count, 2)
        self.assertEqual(a.union(b).allowed_count, 4)
        self.assertTrue(a.intersect(b).is_allowed(20))
        self.assertFalse(a.intersect(b).is_allowed(1))

    def test_fail_closed_geometry_and_ids(self):
        with self.assertRaises(ConstrainedDecodingError):
            TileMask.from_allowed_ids([8], vocab_size=8, tile_size=4)
        with self.assertRaises(ConstrainedDecodingError):
            TileMask.from_allowed_ids([-1], vocab_size=8, tile_size=4)
        with self.assertRaises(ConstrainedDecodingError):
            TileMask.from_allowed_ids([True], vocab_size=8, tile_size=4)
        with self.assertRaises(ConstrainedDecodingError):
            TileMask.from_allowed_ids([1], vocab_size=0, tile_size=4)
        with self.assertRaises(ConstrainedDecodingError):
            TileMask.from_allowed_ids([1], vocab_size=8, tile_size=0)

    def test_fail_closed_intersect_mismatch_and_empty(self):
        a = TileMask.from_allowed_ids([1], vocab_size=32, tile_size=16)
        b = TileMask.from_allowed_ids([1], vocab_size=32, tile_size=8)
        with self.assertRaises(ConstrainedDecodingError):
            a.intersect(b)
        empty = TileMask.from_allowed_ids([], vocab_size=32, tile_size=16)
        with self.assertRaises(ConstrainedDecodingError):
            empty.require_nonempty()

    def test_fail_closed_logits(self):
        mask = TileMask.from_allowed_ids([0], vocab_size=4, tile_size=4)
        with self.assertRaises(ConstrainedDecodingError):
            mask.apply_to_logits_tile([1.0, 2.0], 0)  # wrong width
        with self.assertRaises(ConstrainedDecodingError):
            mask.apply_to_logits_tile([1.0, float("nan"), 0.0, 0.0], 0)
        with self.assertRaises(ConstrainedDecodingError):
            mask.apply_to_logits_tile([1.0, "x", 0.0, 0.0], 0)


class JsonPrefixTests(unittest.TestCase):
    def assertState(self, text, valid, complete):
        state = classify_json_prefix(text)
        self.assertEqual((state.valid_prefix, state.complete), (valid, complete), text)

    def test_complete_values(self):
        for text in ['{}', '{"a": [1, -2.5e+10, true, null, "x\\u00e9"]}',
                     '[]', '"hi"', '0', '-0.5E-2', 'true', 'false', 'null',
                     '  {"a":1}  ']:
            self.assertState(text, True, True)

    def test_incomplete_prefixes(self):
        for text in ['', ' ', '{', '{"a"', '{"a":', '{"a": [1,', '[1,2',
                     '"abc', '"a\\', '"a\\u00', 'tru', 'nul', '-', '1.', '1e',
                     '1e+', '{"a":1,']:
            self.assertState(text, True, False)

    def test_invalid(self):
        for text in ['x', '{]', '{"a" 1}', '{"a":}', '[1,]', '01', '1.e5',
                     'truex', '{} {}', '"a\\q"', '"a\x01b"', '+1', '.5',
                     '[1 2]', '{"a":1 "b":2}', 'nulL', '--1', '1e+x']:
            self.assertState(text, False, False)

    def test_number_can_still_grow_when_complete(self):
        # "12" is complete, but appending a digit stays a valid prefix.
        self.assertState('12', True, True)
        self.assertState('123', True, True)


class JsonMaskTests(unittest.TestCase):
    VOCAB = ['{', '}', '"a"', ':', '1', ',', ' ', 'x', '"', 'true', '']

    def test_allowed_from_empty(self):
        allowed = allowed_token_ids_for_json('', self.VOCAB)
        # {, "a", 1, space, ", true may start a value; }, :, ,, x, '' may not.
        self.assertEqual(allowed, (0, 2, 4, 6, 8, 9))

    def test_allowed_inside_object(self):
        allowed = allowed_token_ids_for_json('{"a"', self.VOCAB)
        self.assertEqual(allowed, (3, 6))  # ':' or whitespace

    def test_eos_only_when_complete(self):
        vocab = [' ', 'x', '<eos>']
        self.assertEqual(
            allowed_token_ids_for_json('{"a":1}', vocab, eos_id=2), (0, 2))
        self.assertEqual(
            allowed_token_ids_for_json('{"a":', vocab, eos_id=2), (0,))

    def test_build_mask_tiles_and_skip(self):
        mask = build_json_tile_mask('{"a"', self.VOCAB, tile_size=4)
        self.assertEqual(mask.allowed_count, 2)
        self.assertTrue(mask.is_allowed(3))
        self.assertTrue(mask.is_allowed(6))
        self.assertEqual(mask.dense_mask_materialized, 0)

    def test_fail_closed_invalid_current_and_dead_end(self):
        with self.assertRaises(ConstrainedDecodingError):
            allowed_token_ids_for_json('{]', self.VOCAB)
        with self.assertRaises(ConstrainedDecodingError):
            build_json_tile_mask('{"a"', ['x', 'y'], tile_size=2)
        with self.assertRaises(ConstrainedDecodingError):
            build_json_tile_mask('', [], tile_size=2)
        with self.assertRaises(ConstrainedDecodingError):
            allowed_token_ids_for_json('', self.VOCAB, eos_id=99)

    def test_end_to_end_greedy_json_stays_valid(self):
        # Simulate constrained greedy steps over a tiny synthetic vocab:
        # at each step pick the highest-logit allowed token; the result
        # must remain a valid prefix and finish as complete JSON.
        vocab = ['{', '}', '"k"', ':', '[', ']', '1', ',', 'true', '<eos>']
        # Scripted preference order per step (ids), highest first.
        preferences = [[0], [2], [3], [4], [6], [7], [8], [5], [1], [9]]
        text = ''
        for step, preferred in enumerate(preferences):
            mask = build_json_tile_mask(text, vocab, tile_size=4, eos_id=9)
            chosen = next(i for i in preferred if mask.is_allowed(i))
            if chosen == 9:
                break
            text += vocab[chosen]
            self.assertTrue(classify_json_prefix(text).valid_prefix, text)
        self.assertEqual(text, '{"k":[1,true]}')
        self.assertTrue(classify_json_prefix(text).complete)


if __name__ == '__main__':
    unittest.main()
