import copy
import unittest

from hpsi.speculative_tree import (
    SpeculativeTreeError,
    balanced_node_count,
    build_tree_plan,
    compare_tree_vs_chain,
    expected_emitted,
    validate_entry,
    verify_greedy,
)

# root 10; children 11,12; 11->{13,14}; 12->{15}; 13->{16}
TOKENS = [10, 11, 12, 13, 14, 15, 16]
PARENTS = [-1, 0, 0, 1, 1, 2, 3]


def plan(**kw):
    return build_tree_plan(TOKENS, PARENTS, prefix_len=100, enabled=True, **kw)


class TestPlan(unittest.TestCase):
    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(SpeculativeTreeError):
                build_tree_plan(TOKENS, PARENTS, enabled=bad)

    def test_depths_positions_children(self):
        p = plan()
        self.assertEqual(p.depths, (0, 1, 1, 2, 2, 2, 3))
        self.assertEqual(p.position_ids, (100, 101, 101, 102, 102, 102, 103))
        self.assertEqual(p.children, ((1, 2), (3, 4), (5,), (6,), (), (), ()))
        self.assertEqual(p.max_depth, 3)
        self.assertEqual(p.prefix_allowed_per_row, 100)
        self.assertTrue(p.shadow)
        self.assertEqual(p.downloaded_bytes, 0)

    def test_mask_is_ancestors_incl_self_only(self):
        p = plan()
        for i in range(len(TOKENS)):
            expected = set()
            j = i
            while j != -1:
                expected.add(j)
                j = PARENTS[j]
            got = {j for j in range(len(TOKENS)) if p.mask_bitmasks[i] >> j & 1}
            self.assertEqual(got, expected)
        # node 6 (token 16) must not see sibling branch nodes 2,4,5
        for j in (2, 4, 5):
            self.assertEqual(p.mask_bitmasks[6] >> j & 1, 0)

    def test_mask_bytes(self):
        p = plan()
        self.assertEqual(p.mask_bytes_bitpacked, 7 * 1)
        self.assertEqual(p.mask_bytes_dense_bool, 49)

    def test_checksum_deterministic_and_sensitive(self):
        self.assertEqual(plan().checksum, plan().checksum)
        other = build_tree_plan([10, 11, 12, 13, 14, 15, 17], PARENTS,
                                prefix_len=100, enabled=True)
        self.assertNotEqual(plan().checksum, other.checksum)

    def test_validation_fail_closed(self):
        bad_cases = [
            ([], []),
            (TOKENS, PARENTS[:-1]),
            (TOKENS, [0, 0, 0, 1, 1, 2, 3]),          # root parent != -1
            (TOKENS, [-1, 0, 0, 1, 1, 2, 6]),         # self-parent
            (TOKENS, [-1, 2, 0, 1, 1, 2, 3]),         # parent after child
            ([10, 11, 11], [-1, 0, 0]),               # duplicate siblings
            ([10, True], [-1, 0]),                    # bool token
            ([10, -1], [-1, 0]),                      # negative token
            ([10, 2**31], [-1, 0]),                   # token too large
            ("abc", [-1, 0, 0]),
            (TOKENS, [-1, 0, 0, 1, 1, 2, True]),      # bool parent
        ]
        for tokens, parents in bad_cases:
            with self.assertRaises(SpeculativeTreeError, msg=str((tokens, parents))):
                build_tree_plan(tokens, parents, enabled=True)
        with self.assertRaises(SpeculativeTreeError):
            build_tree_plan(TOKENS, PARENTS, prefix_len=-1, enabled=True)
        with self.assertRaises(SpeculativeTreeError):
            build_tree_plan(TOKENS, PARENTS, prefix_len=True, enabled=True)

    def test_bounds(self):
        chain_tokens = list(range(40))
        chain_parents = [-1] + list(range(39))
        with self.assertRaises(SpeculativeTreeError):  # depth 39 > 32
            build_tree_plan(chain_tokens, chain_parents, enabled=True)
        wide_tokens = [0] + list(range(1, 18))
        wide_parents = [-1] + [0] * 17
        with self.assertRaises(SpeculativeTreeError):  # branching 17 > 16
            build_tree_plan(wide_tokens, wide_parents, enabled=True)
        with self.assertRaises(SpeculativeTreeError):  # > 512 nodes
            build_tree_plan(list(range(513)), [-1] + [0] * 512, enabled=True)

    def test_entry_roundtrip_and_tamper(self):
        entry = plan().to_dict()
        self.assertEqual(validate_entry(copy.deepcopy(entry), enabled=True), plan())
        for mutate in (
            lambda e: e.update(shadow=False),
            lambda e: e.update(downloaded_bytes=1),
            lambda e: e.update(checksum="0" * 64),
            lambda e: e["mask_bitmasks"].__setitem__(6, 0),
            lambda e: e.update(kind="other"),
            lambda e: e.pop("tokens"),
        ):
            bad = copy.deepcopy(entry)
            mutate(bad)
            with self.assertRaises(SpeculativeTreeError):
                validate_entry(bad, enabled=True)
        with self.assertRaises(SpeculativeTreeError):
            validate_entry(entry, enabled=1)


class TestVerify(unittest.TestCase):
    def test_accept_path_then_bonus(self):
        # after root target says 11, after 11 says 13, after 13 says 99
        target = [11, 13, 15, 99, 0, 0, 0]
        v = verify_greedy(plan(), target, enabled=True)
        self.assertEqual(v.accepted_node_ids, (1, 3))
        self.assertEqual(v.accepted_tokens, (11, 13))
        self.assertEqual(v.bonus_token, 99)
        self.assertEqual(v.emitted_tokens, (11, 13, 99))
        self.assertEqual(v.retained_node_ids, (0, 1, 3))
        self.assertEqual(v.discarded_node_count, 4)
        self.assertEqual(v.verifier_node_count, 7)

    def test_immediate_reject_emits_bonus_only(self):
        v = verify_greedy(plan(), [77] * 7, enabled=True)
        self.assertEqual(v.accepted_tokens, ())
        self.assertEqual(v.emitted_tokens, (77,))
        self.assertEqual(v.retained_node_ids, (0,))
        self.assertEqual(v.discarded_node_count, 6)

    def test_leaf_accept_then_bonus_from_leaf(self):
        target = [11, 13, 0, 16, 0, 0, 42]
        v = verify_greedy(plan(), target, enabled=True)
        self.assertEqual(v.accepted_tokens, (11, 13, 16))
        self.assertEqual(v.emitted_tokens, (11, 13, 16, 42))
        self.assertEqual(v.stopped_at_node, 6)

    def test_other_branch_never_taken(self):
        # target after root picks 12-branch; 11-branch argmaxes are ignored
        target = [12, 13, 15, 16, 0, 55, 0]
        v = verify_greedy(plan(), target, enabled=True)
        self.assertEqual(v.emitted_tokens, (12, 15, 55))

    def test_verify_fail_closed(self):
        p = plan()
        with self.assertRaises(SpeculativeTreeError):
            verify_greedy(p, [11] * 7, enabled=False)
        with self.assertRaises(SpeculativeTreeError):
            verify_greedy(p, [11] * 6, enabled=True)
        with self.assertRaises(SpeculativeTreeError):
            verify_greedy(p, [11, True, 0, 0, 0, 0, 0], enabled=True)
        with self.assertRaises(SpeculativeTreeError):
            verify_greedy({"not": "a plan"}, [11] * 7, enabled=True)
        import dataclasses
        forged = dataclasses.replace(p, checksum="0" * 64)
        with self.assertRaises(SpeculativeTreeError):
            verify_greedy(forged, [11] * 7, enabled=True)


class TestPlanner(unittest.TestCase):
    def test_balanced_counts(self):
        self.assertEqual(balanced_node_count(3, 4), 121)
        self.assertEqual(balanced_node_count(1, 120), 121)
        self.assertEqual(balanced_node_count(2, 0), 1)

    def test_expected_emitted(self):
        self.assertAlmostEqual(expected_emitted(0, 0.5), 1.0)
        self.assertAlmostEqual(expected_emitted(2, 0.5), 1.75)
        self.assertAlmostEqual(expected_emitted(3, 1.0), 4.0)
        with self.assertRaises(SpeculativeTreeError):
            expected_emitted(2, 1.5)
        with self.assertRaises(SpeculativeTreeError):
            expected_emitted(2, float("nan"))

    def test_crossover_both_directions(self):
        low = compare_tree_vs_chain(121, 3, 0.5, 0.8, enabled=True)
        self.assertEqual(low["winner"], "tree")
        self.assertEqual((low["tree_depth"], low["tree_nodes"]), (4, 121))
        self.assertAlmostEqual(low["tree_expected_emitted"], 3.3616, places=4)
        self.assertAlmostEqual(low["chain_expected_emitted"], 2.0, places=6)
        high = compare_tree_vs_chain(121, 3, 0.95, 0.99, enabled=True)
        self.assertEqual(high["winner"], "chain")
        self.assertGreater(high["chain_expected_emitted"], 19.0)
        self.assertAlmostEqual(high["tree_expected_emitted"], 4.9010, places=4)

    def test_planner_validation(self):
        with self.assertRaises(SpeculativeTreeError):  # coverage < top1
            compare_tree_vs_chain(121, 3, 0.9, 0.8, enabled=True)
        with self.assertRaises(SpeculativeTreeError):  # b=1 coverage != top1
            compare_tree_vs_chain(121, 1, 0.5, 0.8, enabled=True)
        with self.assertRaises(SpeculativeTreeError):
            compare_tree_vs_chain(121, 3, 0.5, 0.8, enabled=1)
        with self.assertRaises(SpeculativeTreeError):
            compare_tree_vs_chain(1, 3, 0.5, 0.8, enabled=True)

    def test_mask_overhead_declared(self):
        r = compare_tree_vs_chain(121, 3, 0.5, 0.8, enabled=True)
        self.assertEqual(r["tree_mask_bytes_bitpacked"], 121 * 16)
        self.assertEqual(r["tree_mask_bytes_dense_bool"], 121 * 121)
        self.assertEqual(r["chain_explicit_mask_bytes"], 0)
        self.assertEqual(r["downloaded_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
