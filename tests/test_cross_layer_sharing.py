import itertools, math, random, unittest
from hpsi.cross_layer_sharing import CrossLayerSharingPlanner, SharingError

P = CrossLayerSharingPlanner(enabled=True)

def layers(summaries, bytes_=100, sig="qwen-block"):
    return [{"layer_id": f"L{i}", "stored_bytes": bytes_,
             "signature": sig, "summary": list(s)}
            for i, s in enumerate(summaries)]

def brute(lys, budget, adapter):
    n, best = len(lys), None
    for cuts in itertools.chain.from_iterable(
            itertools.combinations(range(1, n), r) for r in range(n)):
        bounds = (0,) + cuts + (n,)
        stored = dist = 0.0
        ok = True
        for i, j in zip(bounds, bounds[1:]):
            if len({lys[k]["signature"] for k in range(i, j)}) > 1 or \
               len({lys[k]["stored_bytes"] for k in range(i, j)}) > 1:
                ok = False; break
            dist += min(sum(sum((a-b)**2 for a, b in
                        zip(lys[k]["summary"], lys[r]["summary"]))
                        for k in range(i, j)) for r in range(i, j))
            stored += lys[i]["stored_bytes"] + adapter * (j - i - 1)
        if ok and stored <= budget:
            key = (dist, stored, len(bounds) - 1)
            if best is None or key < best:
                best = key
    return best

class TestSharing(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = random.Random(82)
        for trial in range(30):
            n = rng.randint(1, 9)
            lys = layers([[rng.uniform(-2, 2) for _ in range(3)]
                          for _ in range(n)], bytes_=rng.choice([50, 100]))
            adapter = rng.choice([0, 5, 40])
            for budget in (60, 150, 300, 10_000):
                want = brute(lys, budget, adapter)
                if want is None:
                    with self.assertRaises(SharingError):
                        P.plan(lys, budget, adapter)
                else:
                    e = P.plan(lys, budget, adapter)
                    self.assertAlmostEqual(e["distortion"], want[0])
                    self.assertEqual(e["stored_bytes"], want[1])
                    self.assertEqual(e["group_count"], want[2])
                    self.assertEqual(e["downloaded_bytes"], 0)
                    self.assertTrue(e["shadow"])

    def test_ample_budget_no_sharing_zero_distortion(self):
        e = P.plan(layers([[0.0], [10.0], [20.0]]), 300)
        self.assertEqual((e["group_count"], e["distortion"], e["saved_bytes"]),
                         (3, 0.0, 0))

    def test_forced_single_group_medoid(self):
        e = P.plan(layers([[0.0], [1.0], [10.0]]), 100)
        self.assertEqual(e["group_count"], 1)
        self.assertEqual(e["groups"][0]["representative_id"], "L1")
        self.assertAlmostEqual(e["distortion"], 1 + 0 + 81)
        self.assertEqual(e["saved_bytes"], 200)

    def test_adapter_accounting_and_useless_sharing(self):
        lys = layers([[0.0], [0.1], [5.0], [5.1]])
        e = P.plan(lys, 230, adapter_bytes_per_shared_layer=10)
        self.assertEqual(e["stored_bytes"], 220)  # 2 groups x (100+10)
        self.assertEqual(e["group_count"], 2)
        # adapter >= layer bytes: sharing never saves -> budget forces error
        with self.assertRaises(SharingError):
            P.plan(lys, 399, adapter_bytes_per_shared_layer=100)

    def test_signature_barrier(self):
        lys = layers([[0.0], [0.0], [0.0], [0.0]])
        lys[2]["signature"] = lys[3]["signature"] = "other-block"
        e = P.plan(lys, 200)
        self.assertEqual(e["group_count"], 2)
        with self.assertRaises(SharingError):
            P.plan(lys, 199)

    def test_frontier_monotone(self):
        rng = random.Random(7)
        lys = layers([[rng.gauss(i / 4, 0.1)] for i in range(16)])
        f = P.plan(lys, 1600)["frontier"]
        self.assertEqual([x["groups"] for x in f], list(range(1, 17)))
        for a, b in zip(f, f[1:]):
            self.assertLessEqual(b["distortion"], a["distortion"] + 1e-9)
            self.assertGreater(b["stored_bytes"], a["stored_bytes"])

    def test_verify_entry_and_tamper(self):
        lys = layers([[0.0], [0.2], [9.0]])
        e = P.plan(lys, 200)
        self.assertTrue(P.verify_entry(e, lys, 200))
        for mutate in (lambda x: x.update(downloaded_bytes=1),
                       lambda x: x.update(shadow=False),
                       lambda x: x.update(stored_bytes=1),
                       lambda x: x["groups"][0].update(distortion=0.0)):
            import copy; bad = copy.deepcopy(e); mutate(bad)
            with self.assertRaises(SharingError):
                P.verify_entry(bad, lys, 200)

    def test_negatives(self):
        lys = layers([[0.0], [1.0]])
        with self.assertRaises(SharingError):
            CrossLayerSharingPlanner(enabled=1)
        with self.assertRaises(SharingError):
            CrossLayerSharingPlanner().plan(lys, 200)
        bad_inputs = [
            ([], 200, 0), (lys, 0, 0), (lys, True, 0), (lys, 200, -1),
            (lys, 200, 1.5), ("nope", 200, 0),
            (layers([[0.0]] * 129), 10**9, 0),
        ]
        for a in bad_inputs:
            with self.assertRaises(SharingError):
                P.plan(*a)
        variants = []
        v = layers([[0.0], [1.0]]); v[1]["layer_id"] = "L0"; variants.append(v)
        v = layers([[0.0], [1.0]]); v[0]["extra"] = 1; variants.append(v)
        v = layers([[0.0], [1.0]]); del v[0]["summary"]; variants.append(v)
        v = layers([[0.0], [1.0]]); v[0]["stored_bytes"] = True; variants.append(v)
        v = layers([[0.0], [1.0, 2.0]]); variants.append(v)
        v = layers([[math.nan], [1.0]]); variants.append(v)
        v = layers([[math.inf], [1.0]]); variants.append(v)
        v = layers([[True], [1.0]]); variants.append(v)
        v = layers([[], [1.0]]); variants.append(v)
        v = layers([[0.0] * 65, [1.0] * 65]); variants.append(v)
        v = layers([[0.0], [1.0]]); v[0]["signature"] = ""; variants.append(v)
        for v in variants:
            with self.assertRaises(SharingError):
                P.plan(v, 10_000)

if __name__ == "__main__":
    unittest.main()
