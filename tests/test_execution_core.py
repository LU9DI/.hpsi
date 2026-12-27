import hashlib, json, os, shutil, tempfile, unittest
import numpy as np
from hpsi.memory import execution_core as ec

CFG = dict(layers=3, hidden=64, block_rows=16, group=16, seed=5)

class ExecutionCoreTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        ec.write_dataset(self.dir, **CFG)
        self.x0 = ec.gen_input(4, CFG["hidden"], CFG["seed"])
    def tearDown(self): shutil.rmtree(self.dir)

    def test_stream_equals_baseline_bitwise_and_fp_within_1pct(self):
        ex = ec.StreamingExecutor(self.dir); y = ex.run(self.x0); ex.close()
        yb = ec.ResidentExecutor(self.dir).run(self.x0)
        self.assertTrue(np.array_equal(y, yb))
        ref = ec.fp_reference(ec.gen_fp(CFG["layers"], CFG["hidden"], CFG["seed"]), self.x0)
        rms = np.sqrt(np.mean((y - ref) ** 2)) / np.sqrt(np.mean(ref ** 2))
        self.assertLessEqual(rms, 0.01)

    def test_determinism_3_reps(self):
        hashes = []
        for _ in range(3):
            ex = ec.StreamingExecutor(self.dir)
            hashes.append(hashlib.sha256(ex.run(self.x0).tobytes()).hexdigest())
            ex.close()
        self.assertEqual(len(set(hashes)), 1)

    def test_corruption_fail_closed(self):
        p = os.path.join(self.dir, "payload.bin")
        data = bytearray(open(p, "rb").read()); data[100] ^= 0xFF
        open(p, "wb").write(data)
        ex = ec.StreamingExecutor(self.dir)
        with self.assertRaises(ValueError): ex.run(self.x0)
        ex.close()
        with self.assertRaises(ValueError): ec.ResidentExecutor(self.dir)

    def test_truncation_and_missing_block_fail_closed(self):
        p = os.path.join(self.dir, "payload.bin")
        data = open(p, "rb").read(); open(p, "wb").write(data[:-10])
        with self.assertRaises(ValueError): ec.StreamingExecutor(self.dir)
        open(p, "wb").write(data)
        m = json.load(open(os.path.join(self.dir, "manifest.json")))
        m["blocks"] = m["blocks"][:-1]
        json.dump(m, open(os.path.join(self.dir, "manifest.json"), "w"))
        with self.assertRaises(ValueError): ec.StreamingExecutor(self.dir)

    def test_reordered_or_duplicated_block_fail_closed(self):
        mp = os.path.join(self.dir, "manifest.json")
        m = json.load(open(mp))
        m["blocks"][1], m["blocks"][2] = m["blocks"][2], m["blocks"][1]
        json.dump(m, open(mp, "w"))
        with self.assertRaises(ValueError): ec.StreamingExecutor(self.dir)
        ec.write_dataset(self.dir, **CFG)
        m = json.load(open(mp)); m["blocks"][1] = dict(m["blocks"][0])
        json.dump(m, open(mp, "w"))
        with self.assertRaises(ValueError): ec.StreamingExecutor(self.dir)

    def test_single_layer_cycles_deterministic(self):
        hashes = []
        for _ in range(10):
            ex = ec.StreamingExecutor(self.dir)
            hashes.append(hashlib.sha256(ex.run(self.x0, [1]).tobytes()).hexdigest())
            ex.close()
        self.assertEqual(len(set(hashes)), 1)

if __name__ == "__main__":
    unittest.main()
