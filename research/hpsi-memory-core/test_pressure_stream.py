import os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(__file__))
from pressure_stream import Streamer, gen_dataset

class PressureStreamTest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory(); self.path = os.path.join(self.td.name, "l.bin")
        self.hashes = gen_dataset(self.path, layers=2, blocks=4, size=65536)
    def tearDown(self): self.td.cleanup()
    def test_hash_identical_and_resident_bounded(self):
        st = Streamer(self.path, self.hashes, size=65536)
        h_seq, lat = st.run_pass("seq", layers=2, blocks=4)
        self.assertEqual(st.peak_in_use, 1); self.assertEqual(len(lat), 2)
        st.peak_in_use = 0
        h_dbl, _ = st.run_pass("double", layers=2, blocks=4)
        self.assertEqual(h_seq, h_dbl); self.assertEqual(st.peak_in_use, 2)
        self.assertEqual(st.in_use, 0)  # buffers released after pass
        st.close()
    def test_integrity_fail_closed(self):
        bad = list(self.hashes); bad[3] = "0" * 64
        st = Streamer(self.path, bad, size=65536)
        with self.assertRaises(ValueError): st.run_pass("seq", layers=2, blocks=4)
        st2 = Streamer(self.path, bad, size=65536)
        with self.assertRaises(ValueError): st2.run_pass("double", layers=2, blocks=4)
        st.close(); st2.close()
    def test_repeat_deterministic(self):
        st = Streamer(self.path, self.hashes, size=65536)
        a, _ = st.run_pass("double", layers=2, blocks=4)
        b, _ = st.run_pass("double", layers=2, blocks=4)
        self.assertEqual(a, b); st.close()

if __name__ == "__main__":
    unittest.main()
