import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature108 import session_by_speedup
class T(unittest.TestCase):
 def test_session(self):
  o=session_by_speedup(600.,2.)
  self.assertAlmostEqual(o["session_total_s"]["1"]["128"],856)
  self.assertAlmostEqual(o["session_total_s"]["2"]["512"],1324)
  self.assertAlmostEqual(o["saved_vs_x1_s"]["10"]["2048"],540)
  self.assertAlmostEqual(o["saved_vs_x1_s"]["1"]["512"],0)
  with self.assertRaises(ValueError): session_by_speedup(600.,2.,speedups=(0,))
if __name__=="__main__": unittest.main()
