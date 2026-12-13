import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature106 import tokens_by_speedup
class T(unittest.TestCase):
 def test_tokens(self):
  o=tokens_by_speedup(600.,2.)
  self.assertAlmostEqual(o["tokens_needed"]["1"]["0.5"],300.)
  self.assertAlmostEqual(o["tokens_needed"]["2"]["0.25"],450.)
  self.assertAlmostEqual(o["tokens_needed"]["10"]["0.1"],270.)
  with self.assertRaises(ValueError): tokens_by_speedup(600.,2.,speedups=(0,))
if __name__=="__main__": unittest.main()
