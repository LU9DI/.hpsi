import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature109 import effective_rate
class T(unittest.TestCase):
 def test_rate(self):
  o=effective_rate(600.,2.)
  self.assertAlmostEqual(o["decode_only_tok_s"],0.5)
  self.assertAlmostEqual(o["effective_tok_s"]["1"]["128"],128/856)
  self.assertAlmostEqual(o["effective_tok_s"]["10"]["2048"],2048/4156)
  self.assertLess(o["effective_tok_s"]["1"]["512"],0.5)
  with self.assertRaises(ValueError): effective_rate(600.,2.,tokens=(0,))
if __name__=="__main__": unittest.main()
