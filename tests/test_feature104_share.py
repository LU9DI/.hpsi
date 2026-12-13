import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature104 import tokens_for_share
class T(unittest.TestCase):
 def test_share(self):
  o=tokens_for_share(600.,2.)
  self.assertAlmostEqual(o["tokens_for_share"]["0.5"],300.)
  self.assertAlmostEqual(o["tokens_for_share"]["0.25"],900.)
  self.assertAlmostEqual(o["tokens_for_share"]["0.1"],2700.)
  with self.assertRaises(ValueError): tokens_for_share(600.,2.,(1.,))
if __name__=="__main__": unittest.main()
