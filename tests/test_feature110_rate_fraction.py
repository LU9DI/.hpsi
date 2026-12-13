import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature110 import tokens_for_fraction
class T(unittest.TestCase):
 def test_fraction(self):
  o=tokens_for_fraction(600.,2.)
  self.assertAlmostEqual(o["tokens_needed"]["1"]["0.5"],300.)
  self.assertAlmostEqual(o["tokens_needed"]["1"]["0.75"],900.)
  self.assertAlmostEqual(o["tokens_needed"]["10"]["0.9"],270.)
  with self.assertRaises(ValueError): tokens_for_fraction(600.,2.,fractions=(1.,))
if __name__=="__main__": unittest.main()
