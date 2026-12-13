import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature131 import product_fraction
from feature130 import product_for_fraction
class T(unittest.TestCase):
 def test_fraction(self):
  o=product_fraction(600.,2.,sessions=(100,),products=(3,12))
  self.assertAlmostEqual(o["fraction_of_ceiling"]["100"]["3"],0.5)
  self.assertAlmostEqual(o["fraction_of_ceiling"]["100"]["12"],0.8)
  # inverse of feature130: f=0.8 needs p=12
  p=product_for_fraction(600.,2.,sessions=(100,),fractions=(0.8,))
  self.assertAlmostEqual(p["product_needed"]["100"]["0.8"],12.0)
  with self.assertRaises(ValueError):
   product_fraction(600.,2.,products=(0,))
if __name__=="__main__": unittest.main()
