import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature130 import product_for_fraction
from feature129 import product_rate
class T(unittest.TestCase):
 def test_product(self):
  o=product_for_fraction(600.,2.,sessions=(100,),fractions=(0.5,0.8))
  self.assertAlmostEqual(o["product_needed"]["100"]["0.5"],3.0)
  self.assertAlmostEqual(o["product_needed"]["100"]["0.8"],12.0)
  # inverse of feature129: p=12 -> rate 0.4 = 0.8 * ceiling 0.5
  r=product_rate(600.,2.,sessions=(100,),products=(12,))
  self.assertAlmostEqual(r["rate_tok_s"]["100"]["12"],
    0.8*r["ceiling_tok_s"])
  with self.assertRaises(ValueError):
   product_for_fraction(600.,2.,fractions=(1.0,))
if __name__=="__main__": unittest.main()
