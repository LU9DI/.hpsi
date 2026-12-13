import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature132 import product_for_rate
from feature129 import product_rate
class T(unittest.TestCase):
 def test_product(self):
  o=product_for_rate(600.,2.,sessions=(100,),rates=(0.25,0.4,0.5))
  self.assertAlmostEqual(o["product_needed"]["100"]["0.25"],3.0)
  self.assertAlmostEqual(o["product_needed"]["100"]["0.4"],12.0)
  # at ceiling 0.5 tok/s infeasible at any product
  self.assertIsNone(o["product_needed"]["100"]["0.5"])
  # inverse of feature129: p=12 gives 0.4 tok/s
  r=product_rate(600.,2.,sessions=(100,),products=(12,))
  self.assertAlmostEqual(r["rate_tok_s"]["100"]["12"],0.4)
  with self.assertRaises(ValueError):
   product_for_rate(600.,2.,rates=(0,))
if __name__=="__main__": unittest.main()
