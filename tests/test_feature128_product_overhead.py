import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature128 import product_overhead
from feature127 import reuse_speedup_product
class T(unittest.TestCase):
 def test_grid(self):
  o=product_overhead(600.,2.,sessions=(100,),products=(1,12))
  self.assertAlmostEqual(o["overhead"]["100"]["1"],4.)
  self.assertAlmostEqual(o["overhead"]["100"]["12"],1.25)
  # inverse of feature127 product for m=1.25
  p=reuse_speedup_product(600.,2.,sessions=(100,),targets=(1.25,))
  self.assertAlmostEqual(p["product_needed"]["100"]["1.25"],12.)
  with self.assertRaises(ValueError): product_overhead(600.,2.,products=(0,))
if __name__=="__main__": unittest.main()
