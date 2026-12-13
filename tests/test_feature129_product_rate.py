import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature129 import product_rate
from feature128 import product_overhead
class T(unittest.TestCase):
 def test_rate(self):
  o=product_rate(600.,2.,sessions=(100,),products=(1,12))
  self.assertAlmostEqual(o["ceiling_tok_s"],0.5)
  self.assertAlmostEqual(o["rate_tok_s"]["100"]["1"],0.125)
  self.assertAlmostEqual(o["rate_tok_s"]["100"]["12"],0.4)
  # rate = ceiling / overhead (feature128)
  m=product_overhead(600.,2.,sessions=(100,),products=(12,))
  self.assertAlmostEqual(o["rate_tok_s"]["100"]["12"],
    o["ceiling_tok_s"]/m["overhead"]["100"]["12"])
  with self.assertRaises(ValueError): product_rate(600.,2.,products=(0,))
if __name__=="__main__": unittest.main()
