import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature145 import tokens_for_rate_share
from feature146 import product_for_rate_share
class T(unittest.TestCase):
 def test_product(self):
  o=product_for_rate_share(600.,2.,targets=(0.25,0.5),tokens=(300,60))
  # s=0.5 for 0.25 tok/s: 600*0.5/(300*0.5*2)=1; 60 tok -> 5
  self.assertEqual(o["product_for_rate_share"]["0.25"]["300"],1.)
  self.assertEqual(o["product_for_rate_share"]["0.25"]["60"],5.)
  # at/above decode ceiling 0.5 tok/s infeasible
  self.assertIsNone(o["product_for_rate_share"]["0.5"]["300"])
 def test_inverse_145(self):
  n=tokens_for_rate_share(835.,1.4,targets=(0.5,),products=(5,))["tokens_for_rate_share"]["0.5"]["5"]
  p=product_for_rate_share(835.,1.4,targets=(0.5,),tokens=(n,))["product_for_rate_share"]["0.5"][str(n)]
  self.assertAlmostEqual(p,5.)
if __name__=="__main__": unittest.main()
