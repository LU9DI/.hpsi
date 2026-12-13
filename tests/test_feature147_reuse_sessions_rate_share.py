import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature146 import product_for_rate_share
from feature147 import reuse_sessions_for_rate_share
class T(unittest.TestCase):
 def test_sessions(self):
  o=reuse_sessions_for_rate_share(600.,2.,targets=(0.25,0.5),tokens=(300,60),speedups=(1,2))
  # p=1 at 300 tok, p=5 at 60 tok (Feature 146 example)
  self.assertEqual(o["reuse_sessions_for_rate_share"]["0.25"]["300"],{"1":1,"2":1})
  self.assertEqual(o["reuse_sessions_for_rate_share"]["0.25"]["60"],{"1":5,"2":3})
  self.assertIsNone(o["reuse_sessions_for_rate_share"]["0.5"]["300"]["1"])
 def test_covers_146_product(self):
  p=product_for_rate_share(835.,1.4,targets=(0.65,),tokens=(512,))["product_for_rate_share"]["0.65"]["512"]
  k=reuse_sessions_for_rate_share(835.,1.4,targets=(0.65,),tokens=(512,),speedups=(5,))["reuse_sessions_for_rate_share"]["0.65"]["512"]["5"]
  self.assertGreaterEqual(k*5,p); self.assertLess((k-1)*5,p)
if __name__=="__main__": unittest.main()
