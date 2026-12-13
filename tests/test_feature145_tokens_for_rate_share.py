import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature144 import share_for_rate
from feature145 import tokens_for_rate_share
class T(unittest.TestCase):
 def test_tokens(self):
  o=tokens_for_rate_share(600.,2.,targets=(0.25,0.5),products=(1,5))
  # s=0.5 for 0.25 tok/s: 600*0.5/(1*0.5*2)=300; p=5 -> 60
  self.assertEqual(o["tokens_for_rate_share"]["0.25"]["1"],300.)
  self.assertEqual(o["tokens_for_rate_share"]["0.25"]["5"],60.)
  # at/above decode ceiling 0.5 tok/s infeasible
  self.assertIsNone(o["tokens_for_rate_share"]["0.5"]["1"])
 def test_inverse_144(self):
  o=tokens_for_rate_share(835.,1.4,targets=(0.5,),products=(1,))
  s=share_for_rate(1.4,targets=(0.5,))["max_encode_share"]["0.5"]
  n=o["tokens_for_rate_share"]["0.5"]["1"]
  self.assertAlmostEqual(835./(835.+1.4*n),s)
if __name__=="__main__": unittest.main()
