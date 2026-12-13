import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature138 import time_for_tokens
from feature137 import product_for_tokens
class T(unittest.TestCase):
 def test_time(self):
  o=time_for_tokens(600.,2.,products=(1,10),tokens=(150,120))
  self.assertEqual(o["time_s"]["1"]["150"],900.0)
  self.assertEqual(o["time_s"]["10"]["120"],300.0)
  self.assertEqual(o["decode_only_s"]["150"],300.0)
  # inverse of 137: p=10 delivers 120 tokens in exactly 300 s
  o2=product_for_tokens(600.,2.,budgets=(300,),tokens=(120,))
  self.assertEqual(o2["product_needed"]["300"]["120"],10.0)
  with self.assertRaises(ValueError):
   time_for_tokens(600.,2.,products=(0,))
if __name__=="__main__": unittest.main()
