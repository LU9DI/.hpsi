import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature133 import session_for_rate
from feature129 import product_rate
class T(unittest.TestCase):
 def test_session(self):
  o=session_for_rate(600.,2.,products=(1,12),rates=(0.25,0.4,0.5))
  self.assertEqual(o["session_tokens_needed"]["1"]["0.25"],300)
  self.assertEqual(o["session_tokens_needed"]["12"]["0.4"],100)
  # at ceiling 0.5 tok/s infeasible at any session length
  self.assertIsNone(o["session_tokens_needed"]["1"]["0.5"])
  # inverse of feature129: n=100, p=12 gives 0.4 tok/s
  r=product_rate(600.,2.,sessions=(100,),products=(12,))
  self.assertAlmostEqual(r["rate_tok_s"]["100"]["12"],0.4)
  with self.assertRaises(ValueError):
   session_for_rate(600.,2.,products=(0,))
if __name__=="__main__": unittest.main()
