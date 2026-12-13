import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature143 import rate_at_share
from feature144 import share_for_rate
class T(unittest.TestCase):
 def test_share(self):
  o=share_for_rate(2.,targets=(0.25,0.4,0.5,0.65))
  self.assertEqual(o["decode_ceiling_tok_s"],0.5)
  self.assertEqual(o["max_encode_share"]["0.25"],0.5)
  self.assertAlmostEqual(o["max_encode_share"]["0.4"],0.2)
  self.assertIsNone(o["max_encode_share"]["0.5"])
  self.assertIsNone(o["max_encode_share"]["0.65"])
  # inverse of 143: rate cap at the max share returns the target
  r=rate_at_share(600.,2.,shares=(0.2,),products=(1,))
  self.assertAlmostEqual(r["rate_cap_tok_s"]["0.2"],0.4)
  with self.assertRaises(ValueError):
   share_for_rate(0.)
if __name__=="__main__": unittest.main()
