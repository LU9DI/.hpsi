import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature139 import encode_share_wall
from feature138 import time_for_tokens
class T(unittest.TestCase):
 def test_share(self):
  o=encode_share_wall(600.,2.,products=(1,10),tokens=(150,120))
  self.assertEqual(o["encode_share"]["1"]["150"],round(600/900,4))
  self.assertEqual(o["encode_share"]["10"]["120"],round(60/300,4))
  # inverse of 138: share * total time = encode/p
  t=time_for_tokens(600.,2.,products=(10,),tokens=(120,))
  self.assertAlmostEqual(o["encode_share"]["10"]["120"]*
    t["time_s"]["10"]["120"],60.0,places=3)
  with self.assertRaises(ValueError):
   encode_share_wall(600.,2.,tokens=(0,))
if __name__=="__main__": unittest.main()
