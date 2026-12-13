import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature141 import tokens_for_share
from feature142 import wall_time_at_share
class T(unittest.TestCase):
 def test_wall_time(self):
  o=wall_time_at_share(600.,2.,shares=(0.5,0.1),products=(1,10))
  self.assertEqual(o["wall_time_s"]["0.5"]["1"],1200.)
  self.assertEqual(o["wall_time_s"]["0.1"]["10"],600.)
  # consistency with 141: wall = encode/p + required_tokens*decode
  n=tokens_for_share(600.,2.,shares=(0.1,),products=(10,))["required_tokens"]["0.1"]["10"]
  self.assertEqual(o["wall_time_s"]["0.1"]["10"],600./10+n*2.)
  with self.assertRaises(ValueError):
   wall_time_at_share(600.,2.,shares=(1.0,))
if __name__=="__main__": unittest.main()
