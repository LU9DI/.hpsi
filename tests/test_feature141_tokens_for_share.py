import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature141 import tokens_for_share
from feature139 import encode_share_wall
class T(unittest.TestCase):
 def test_tokens(self):
  o=tokens_for_share(600.,2.,shares=(0.5,0.1),products=(1,10))
  self.assertEqual(o["required_tokens"]["0.5"]["1"],300)
  self.assertEqual(o["required_tokens"]["0.1"]["10"],270)
  # inverse of 139: at required tokens, share is at/below target,
  # and one token fewer is above it
  n=o["required_tokens"]["0.1"]["10"]
  s=encode_share_wall(600.,2.,products=(10,),tokens=(n,n-1))
  self.assertLessEqual(s["encode_share"]["10"][str(n)],0.1)
  self.assertGreater(s["encode_share"]["10"][str(n-1)],0.1)
  with self.assertRaises(ValueError):
   tokens_for_share(600.,2.,shares=(0.0,))
if __name__=="__main__": unittest.main()
