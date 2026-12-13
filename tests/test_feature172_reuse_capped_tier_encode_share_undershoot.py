import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature171 import reuse_capped_tier_encode_share
from feature172 import reuse_capped_tier_encode_share_undershoot
class T(unittest.TestCase):
 def test_undershoot(self):
  o=reuse_capped_tier_encode_share_undershoot(600.,2.,targets=(0.25,),tokens=(300,),caps=(1,2))
  c=o["reuse_capped_tier_encode_share_undershoot"]["0.25"]["300"]["1"]
  self.assertAlmostEqual(c["share_undershoot"],0.0)
 def test_inverse_of_share(self):
  o=reuse_capped_tier_encode_share_undershoot(835.,1.4)
  a=reuse_capped_tier_encode_share(835.,1.4)
  for t,row in o["reuse_capped_tier_encode_share_undershoot"].items():
   for n,cells in row.items():
    for k,cell in cells.items():
     share=a["reuse_capped_tier_encode_share"][t][n][k]
     self.assertAlmostEqual(cell["encode_share"]+cell["share_undershoot"],cell["share_ceiling"])
     self.assertAlmostEqual(cell["share_undershoot_relative"],cell["share_undershoot"]/cell["share_ceiling"])
     self.assertGreaterEqual(cell["share_undershoot"],-1e-12)
if __name__=="__main__": unittest.main()
