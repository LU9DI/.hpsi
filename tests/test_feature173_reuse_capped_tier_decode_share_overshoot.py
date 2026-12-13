import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature172 import reuse_capped_tier_encode_share_undershoot
from feature173 import reuse_capped_tier_decode_share_overshoot
class T(unittest.TestCase):
 def test_exact_tier_no_overshoot(self):
  o=reuse_capped_tier_decode_share_overshoot(600.,2.,targets=(0.25,),tokens=(300,),caps=(1,2))
  c=o["reuse_capped_tier_decode_share_overshoot"]["0.25"]["300"]["1"]
  self.assertAlmostEqual(c["decode_share_overshoot"],0.0)
 def test_inverse_of_undershoot(self):
  o=reuse_capped_tier_decode_share_overshoot(835.,1.4)
  a=reuse_capped_tier_encode_share_undershoot(835.,1.4)
  for t,row in o["reuse_capped_tier_decode_share_overshoot"].items():
   for n,cells in row.items():
    for k,cell in cells.items():
     under=a["reuse_capped_tier_encode_share_undershoot"][t][n][k]
     self.assertAlmostEqual(cell["encode_share"]+cell["decode_share"],1.0)
     self.assertAlmostEqual(cell["decode_share_overshoot"],under["share_undershoot"])
     self.assertGreaterEqual(cell["decode_share_overshoot"],-1e-12)
if __name__=="__main__": unittest.main()
