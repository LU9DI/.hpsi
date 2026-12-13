import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature174 import reuse_capped_tier_decode_encode_share_ratio
from feature175 import reuse_capped_tier_encode_decode_share_ratio
class T(unittest.TestCase):
 def test_exact_tier_ceiling_ratio(self):
  o=reuse_capped_tier_encode_decode_share_ratio(600.,2.,targets=(0.25,),tokens=(300,),caps=(1,2))
  c=o["reuse_capped_tier_encode_decode_share_ratio"]["0.25"]["300"]["1"]
  self.assertAlmostEqual(c["ratio_factor"],1.0)
  self.assertAlmostEqual(c["ratio_undershoot"],0.0)
 def test_inverse_of_174(self):
  o=reuse_capped_tier_encode_decode_share_ratio(835.,1.4)
  a=reuse_capped_tier_decode_encode_share_ratio(835.,1.4)
  for t,row in o["reuse_capped_tier_encode_decode_share_ratio"].items():
   for n,cells in row.items():
    for k,cell in cells.items():
     prev=a["reuse_capped_tier_decode_encode_share_ratio"][t][n][k]
     self.assertAlmostEqual(cell["encode_decode_share_ratio"],1/prev["decode_encode_share_ratio"])
     self.assertAlmostEqual(cell["ratio_factor"],cell["exact_product"]/cell["delivered_product"])
     self.assertLessEqual(cell["ratio_factor"],1.0+1e-12)
if __name__=="__main__": unittest.main()
