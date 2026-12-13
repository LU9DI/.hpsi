import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature176 import reuse_capped_tier_ratio_cap_doubling
from feature177 import reuse_capped_tier_ratio_ceiling_gap
class T(unittest.TestCase):
 def test_gap_matches_176(self):
  o=reuse_capped_tier_ratio_ceiling_gap(835.,1.4)
  a=reuse_capped_tier_ratio_cap_doubling(835.,1.4)
  for t,row in o["reuse_capped_tier_ratio_ceiling_gap"].items():
   for n,cells in row.items():
    for k,cell in cells.items():
     base=a["reuse_capped_tier_ratio_cap_doubling"][t][n][k]
     self.assertAlmostEqual(cell["doubled_ratio_ceiling_gap"],
      base["ratio_ceiling"]-base["doubled_encode_decode_share_ratio"])
     self.assertAlmostEqual(cell["doubled_ratio_ceiling_gap_share"],
      cell["doubled_ratio_ceiling_gap"]/base["ratio_ceiling"])
     self.assertGreaterEqual(cell["doubled_ratio_ceiling_gap"],-1e-12)
     self.assertLess(cell["doubled_ratio_ceiling_gap_share"],1)
if __name__=="__main__": unittest.main()
