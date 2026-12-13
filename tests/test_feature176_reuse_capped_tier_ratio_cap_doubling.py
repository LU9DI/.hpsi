import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature175 import reuse_capped_tier_encode_decode_share_ratio
from feature176 import reuse_capped_tier_ratio_cap_doubling
class T(unittest.TestCase):
 def test_matches_175_at_both_caps(self):
  o=reuse_capped_tier_ratio_cap_doubling(835.,1.4)
  a=reuse_capped_tier_encode_decode_share_ratio(
   835.,1.4,caps=(1,2,4,5,10,20))
  for t,row in o["reuse_capped_tier_ratio_cap_doubling"].items():
   for n,cells in row.items():
    for k,cell in cells.items():
     base=a["reuse_capped_tier_encode_decode_share_ratio"][t][n][k]
     doubled=a["reuse_capped_tier_encode_decode_share_ratio"][t][n][str(2*int(k))]
     self.assertAlmostEqual(cell["encode_decode_share_ratio"],
      base["encode_decode_share_ratio"])
     self.assertAlmostEqual(cell["doubled_encode_decode_share_ratio"],
      doubled["encode_decode_share_ratio"])
     self.assertAlmostEqual(cell["ratio_change_factor"],
      doubled["encode_decode_share_ratio"]/base["encode_decode_share_ratio"])
     self.assertLessEqual(cell["doubled_encode_decode_share_ratio"],
      cell["ratio_ceiling"]+1e-12)
if __name__=="__main__": unittest.main()
