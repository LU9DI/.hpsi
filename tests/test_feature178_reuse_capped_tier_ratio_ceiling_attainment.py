import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature177 import reuse_capped_tier_ratio_ceiling_gap
from feature178 import reuse_capped_tier_ratio_ceiling_attainment
class T(unittest.TestCase):
 def test_attainment_complements_177(self):
  o=reuse_capped_tier_ratio_ceiling_attainment(835.,1.4)
  a=reuse_capped_tier_ratio_ceiling_gap(835.,1.4)
  for t,row in o["reuse_capped_tier_ratio_ceiling_attainment"].items():
   for n,cells in row.items():
    for k,cell in cells.items():
     base=a["reuse_capped_tier_ratio_ceiling_gap"][t][n][k]
     self.assertAlmostEqual(cell["doubled_ratio_ceiling_attainment"],
      1-base["doubled_ratio_ceiling_gap_share"])
     self.assertAlmostEqual(cell["doubled_ratio_ceiling_attainment"]
      +cell["doubled_ratio_ceiling_gap_share"],1)
     self.assertGreater(cell["doubled_ratio_ceiling_attainment"],0)
     self.assertLessEqual(cell["doubled_ratio_ceiling_attainment"],1)
if __name__=="__main__": unittest.main()
