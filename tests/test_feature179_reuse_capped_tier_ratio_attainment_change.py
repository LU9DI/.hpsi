import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature178 import reuse_capped_tier_ratio_ceiling_attainment
from feature179 import reuse_capped_tier_ratio_attainment_change
class T(unittest.TestCase):
 def test_change_matches_178_and_never_positive(self):
  o=reuse_capped_tier_ratio_attainment_change(835.,1.4)
  a=reuse_capped_tier_ratio_ceiling_attainment(835.,1.4)
  for t,row in o["reuse_capped_tier_ratio_attainment_change"].items():
   for n,cells in row.items():
    for k,cell in cells.items():
     base=a["reuse_capped_tier_ratio_ceiling_attainment"][t][n][k]
     self.assertAlmostEqual(cell["doubled_ratio_ceiling_attainment"],
      base["doubled_ratio_ceiling_attainment"])
     self.assertAlmostEqual(cell["attainment_change"],
      cell["doubled_ratio_ceiling_attainment"]
      -cell["ratio_ceiling_attainment"])
     self.assertLessEqual(cell["attainment_change"],1e-12)
     self.assertLessEqual(cell["attainment_change_factor"],1+1e-12)
     self.assertGreater(cell["ratio_ceiling_attainment"],0)
     self.assertLessEqual(cell["ratio_ceiling_attainment"],1)
if __name__=="__main__": unittest.main()
