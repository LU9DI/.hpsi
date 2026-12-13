import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature168 import reuse_capped_tier_wall_time
from feature169 import reuse_capped_tier_wall_undershoot
class T(unittest.TestCase):
 def test_undershoot(self):
  o=reuse_capped_tier_wall_undershoot(600.,2.,targets=(0.25,),tokens=(300,),caps=(1,2))
  c=o["reuse_capped_tier_wall_undershoot"]["0.25"]["300"]["1"]
  self.assertAlmostEqual(c["exact_wall_s"],1200.0)
  self.assertAlmostEqual(c["undershoot_s"],0.0)
  self.assertAlmostEqual(c["undershoot_rel"],0.0)
 def test_inverse_of_wall(self):
  o=reuse_capped_tier_wall_undershoot(835.,1.4)
  w=reuse_capped_tier_wall_time(835.,1.4)
  for t,row in o["reuse_capped_tier_wall_undershoot"].items():
   for n,cells in row.items():
    for k,cell in cells.items():
     self.assertAlmostEqual(cell["wall_s"],
       w["reuse_capped_tier_wall_time"][t][n][k]["wall_s"])
     self.assertGreaterEqual(cell["undershoot_s"],-1e-9)
     self.assertAlmostEqual(cell["exact_wall_s"]-cell["wall_s"],
       cell["undershoot_s"])
if __name__=="__main__": unittest.main()
