import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature161 import reuse_capped_tier_rate
from feature168 import reuse_capped_tier_wall_time
class T(unittest.TestCase):
 def test_wall(self):
  o=reuse_capped_tier_wall_time(600.,2.,targets=(0.25,),tokens=(300,),caps=(1,2))
  c=o["reuse_capped_tier_wall_time"]["0.25"]["300"]["1"]
  self.assertEqual(c["whole_tier"],1)
  self.assertAlmostEqual(c["wall_s"],1200.0)
  self.assertAlmostEqual(c["delivered_rate"],0.25)
 def test_inverse_of_rate(self):
  o=reuse_capped_tier_wall_time(835.,1.4)
  r=reuse_capped_tier_rate(835.,1.4)
  for t,row in o["reuse_capped_tier_wall_time"].items():
   for n,cells in row.items():
    for k,cell in cells.items():
     self.assertAlmostEqual(float(n)/cell["wall_s"],
       r["reuse_capped_tier_rate"][t][n][k]["delivered_rate"])
     self.assertGreaterEqual(cell["delivered_rate"],float(t)-1e-12)
if __name__=="__main__": unittest.main()
