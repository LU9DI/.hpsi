import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature169 import reuse_capped_tier_wall_undershoot
from feature170 import reuse_capped_tier_encode_amortized
class T(unittest.TestCase):
 def test_amortized(self):
  o=reuse_capped_tier_encode_amortized(600.,2.,targets=(0.25,),tokens=(300,),caps=(1,2))
  c=o["reuse_capped_tier_encode_amortized"]["0.25"]["300"]["1"]
  self.assertAlmostEqual(c["encode_amortized_s"],600.0)
  self.assertAlmostEqual(c["wall_s"],1200.0)
 def test_inverse_of_undershoot(self):
  o=reuse_capped_tier_encode_amortized(835.,1.4)
  u=reuse_capped_tier_wall_undershoot(835.,1.4)
  for t,row in o["reuse_capped_tier_encode_amortized"].items():
   for n,cells in row.items():
    for k,cell in cells.items():
     self.assertAlmostEqual(cell["wall_s"],
       u["reuse_capped_tier_wall_undershoot"][t][n][k]["wall_s"])
     self.assertAlmostEqual(cell["encode_amortized_s"]*cell["delivered_product"],835.)
if __name__=="__main__": unittest.main()
