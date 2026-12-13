import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature170 import reuse_capped_tier_encode_amortized
from feature171 import reuse_capped_tier_encode_share
class T(unittest.TestCase):
 def test_share(self):
  o=reuse_capped_tier_encode_share(600.,2.,targets=(0.25,),tokens=(300,),caps=(1,2))
  c=o["reuse_capped_tier_encode_share"]["0.25"]["300"]["1"]
  self.assertAlmostEqual(c["encode_share"],0.5)
  self.assertAlmostEqual(c["share_ceiling"],0.5)
 def test_inverse_of_amortized(self):
  o=reuse_capped_tier_encode_share(835.,1.4)
  a=reuse_capped_tier_encode_amortized(835.,1.4)
  for t,row in o["reuse_capped_tier_encode_share"].items():
   for n,cells in row.items():
    for k,cell in cells.items():
     amortized=a["reuse_capped_tier_encode_amortized"][t][n][k]["encode_amortized_s"]
     self.assertAlmostEqual(cell["wall_s"],
       a["reuse_capped_tier_encode_amortized"][t][n][k]["wall_s"])
     self.assertAlmostEqual(cell["encode_share"]*cell["wall_s"],amortized)
     self.assertLessEqual(cell["encode_share"],cell["share_ceiling"]+1e-12)
if __name__=="__main__": unittest.main()
