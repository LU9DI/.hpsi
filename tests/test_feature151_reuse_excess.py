import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature150 import rate_overshoot_after_reuse
from feature151 import reuse_excess_factor
class T(unittest.TestCase):
 def test_excess(self):
  o=reuse_excess_factor(600.,2.,targets=(0.25,0.5),tokens=(300,60),speedups=(1,2))
  c=o["reuse_excess_factor"]["0.25"]["300"]["1"]
  self.assertEqual(c["sessions"],1)
  self.assertAlmostEqual(c["excess_factor"],1.0)
  self.assertAlmostEqual(
   o["reuse_excess_factor"]["0.25"]["300"]["2"]["excess_factor"],2.0)
  self.assertIsNone(o["reuse_excess_factor"]["0.5"]["300"]["1"])
 def test_consistent_with_overshoot(self):
  o=reuse_excess_factor(835.,1.4)
  r=rate_overshoot_after_reuse(835.,1.4)
  for t,row in o["reuse_excess_factor"].items():
   for n,cells in row.items():
    for x,cell in cells.items():
     self.assertGreaterEqual(cell["excess_factor"],1-1e-12)
     self.assertAlmostEqual(cell["sessions"]*float(x),
       cell["excess_factor"]*cell["required_product"])
     # No excess product means no rate overshoot, and vice versa.
     self.assertEqual(cell["excess_factor"]<=1+1e-9,
       r["rate_overshoot_after_reuse"][t][n][x]["absolute"]<=1e-9)
if __name__=="__main__": unittest.main()
