import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature152 import reuse_product_slack
from feature153 import reuse_session_waste
class T(unittest.TestCase):
 def test_waste(self):
  o=reuse_session_waste(600.,2.,targets=(0.25,0.5),tokens=(300,60),speedups=(1,2))
  c=o["reuse_session_waste"]["0.25"]["300"]["1"]
  self.assertEqual(c["sessions"],1)
  self.assertAlmostEqual(c["wasted_fraction"],0.0)
  self.assertAlmostEqual(
   o["reuse_session_waste"]["0.25"]["300"]["2"]["wasted_fraction"],0.5)
  self.assertIsNone(o["reuse_session_waste"]["0.5"]["300"]["1"])
 def test_consistent_with_slack(self):
  o=reuse_session_waste(835.,1.4)
  s=reuse_product_slack(835.,1.4)
  for t,row in o["reuse_session_waste"].items():
   for n,cells in row.items():
    for x,cell in cells.items():
     self.assertGreaterEqual(cell["wasted_fraction"],-1e-12)
     self.assertLess(cell["wasted_fraction"],1.0)
     self.assertAlmostEqual(cell["wasted_fraction"]*float(x),
       s["reuse_product_slack"][t][n][x]["slack"])
if __name__=="__main__": unittest.main()
