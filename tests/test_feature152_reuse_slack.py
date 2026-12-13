import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature151 import reuse_excess_factor
from feature152 import reuse_product_slack
class T(unittest.TestCase):
 def test_slack(self):
  o=reuse_product_slack(600.,2.,targets=(0.25,0.5),tokens=(300,60),speedups=(1,2))
  c=o["reuse_product_slack"]["0.25"]["300"]["1"]
  self.assertEqual(c["sessions"],1)
  self.assertAlmostEqual(c["slack"],0.0)
  self.assertAlmostEqual(
   o["reuse_product_slack"]["0.25"]["300"]["2"]["slack"],1.0)
  self.assertIsNone(o["reuse_product_slack"]["0.5"]["300"]["1"])
 def test_consistent_with_excess(self):
  o=reuse_product_slack(835.,1.4)
  e=reuse_excess_factor(835.,1.4)
  for t,row in o["reuse_product_slack"].items():
   for n,cells in row.items():
    for x,cell in cells.items():
     self.assertGreaterEqual(cell["slack"],-1e-12)
     self.assertLess(cell["slack"],float(x))
     self.assertAlmostEqual(cell["rounded_product"],
       e["reuse_excess_factor"][t][n][x]["excess_factor"]
       *cell["required_product"])
if __name__=="__main__": unittest.main()
