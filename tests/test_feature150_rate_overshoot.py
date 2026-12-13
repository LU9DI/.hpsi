import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature149 import actual_rate_after_reuse
from feature150 import rate_overshoot_after_reuse
class T(unittest.TestCase):
 def test_overshoot(self):
  o=rate_overshoot_after_reuse(600.,2.,targets=(0.25,0.5),tokens=(300,60),speedups=(1,2))
  self.assertEqual(o["rate_overshoot_after_reuse"]["0.25"]["300"]["1"],
                   {"absolute":0.0,"relative":0.0})
  self.assertAlmostEqual(o["rate_overshoot_after_reuse"]["0.25"]["300"]["2"]["absolute"],1/12)
  self.assertAlmostEqual(o["rate_overshoot_after_reuse"]["0.25"]["60"]["2"]["relative"],1/11)
  self.assertIsNone(o["rate_overshoot_after_reuse"]["0.5"]["300"]["1"])
 def test_inverse_of_actual_rate(self):
  o=rate_overshoot_after_reuse(835.,1.4)
  a=actual_rate_after_reuse(835.,1.4)
  for t,row in o["rate_overshoot_after_reuse"].items():
   for n,cells in row.items():
    for x,over in cells.items():
     self.assertGreaterEqual(over["absolute"],-1e-12)
     self.assertAlmostEqual(float(t)+over["absolute"],
       a["actual_rate_after_reuse"][t][n][x])
     self.assertAlmostEqual(over["relative"],
       a["actual_rate_after_reuse"][t][n][x]/float(t)-1)
if __name__=="__main__": unittest.main()
