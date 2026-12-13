import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature148 import actual_share_after_reuse
from feature149 import actual_rate_after_reuse
class T(unittest.TestCase):
 def test_rate(self):
  o=actual_rate_after_reuse(600.,2.,targets=(0.25,0.5),tokens=(300,60),speedups=(1,2))
  # k=1: 300/(600+600)=0.25 = target; k=1 at x2: 300/(300+600)=1/3
  self.assertEqual(o["actual_rate_after_reuse"]["0.25"]["300"],{"1":0.25,"2":1/3})
  # 60 tok x2: k=3, 60/(100+120)=3/11, above the 0.25 target
  self.assertAlmostEqual(o["actual_rate_after_reuse"]["0.25"]["60"]["2"],3/11)
  self.assertIsNone(o["actual_rate_after_reuse"]["0.5"]["300"]["1"])
 def test_at_or_above_target_and_inverse(self):
  o=actual_rate_after_reuse(835.,1.4)
  s=actual_share_after_reuse(835.,1.4)
  for t,row in o["actual_rate_after_reuse"].items():
   for n,cells in row.items():
    for x,rate in cells.items():
     self.assertGreaterEqual(rate,float(t)-1e-12)
     share=s["actual_share_after_reuse"][t][n][x]
     self.assertAlmostEqual(rate,(1-share)/1.4)
if __name__=="__main__": unittest.main()
