import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature147 import reuse_sessions_for_rate_share
from feature148 import actual_share_after_reuse
class T(unittest.TestCase):
 def test_share(self):
  o=actual_share_after_reuse(600.,2.,targets=(0.25,0.5),tokens=(300,60),speedups=(1,2))
  # p=1 at 300 tok: k=1, share=600/(600+600)=0.5 = ceiling
  self.assertEqual(o["actual_share_after_reuse"]["0.25"]["300"],{"1":0.5,"2":1/3})
  # p=5 at 60 tok: k=5 (x1) share=120/(120+120)=0.5; k=3 (x2)
  # share=100/(100+120)=5/11, below the 0.5 ceiling
  self.assertEqual(o["actual_share_after_reuse"]["0.25"]["60"]["1"],0.5)
  self.assertAlmostEqual(o["actual_share_after_reuse"]["0.25"]["60"]["2"],5/11)
  self.assertIsNone(o["actual_share_after_reuse"]["0.5"]["300"]["1"])
 def test_at_or_below_ceiling(self):
  o=actual_share_after_reuse(835.,1.4)
  for t,row in o["actual_share_after_reuse"].items():
   ceiling=1-float(t)*1.4
   for cells in row.values():
    for share in cells.values():
     self.assertLessEqual(share,ceiling+1e-12)
if __name__=="__main__": unittest.main()
