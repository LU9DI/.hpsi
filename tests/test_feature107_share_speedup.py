import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature107 import share_by_speedup
class T(unittest.TestCase):
 def test_share(self):
  o=share_by_speedup(600.,2.)
  self.assertAlmostEqual(o["encode_share"]["1"]["128"],600/856)
  self.assertAlmostEqual(o["encode_share"]["2"]["512"],300/1324)
  self.assertAlmostEqual(o["encode_share"]["10"]["2048"],60/4156)
  with self.assertRaises(ValueError): share_by_speedup(600.,2.,tokens=(0,))
if __name__=="__main__": unittest.main()
