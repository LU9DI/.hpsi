import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature105 import speedup_for_share
class T(unittest.TestCase):
 def test_share(self):
  o=speedup_for_share(600.,2.,300)
  self.assertAlmostEqual(o["max_encode_s"]["0.5"],600.)
  self.assertAlmostEqual(o["speedup_needed"]["0.25"],3.)
  self.assertAlmostEqual(o["speedup_needed"]["0.1"],9.)
  with self.assertRaises(ValueError): speedup_for_share(600.,2.,0)
if __name__=="__main__": unittest.main()
