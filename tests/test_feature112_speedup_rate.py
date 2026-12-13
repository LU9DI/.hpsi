import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature112 import speedup_for_rate
class T(unittest.TestCase):
 def test_rate(self):
  o=speedup_for_rate(600.,2.,tokens=(100,),rates=(0.25,0.5,0.65))
  self.assertAlmostEqual(o["speedup_needed"]["100"]["0.25"],3.)
  self.assertIsNone(o["speedup_needed"]["100"]["0.5"])
  self.assertIsNone(o["speedup_needed"]["100"]["0.65"])
  with self.assertRaises(ValueError): speedup_for_rate(600.,2.,rates=(0,))
if __name__=="__main__": unittest.main()
