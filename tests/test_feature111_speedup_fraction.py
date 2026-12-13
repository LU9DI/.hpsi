import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature111 import speedup_for_fraction
class T(unittest.TestCase):
 def test_fraction(self):
  o=speedup_for_fraction(600.,2.,tokens=(100,))
  self.assertAlmostEqual(o["speedup_needed"]["100"]["0.5"],3.)
  self.assertAlmostEqual(o["speedup_needed"]["100"]["0.75"],9.)
  self.assertAlmostEqual(o["speedup_needed"]["100"]["0.9"],27.)
  with self.assertRaises(ValueError): speedup_for_fraction(600.,2.,tokens=(0,))
if __name__=="__main__": unittest.main()
