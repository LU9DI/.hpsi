import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature113 import uniform_speedup
class T(unittest.TestCase):
 def test_rate(self):
  o=uniform_speedup(600.,2.,tokens=(100,),rates=(1.,2.))
  self.assertAlmostEqual(o["uniform_speedup_needed"]["100"]["1.0"],8.)
  self.assertAlmostEqual(o["uniform_speedup_needed"]["100"]["2.0"],16.)
  with self.assertRaises(ValueError): uniform_speedup(600.,2.,rates=(0,))
if __name__=="__main__": unittest.main()
