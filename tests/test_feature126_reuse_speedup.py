import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature126 import reuse_encode_speedup
from feature125 import reuse_overhead
class T(unittest.TestCase):
 def test_speedup(self):
  o=reuse_encode_speedup(600.,2.,sessions=(100,),reuses=(1,5),targets=(1.25,1.1))
  self.assertAlmostEqual(o["speedup_needed"]["100"]["1"]["1.25"],12.)
  self.assertAlmostEqual(o["speedup_needed"]["100"]["5"]["1.25"],2.4)
  # inverse: overhead at that speedup returns the target
  x=o["speedup_needed"]["100"]["1"]["1.1"]
  m=reuse_overhead(600./x,2.,sessions=(100,),reuses=(1,))
  self.assertAlmostEqual(m["overhead_multiplier"]["100"]["1"],1.1,places=3)
  with self.assertRaises(ValueError): reuse_encode_speedup(600.,2.,targets=(1,))
if __name__=="__main__": unittest.main()
