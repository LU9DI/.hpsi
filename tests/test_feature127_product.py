import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature127 import reuse_speedup_product
from feature126 import reuse_encode_speedup
class T(unittest.TestCase):
 def test_product(self):
  o=reuse_speedup_product(600.,2.,sessions=(100,),targets=(1.25,1.1))
  self.assertAlmostEqual(o["product_needed"]["100"]["1.25"],12.)
  # equals x*k from feature126 for any k
  x=reuse_encode_speedup(600.,2.,sessions=(100,),reuses=(5,),targets=(1.25,))
  self.assertAlmostEqual(x["speedup_needed"]["100"]["5"]["1.25"]*5,12.)
  with self.assertRaises(ValueError): reuse_speedup_product(600.,2.,targets=(1,))
if __name__=="__main__": unittest.main()
