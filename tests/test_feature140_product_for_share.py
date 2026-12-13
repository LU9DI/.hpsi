import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature140 import product_for_share
from feature139 import encode_share_wall
class T(unittest.TestCase):
 def test_product(self):
  o=product_for_share(600.,2.,shares=(0.5,0.1),tokens=(150,120))
  self.assertEqual(o["required_product"]["0.5"]["150"],2.0)
  self.assertEqual(o["required_product"]["0.1"]["120"],22.5)
  # inverse of 139: at required product, share hits the target
  p=o["required_product"]["0.1"]["120"]
  s=encode_share_wall(600.,2.,products=(p,),tokens=(120,))
  self.assertAlmostEqual(s["encode_share"][str(p)]["120"],0.1,places=3)
  with self.assertRaises(ValueError):
   product_for_share(600.,2.,shares=(1.0,))
if __name__=="__main__": unittest.main()
