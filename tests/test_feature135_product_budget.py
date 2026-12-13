import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature135 import product_for_session_budget
from feature134 import session_time_at_rate
class T(unittest.TestCase):
 def test_product(self):
  o=product_for_session_budget(600.,2.,budgets=(1200,250),rates=(0.25,0.4,0.5))
  self.assertEqual(o["product_needed"]["1200"]["0.25"],1.0)
  self.assertEqual(o["product_needed"]["250"]["0.4"],12.0)
  self.assertIsNone(o["product_needed"]["1200"]["0.5"])
  # inverse of 134: p=12 session at 0.4 lasts 250 s
  s=session_time_at_rate(600.,2.,products=(12,),rates=(0.4,))
  self.assertEqual(s["session_at_rate"]["12"]["0.4"]["session_s"],250.0)
  with self.assertRaises(ValueError):
   product_for_session_budget(600.,2.,budgets=(0,))
if __name__=="__main__": unittest.main()
