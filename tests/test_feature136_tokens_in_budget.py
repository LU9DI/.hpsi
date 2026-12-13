import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature136 import tokens_in_budget
from feature135 import product_for_session_budget
class T(unittest.TestCase):
 def test_tokens(self):
  o=tokens_in_budget(600.,2.,budgets=(900,300),products=(1,10))
  self.assertEqual(o["tokens_in_budget"]["900"]["1"],150)
  self.assertEqual(o["tokens_in_budget"]["300"]["10"],120)
  self.assertEqual(o["tokens_in_budget"]["300"]["1"],0)
  # inverse of 135: 120 tokens at 0.4 tok/s in 300 s needs p=10
  p=product_for_session_budget(600.,2.,budgets=(300,),rates=(0.4,))
  self.assertEqual(p["product_needed"]["300"]["0.4"],10.0)
  o2=tokens_in_budget(600.,2.,budgets=(300,),products=(10,))
  self.assertEqual(o2["tokens_in_budget"]["300"]["10"],120)
  with self.assertRaises(ValueError):
   tokens_in_budget(600.,2.,products=(0,))
if __name__=="__main__": unittest.main()
