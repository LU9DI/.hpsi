import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature137 import product_for_tokens
from feature136 import tokens_in_budget
class T(unittest.TestCase):
 def test_product(self):
  o=product_for_tokens(600.,2.,budgets=(900,300),tokens=(150,200))
  self.assertEqual(o["product_needed"]["900"]["150"],1.0)
  self.assertIsNone(o["product_needed"]["300"]["200"])
  # inverse of 136: p=10 delivers 120 tokens in 300 s, and back
  o2=product_for_tokens(600.,2.,budgets=(300,),tokens=(120,))
  self.assertEqual(o2["product_needed"]["300"]["120"],10.0)
  t=tokens_in_budget(600.,2.,budgets=(300,),products=(10,))
  self.assertEqual(t["tokens_in_budget"]["300"]["10"],120)
  with self.assertRaises(ValueError):
   product_for_tokens(600.,2.,tokens=(0,))
if __name__=="__main__": unittest.main()
