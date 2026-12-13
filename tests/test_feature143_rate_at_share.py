import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature142 import wall_time_at_share
from feature143 import rate_at_share
class T(unittest.TestCase):
 def test_rate(self):
  o=rate_at_share(600.,2.,shares=(0.5,0.1),products=(1,10))
  self.assertEqual(o["decode_ceiling_tok_s"],0.5)
  self.assertEqual(o["rate_cap_tok_s"]["0.5"],0.25)
  self.assertAlmostEqual(o["effective_rate_tok_s"]["0.5"]["1"],0.25)
  self.assertLessEqual(o["effective_rate_tok_s"]["0.1"]["10"],
                       o["rate_cap_tok_s"]["0.1"])
  # consistency with 142: rate = required tokens / wall time
  w=wall_time_at_share(600.,2.,shares=(0.1,),products=(10,))
  self.assertAlmostEqual(o["effective_rate_tok_s"]["0.1"]["10"]*
    w["wall_time_s"]["0.1"]["10"],270.)
  with self.assertRaises(ValueError):
   rate_at_share(600.,2.,shares=(0.,))
if __name__== "__main__": unittest.main()
