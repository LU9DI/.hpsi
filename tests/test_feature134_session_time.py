import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from feature134 import session_time_at_rate
from feature133 import session_for_rate
class T(unittest.TestCase):
 def test_time(self):
  o=session_time_at_rate(600.,2.,products=(1,12),rates=(0.25,0.4,0.5))
  self.assertEqual(o["session_at_rate"]["1"]["0.25"],
                   {"tokens":300,"session_s":1200.0})
  self.assertEqual(o["session_at_rate"]["12"]["0.4"],
                   {"tokens":100,"session_s":250.0})
  self.assertIsNone(o["session_at_rate"]["1"]["0.5"])
  # tokens agree with feature133
  s=session_for_rate(600.,2.,products=(1,),rates=(0.25,))
  self.assertEqual(o["session_at_rate"]["1"]["0.25"]["tokens"],
                   s["session_tokens_needed"]["1"]["0.25"])
  with self.assertRaises(ValueError):
   session_time_at_rate(600.,2.,rates=(0,))
if __name__=="__main__": unittest.main()
