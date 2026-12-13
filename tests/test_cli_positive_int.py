import argparse
import unittest
from hpsi.cli import _positive_int

class PositiveIntTests(unittest.TestCase):
    def test_accepts_plain_decimal(self):
        self.assertEqual(_positive_int("1"), 1)
        self.assertEqual(_positive_int("16777216"), 16777216)
    def test_rejects_coerced_forms(self):
        for raw in ("+5", " 5", "5 ", "5_0", "05", "0", "-1", "", "\u0665"):
            with self.assertRaises(argparse.ArgumentTypeError, msg=raw):
                _positive_int(raw)
