import argparse
import unittest
from benchmarks.feature002 import _bounded_int

class BoundedIntTests(unittest.TestCase):
    def test_strict_decimal(self):
        parse = _bounded_int("size", 1, 8192)
        self.assertEqual(parse("4096"), 4096)
        for raw in ("+4096", " 4096", "4096 ", "4_096", "04096", "\u0664\u0660\u0669\u0666"):
            with self.assertRaises(argparse.ArgumentTypeError, msg=raw):
                parse(raw)
