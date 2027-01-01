#!/usr/bin/env python3
"""CI wrapper: run mcp/test_hpsi_mcp.py under `unittest discover -s tests`."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mcp"))
from test_hpsi_mcp import TestMcp  # noqa: E402,F401

if __name__ == "__main__":
    unittest.main()
