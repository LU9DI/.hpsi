#!/usr/bin/env python3
"""Inspect an .hpsi container's metadata without loading payloads.

Usage: python3 tools/inspect_model/inspect.py [--json] model.hpsi
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hpsi.cli import main

if __name__ == "__main__":
    argv = sys.argv[1:]
    raise SystemExit(main(["inspect", *argv]))
