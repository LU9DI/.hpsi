"""Regenerate the synthetic gate/up fusion evidence manifest.

Usage: python3 benchmarks/qwen_gateup_fusion.py [output.json]
No weights are downloaded; shapes/seed are fixed in
hpsi.qwen_gateup.build_gateup_evidence.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hpsi.qwen_gateup import build_gateup_evidence

if __name__ == "__main__":
    evidence = build_gateup_evidence()
    text = json.dumps(evidence, indent=2, sort_keys=True) + "\n"
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text)
    print(text, end="")
    raise SystemExit(0 if evidence["gate"]["verdict"] == "PASSOU" else 1)
