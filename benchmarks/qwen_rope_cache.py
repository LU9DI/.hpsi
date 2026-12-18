"""Synthetic evidence for the bounded RoPE cos/sin block cache.

Decode pattern only (2 calls/layer/token, Qwen2.5-7B geometry
constants), exact counts, no download (downloaded_bytes=0), no
wall-clock or real-model claim; Qwen2.5-7B is NOT running and
FINAL_GO remains BLOCKED.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hpsi.qwen_rope_cache import build_rope_cache_evidence


def main() -> int:
    evidence = build_rope_cache_evidence(decode_steps=512, layers=28)
    out = (Path(__file__).parent / "results"
           / "qwen_rope_cache_20261218.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(json.dumps(evidence, indent=2, sort_keys=True))
    return 0 if evidence["verdict"] == "PASSOU" else 1


if __name__ == "__main__":
    raise SystemExit(main())
