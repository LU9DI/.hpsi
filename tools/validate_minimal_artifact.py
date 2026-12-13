"""Validate a spec-310 minimal-artifact manifest. Does NOT approve G0.

Pre-registered failure: manifest is invalid if any required field is
missing, hashes are not sha256 hex, thresholds/hardware/prompts/seeds are
not declared up front, or the artifact is flagged synthetic/analytic.
"""
from __future__ import annotations
import re
REQUIRED=("source_checkpoint_hash","conversion_command","container_hash",
 "tensor_inventory","baseline","thresholds","hardware","prompts","seeds")
def validate(m):
    errors=[]
    if not isinstance(m,dict): return ["manifest must be an object"]
    for k in REQUIRED:
        if k not in m or m[k] in (None,"",[],{}): errors.append(f"missing {k}")
    for k in ("source_checkpoint_hash","container_hash"):
        if k in m and not re.fullmatch(r"[0-9a-f]{64}",str(m[k])): errors.append(f"{k} not sha256")
    if m.get("synthetic") or m.get("analytic"): errors.append("synthetic/analytic artifact")
    t=m.get("thresholds") or {}
    for k in ("perplexity_tolerance","throughput_budget","memory_budget"):
        if k not in t: errors.append(f"missing thresholds.{k}")
    return errors
