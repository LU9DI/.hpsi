"""Validate a spec-310 minimal-artifact manifest. Does NOT approve G0.

Pre-registered failure: manifest is invalid if any required field is
missing, hashes are not sha256 hex, thresholds/hardware/prompts/seeds are
not declared up front, or the artifact is flagged synthetic/analytic.
Strict types: thresholds finite positive numbers (no bool/NaN/inf),
seeds ints (no bool), prompts/tensor_inventory non-empty lists of
non-empty strings, unknown keys rejected (typo cannot hide a flag).
"""
from __future__ import annotations
import math, re
REQUIRED=("source_checkpoint_hash","conversion_command","container_hash",
 "tensor_inventory","baseline","thresholds","hardware","prompts","seeds")
ALLOWED=set(REQUIRED)|{"synthetic","analytic"}
def validate(m):
    errors=[]
    if not isinstance(m,dict): return ["manifest must be an object"]
    for k in m:
        if k not in ALLOWED: errors.append(f"unknown {k}")
    for k in REQUIRED:
        if k not in m or m[k] in (None,"",[],{}): errors.append(f"missing {k}")
    for k in ("source_checkpoint_hash","container_hash"):
        if k in m and not re.fullmatch(r"[0-9a-f]{64}",str(m[k])): errors.append(f"{k} not sha256")
    if m.get("synthetic") or m.get("analytic"): errors.append("synthetic/analytic artifact")
    for k in ("prompts","tensor_inventory"):
        v=m.get(k)
        if v is not None and not (isinstance(v,list) and v and
                all(isinstance(x,str) and x.strip() for x in v)):
            errors.append(f"{k} must be non-empty list of non-empty strings")
    seeds=m.get("seeds")
    if seeds is not None and not (isinstance(seeds,list) and seeds and
            all(isinstance(x,int) and not isinstance(x,bool) for x in seeds)):
        errors.append("seeds must be non-empty list of ints")
    t=m.get("thresholds") or {}
    if not isinstance(t,dict): errors.append("thresholds must be an object"); t={}
    for k in ("perplexity_tolerance","throughput_budget","memory_budget"):
        if k not in t: errors.append(f"missing thresholds.{k}")
        elif isinstance(t[k],bool) or not isinstance(t[k],(int,float)) \
                or not math.isfinite(t[k]) or t[k]<=0:
            errors.append(f"thresholds.{k} must be finite positive number")
    return errors
