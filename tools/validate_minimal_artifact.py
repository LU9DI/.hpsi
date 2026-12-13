"""Validate a spec-310 minimal-artifact manifest. Does NOT approve G0.

Pre-registered failure: manifest is invalid if any required field is
missing, hashes are not sha256 hex, thresholds/hardware/prompts/seeds are
not declared up front, or the artifact is flagged synthetic/analytic.
Strict types: thresholds finite positive numbers (no bool/NaN/inf),
seeds ints (no bool), prompts/tensor_inventory non-empty lists of
non-empty strings, unknown keys rejected (typo cannot hide a flag). Rodada 15: string
fields must be non-empty strings, hashes strings (not 64-digit ints),
thresholds reject unknown keys, prompts/inventory/seeds reject
duplicates, synthetic/analytic must be bool if present. Rodada 17: container_hash
must differ from source_checkpoint_hash (identical bytes = no conversion).
Rodada 21: seeds must be in [0, 2**31) (portable RNG range). Rodada 23: prompts/seeds <=10000, tensor_inventory <=100000 entries (validate() direct, not only 1MB CLI). Rodada 24: string fields/entries length-capped (command/baseline/hardware/prompts <=10000 chars, inventory <=1000). Rodada 25: prompts/inventory duplicates judged after NFC normalization. Rodada 26: tensor_inventory entries must be relative, no .. (path traversal). Rodada 27: zero-width/format chars (U+200B-200F, U+2060) rejected. Rodada 28: inventory entries canonical relative paths (no empty/./drive/backslash segments). Rodada 29: string/list fields must be NFC (decomposed forms spoof canonical identity). Rodada 30: prompts canonical, no surrounding whitespace. Rodada 31: string fields canonical likewise. Rodada 32: lone surrogates rejected (not Unicode scalars; unencodable identity). Rodada 33: Unicode noncharacters rejected likewise. Rodada 22: unicode bidi/format controls (U+202A-202E, U+2066-2069, U+FEFF) in string/list fields rejected (log spoofing).
Rodada 20: control characters in string/list fields rejected
(terminal/log injection via manifest). Rodada 18: manifest JSON is parsed strict -- duplicate keys at any level
(a later "synthetic":false hiding an earlier true) and NaN/Infinity
constants are rejected; CLI exits non-zero on any error (fail-closed).
"""
from __future__ import annotations
import json, math, os, re, sys, unicodedata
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
        if k in m and not (isinstance(m[k],str) and re.fullmatch(r"[0-9a-f]{64}",m[k])):
            errors.append(f"{k} not sha256")
    if isinstance(m.get("source_checkpoint_hash"),str) and m.get("source_checkpoint_hash")==m.get("container_hash"):
        errors.append("container_hash equals source_checkpoint_hash (no conversion)")
    for k in ("conversion_command","baseline","hardware"):
        if k in m and not (isinstance(m[k],str) and m[k].strip() and m[k]==m[k].strip()
                and unicodedata.is_normalized("NFC",m[k]) and not any(ord(c)<32 or ord(c)==127 or 0x202a<=ord(c)<=0x202e or 0x2066<=ord(c)<=0x2069 or ord(c)==0xfeff or 0x200b<=ord(c)<=0x200f or ord(c)==0x2060 or 0xd800<=ord(c)<=0xdfff or 0xfdd0<=ord(c)<=0xfdef or ord(c) in (0xfffe,0xffff) for c in m[k])):
            errors.append(f"{k} must be non-empty string without control chars")
    for k in ("synthetic","analytic"):
        if k in m and not isinstance(m[k],bool):
            errors.append(f"{k} must be bool")
    if m.get("synthetic") is True or m.get("analytic") is True:
        errors.append("synthetic/analytic artifact")
    for k in ("prompts","tensor_inventory"):
        v=m.get(k)
        if v is not None and not (isinstance(v,list) and v and
                all(isinstance(x,str) and x.strip() and (k!="prompts" or x==x.strip()) and unicodedata.is_normalized("NFC",x) and not any(ord(c)<32 or ord(c)==127 or 0x202a<=ord(c)<=0x202e or 0x2066<=ord(c)<=0x2069 or ord(c)==0xfeff or 0x200b<=ord(c)<=0x200f or ord(c)==0x2060 or 0xd800<=ord(c)<=0xdfff or 0xfdd0<=ord(c)<=0xfdef or ord(c) in (0xfffe,0xffff) for c in x) for x in v)):
            errors.append(f"{k} must be non-empty list of non-empty strings")
        elif isinstance(v,list) and len({unicodedata.normalize("NFC",x.strip()) for x in v})!=len(v):
            errors.append(f"{k} must not contain duplicates")
    for k,cap in (("prompts",10000),("tensor_inventory",100000)):
        if isinstance(m.get(k),list) and len(m[k])>cap: errors.append(f"{k} exceeds {cap} entries")
    for k in ("conversion_command","baseline","hardware"):
        if isinstance(m.get(k),str) and len(m[k])>10000: errors.append(f"{k} exceeds 10000 chars")
    for k,cap in (("prompts",10000),("tensor_inventory",1000)):
        if isinstance(m.get(k),list) and any(isinstance(x,str) and len(x)>cap for x in m[k]):
            errors.append(f"{k} entry exceeds {cap} chars")
    inv=m.get("tensor_inventory")
    if isinstance(inv,list) and any(isinstance(x,str) and (x!=x.strip() or "\\" in x or re.match(r"^[A-Za-z]:",x) or any(s in ("",".","..") for s in x.split("/"))) for x in inv):
        errors.append("tensor_inventory entries must be canonical relative names without ..")
    seeds=m.get("seeds")
    if isinstance(seeds,list) and len(seeds)>10000: errors.append("seeds exceeds 10000 entries")
    if seeds is not None and not (isinstance(seeds,list) and seeds and
            all(isinstance(x,int) and not isinstance(x,bool) and 0<=x<2**31 for x in seeds)):
        errors.append("seeds must be non-empty list of ints in [0, 2**31)")
    elif isinstance(seeds,list) and len(set(seeds))!=len(seeds):
        errors.append("seeds must not contain duplicates")
    t=m.get("thresholds") or {}
    if not isinstance(t,dict): errors.append("thresholds must be an object"); t={}
    for k in t:
        if k not in ("perplexity_tolerance","throughput_budget","memory_budget"):
            errors.append(f"unknown thresholds.{k}")
    for k in ("perplexity_tolerance","throughput_budget","memory_budget"):
        if k not in t: errors.append(f"missing thresholds.{k}")
        elif isinstance(t[k],bool) or not isinstance(t[k],(int,float)) \
                or not math.isfinite(t[k]) or t[k]<=0:
            errors.append(f"thresholds.{k} must be finite positive number")
    return errors

def _no_dup(pairs):
    out={}
    for k,val in pairs:
        if k in out: raise ValueError(f"duplicate key {k!r}")
        out[k]=val
    return out
def loads(text):
    """Strict JSON: duplicate keys / NaN / Infinity raise ValueError."""
    def bad_const(c): raise ValueError(f"invalid constant {c}")
    return json.loads(text,object_pairs_hook=_no_dup,parse_constant=bad_const)
def main(argv=None):
    argv=sys.argv[1:] if argv is None else argv
    if len(argv)!=1:
        print("usage: validate_minimal_artifact.py MANIFEST.json",file=sys.stderr); return 2
    try:
        # Rodada 19: manifest read is bounded + no-follow; a planted
        # symlink/oversized file fails closed instead of being followed.
        fd=os.open(argv[0],os.O_RDONLY|getattr(os,"O_NOFOLLOW",0))
        try:
            raw=os.read(fd,1_000_001)
            if len(raw)>1_000_000: raise ValueError("manifest too large")
        finally: os.close(fd)
        manifest=loads(raw.decode("utf-8"))
    except (OSError,ValueError,UnicodeDecodeError) as e:
        print(f"invalid manifest: {e}",file=sys.stderr); return 1
    errors=validate(manifest)
    for e in errors: print(e,file=sys.stderr)
    if errors: return 1
    print("manifest valid (spec 310 only; G0 NOT approved)"); return 0
if __name__=="__main__": raise SystemExit(main())
