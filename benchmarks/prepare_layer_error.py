"""Prepare (never download) the pythia-70m layer-error probe run.

Pre-registered: FAIL/exit 2 if the fixture is absent, wrong size, or wrong
SHA-256 -- the probe must not run on an unverified artifact, and nothing
here downloads anything. On success prints the exact probe command.
Fixture stays outside Git. This approves nothing; not G0.
Usage: python3 benchmarks/prepare_layer_error.py --model-file PATH --tokenizer-file PATH
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import feature027 as F

def check(model, tokenizer):
    """Return (ok, report dict); pure checks, no download, no mutation."""
    m,t=Path(model),Path(tokenizer); rep={"model":str(m),"tokenizer":str(t),
        "expected_size":F.EXPECTED_SIZE,"expected_sha256":F.EXPECTED_SHA256}
    if not m.is_file(): rep["error"]="model fixture absent (not downloaded)"; return False,rep
    rep["size"]=m.stat().st_size
    if rep["size"]!=F.EXPECTED_SIZE: rep["error"]="model size mismatch"; return False,rep
    h=hashlib.sha256()
    with m.open("rb") as fh:
        for chunk in iter(lambda:fh.read(1<<20),b""): h.update(chunk)
    rep["sha256"]=h.hexdigest()
    if rep["sha256"]!=F.EXPECTED_SHA256: rep["error"]="model sha256 mismatch"; return False,rep
    if not t.is_file(): rep["error"]="tokenizer absent (not downloaded)"; return False,rep
    try: tok=json.loads(t.read_text())
    except (OSError,ValueError) as e: rep["error"]=f"tokenizer not JSON: {e}"; return False,rep
    if not isinstance(tok.get("model",{}).get("vocab"),dict) or not tok["model"]["vocab"]:
        rep["error"]="tokenizer vocab missing"; return False,rep
    rep["vocab_size"]=len(tok["model"]["vocab"])
    rep["command"]=(f"python3 benchmarks/layer_error_probe.py --model-file {m} "
                    f"--tokenizer-file {t}")
    return True,rep
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--model-file",required=True)
    ap.add_argument("--tokenizer-file",required=True); a=ap.parse_args()
    ok,rep=check(a.model_file,a.tokenizer_file)
    print(json.dumps(rep,indent=2)); return 0 if ok else 2
if __name__=="__main__": raise SystemExit(main())
