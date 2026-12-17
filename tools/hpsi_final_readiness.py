#!/usr/bin/env python3
"""Single readiness verifier: event log is source of truth.

Projector reduces the append-only hash-chained log to gate states.
verify-chain fails closed on tamper/reorder/delete/duplicate/flip.
G9 is technically PASS_WITH_RESTRICTIONS in the scoped whole-model
objective test; FINAL_GO is BLOCKED unless an OWNER_FINAL_GO event
exists (none does).
"""
import hashlib, json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
LOG = ROOT / "docs/gates/event-log.jsonl"
RESTRICTIONS = ROOT / "docs/gates/restrictions.json"
WORKFLOW_SHA = "6d184c5645ebd5c9c2c0e0ffab58c3a308ab6096892ffa7e89f60c404abdc2ee"

class ReadinessError(ValueError): pass

def load_events(path=LOG):
    events=[]
    for line in pathlib.Path(path).read_text().splitlines():
        if line.strip(): events.append(json.loads(line))
    return events

def verify_chain(events, root=ROOT):
    prev="0"*64
    for i,e in enumerate(events,1):
        if e.get("seq") != i: raise ReadinessError(f"seq drift at {i}")
        if e.get("prev_hash") != prev: raise ReadinessError(f"prev_hash drift at {i}")
        body={k:e[k] for k in ("seq","type","payload","prev_hash")}
        digest=hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if e.get("hash") != digest: raise ReadinessError(f"hash drift at {i}")
        prev=e["hash"]
        ev=e["payload"].get("evidence","")
        if ev.startswith("docs/") and not (root/ev).exists():
            raise ReadinessError(f"missing evidence {ev}")
    return prev

def project(events):
    state={}
    for e in events:
        p=e["payload"]
        if e["type"] in ("GATE_APPROVED","DECISION","GATE_REOPENED","CI_GREEN","FIXTURE_STATE"):
            state[p["gate"]]=p["state"]
        elif e["type"]=="STATE_RECONCILED":
            if p["final_go"] is not False: raise ReadinessError("final_go flip refused")
            state["G0"]=p["g0_historical"]; state["G9"]=p["g9"]
            state["FIXTURE_PRESENCE"]=p["fixture_presence"]
        elif e["type"]=="OWNER_FINAL_GO":
            state["FINAL_GO"]="APPROVED"
        elif e["type"]=="GATE_INVALIDATED":
            state[p["gate"]]="INVALIDATED_RERUN_REQUIRED"
    state.setdefault("FINAL_GO","BLOCKED")
    return state

def verify(root=ROOT):
    events=load_events(root/"docs/gates/event-log.jsonl")
    verify_chain(events, root)
    state=project(events)
    wf=root/"docs/ci/tests.yml"
    if hashlib.sha256(wf.read_bytes()).hexdigest() != WORKFLOW_SHA:
        raise ReadinessError("workflow source drift")
    installed=root/".github/workflows/tests.yml"
    if installed.exists() and installed.read_bytes() != wf.read_bytes():
        raise ReadinessError("installed workflow drift")
    reg=json.loads((root/"docs/gates/restrictions.json").read_text())
    ids=[r["id"] for r in reg["restrictions"]]
    if len(ids)!=len(set(ids)): raise ReadinessError("duplicate restriction")
    for r in reg["restrictions"]:
        if not all(r.get(k) for k in ("id","gate","severity","evidence","owner","closure","state")):
            raise ReadinessError(f"restriction incomplete {r.get('id')}")
    if state["G0"]!="PASS" or state["G9"]!="PASS_WITH_RESTRICTIONS":
        raise ReadinessError("reconciled state drift")
    if state["FINAL_GO"]!="BLOCKED":
        raise ReadinessError("FINAL_GO must stay BLOCKED without OWNER_FINAL_GO")
    return state

if __name__=="__main__":
    try: s=verify()
    except Exception as exc: print(f"FAIL: {exc}"); sys.exit(1)
    for k in ("G0","G1","G2-G7","G8","R-2","CI","FIXTURE_REPRODUCTION","G9"):
        print(f"{k}: {s.get(k,'UNKNOWN')}")
    print(f"FINAL_GO: {s['FINAL_GO']}")
