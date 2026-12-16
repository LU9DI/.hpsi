"""Reconstruct alloc34 winner -> alloc39 container (2026-12-15).

The alloc34 top-48 search is already recorded; re-running it on this
shared VM takes hours and selects nothing new. This trains only the
recorded winner allocation with the exact alloc34 training call and
verifies compression/ppl against the recorded alloc34/alloc39
numbers; any mismatch aborts (full chain then required). Selection
is not repeated and no eval slice is used for choosing anything.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi import codec
from hpsi.experimental_pipeline import (
    EncodedModel, linear_names, load_encoded, write_encoded)
from pipeline_stability import CAL_B

CK = Path.home() / "workspace/.hpsi-checkpoint"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    a = ap.parse_args()
    t0 = time.perf_counter()
    W = F.load_weights(a.model_file)
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    cal = np.array(encode(F.CAL)[:512])
    cal_b = np.array(encode(CAL_B)[:512])
    ids = np.array(encode(F.EVAL)[:512])
    base = load_encoded(str(CK / "hpsi-stability-cal_a_cooking_city.hpsi"))
    cap = {}
    F.forward(W, cal, capture=cap)
    moments = {k: codec.diagonal_moments(v) for k, v in cap.items()}
    rec34 = json.loads((Path(__file__).parent
                        / "results/predictive_alloc34.json").read_text())
    winner = min(rec34["top_k_joint_cal"],
                 key=lambda c: (c["joint_mean_cal_nll"],
                                -c["saving_bytes"],
                                tuple(s["stages"]
                                      for s in c["selected"])))
    chosen = {s["name"]: s["stages"] for s in winner["selected"]}
    reps = {}
    for name in sorted(chosen):
        reps[name] = codec.train_scaled_additive(
            W[name], chosen[name], group=128, moments=moments.get(name),
            sample_size=F.SAMPLE_SIZE, iterations=F.ITERATIONS,
            init="kmeans++")
        print("trained", name, chosen[name],
              round(time.perf_counter() - t0), flush=True)
    encoded = EncodedModel(
        reps={**base.reps, **reps},
        raw={n: arr.astype(np.float16) for n, arr in base.raw.items()
             if n not in chosen},
        layers=6, residual=())
    out34 = str(CK / "hpsi-predictive-alloc34.hpsi")
    write_encoded(out34, encoded)
    model = load_encoded(out34)
    fp16_linears = sum(W[n].size for n in linear_names(6)) * 2
    compression = fp16_linears / model.linears_payload_bytes
    _, cal_nll = model.perplexity(cal)
    _, cal_b_nll = model.perplexity(cal_b)
    fp16_ppl, _ = F.ppl(W, ids)
    ppl, _ = model.perplexity(ids)
    deg = ppl / fp16_ppl - 1
    checks = dict(
        compression_match=abs(compression - rec34["compression"]) < 1e-9,
        ppl_deg_match=abs(deg - rec34["ppl_degradation"]) < 1e-9,
        joint_cal_match=abs(cal_nll - winner["joint_cal_nll"]) < 1e-9,
        joint_cal_b_match=abs(cal_b_nll
                              - winner["joint_cal_b_nll"]) < 1e-9)
    print(json.dumps(dict(compression=compression, ppl_deg=deg,
                          cal_nll=cal_nll, cal_b_nll=cal_b_nll,
                          checks=checks,
                          seconds=time.perf_counter() - t0)), flush=True)
    if not all(checks.values()):
        print("RECONSTRUCTION MISMATCH - abort", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
