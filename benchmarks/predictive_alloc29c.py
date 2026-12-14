"""Cycle: top-K joint-CAL allocation >=2.9x, veto L3<7 (not G0).
Prior: @4 DP FALHOU 2.905x/+7.556% (L0@4 L1@4 L2@5 L3@6 L4@8 L5@7;
additive pred +0.648% missed joint interaction). Here: exact search
over same candidates (reused from predictive_alloc29b.json, same
fixture/CAL512) with L3 stages>=7 veto, saving in [needed,
needed+262144]; top-K=16 by additive predicted delta are each
evaluated JOINTLY on CAL512 (full encoded model: pipeline base +
all 6 QKV reps, dense=0 kernel path); winner = min joint CAL NLL
(tie: larger saving, then lexicographic stages). Reps retrained
deterministically. cal!=eval, eval touched once, winner only.
Thresholds fixed BEFORE running (committed before execution):
PASSOU iff eval PPL degradation <=5% AND compression >=2.9x AND
dense=0 AND batch-1 kernel tracemalloc peak < largest coded tensor
whole fp16 bytes. 70M only; PASS does not approve G0. No download.
"""
from __future__ import annotations
import argparse, hashlib, itertools, json, sys, time, tracemalloc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi import codec
from hpsi.experimental_pipeline import (
    EncodedModel, ExperimentalModel, encode_model, input_fingerprint,
    linear_names, load_encoded, residual_names, write_encoded)
from predictive_alloc import verdict

MAX_DEGRADATION, MIN_COMPRESSION, TOP_K = 0.05, 2.9, 16
SAVING_WINDOW, L3_MIN_STAGES = 262144, 7


def top_k(options_by_name, needed, k=TOP_K, window=SAVING_WINDOW):
    """Exact enumeration (=DP optimum set): veto L3<7, saving window,
    ranked by additive predicted delta, tie larger saving/lexicographic."""
    names = sorted(options_by_name)
    combos = []
    for opts in itertools.product(*(options_by_name[n] for n in names)):
        stages = tuple(int(o["stages"]) for o in opts)
        if stages[3] < L3_MIN_STAGES:
            continue
        saving = sum(int(o["saving_bytes"]) for o in opts)
        if not needed <= saving <= needed + window:
            continue
        pred = sum(float(o["predicted_delta"]) for o in opts)
        combos.append((pred, -saving, stages))
    combos.sort()
    if len(combos) < k:
        raise ValueError(f"only {len(combos)} feasible allocations")
    return [dict(selected=[dict(name=n, stages=s)
                            for n, s in zip(names, stages)],
                 saving_bytes=int(-neg), predicted_delta=float(pred))
            for pred, neg, stages in combos[:k]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    ap.add_argument("--container-in", default=str(
        Path.home() / "workspace/.hpsi-checkpoint"
        / "hpsi-stability-cal_a_cooking_city.hpsi"))
    ap.add_argument("--result-out", default=str(
        Path(__file__).parent / "results/predictive_alloc29c.json"))
    ap.add_argument("--container-out", default=str(
        Path.home() / "workspace/.hpsi-checkpoint"
        / "hpsi-predictive-alloc29c.hpsi"))
    a = ap.parse_args()
    W = F.load_weights(a.model_file)
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    cal = np.array(encode(F.CAL)[:512]); ids = np.array(encode(F.EVAL)[:512])
    assert hashlib.sha256(F.CAL.encode()).hexdigest() != \
        hashlib.sha256(F.EVAL.encode()).hexdigest()
    if Path(a.container_in).exists():
        base = load_encoded(a.container_in)
        assert set(base.residual) == set(residual_names(6))
    else:
        write_encoded(a.container_in, encode_model(W, cal))
        base = load_encoded(a.container_in)
    cap = {}; F.forward(W, cal, capture=cap)
    moments = {k: codec.diagonal_moments(v) for k, v in cap.items()}
    _, cal_nll = F.ppl(W, cal)
    prev = json.loads((Path(__file__).parent / "results"
                       / "predictive_alloc29b.json").read_text())
    assert prev["inputs"]["calibration"]["token_ids_sha256"] == \
        input_fingerprint(F.CAL, cal)["token_ids_sha256"]
    options = {}
    for o in prev["candidates"]:
        options.setdefault(o["name"], []).append(o)
    for opts in options.values():
        opts.sort(key=lambda o: o["stages"])
    fp16_linears = sum(W[n].size for n in linear_names(6)) * 2
    budget = int(fp16_linears / MIN_COMPRESSION)
    needed = base.linears_payload_bytes - budget
    cands = top_k(options, needed)
    print("topk", [tuple(s["stages"] for s in c["selected"])
                   for c in cands], flush=True)
    reps = {}
    for c in cands:
        for s in c["selected"]:
            key = (s["name"], s["stages"])
            if key not in reps:
                reps[key] = codec.train_scaled_additive(
                    W[s["name"]], s["stages"], group=128,
                    moments=moments.get(s["name"]),
                    sample_size=F.SAMPLE_SIZE, iterations=F.ITERATIONS,
                    init="kmeans++")
                print("trained", key, flush=True)
    _, base_cal_nll = base.perplexity(cal)
    print("base_cal_nll", base_cal_nll, flush=True)
    for rank, c in enumerate(cands):
        chosen = {s["name"]: s["stages"] for s in c["selected"]}
        joint = ExperimentalModel(
            reps={**base.reps,
                  **{n: reps[(n, s)] for n, s in chosen.items()}},
            raw={n: arr for n, arr in base.raw.items()
                 if n not in chosen},
            layers=6, manifest={}, residual=())
        c["rank_additive"] = rank
        c["joint_cal_ppl"], c["joint_cal_nll"] = joint.perplexity(cal)
        c["joint_delta_vs_base_cal"] = c["joint_cal_nll"] - base_cal_nll
        c["interaction_gap"] = (c["joint_delta_vs_base_cal"]
                                - c["predicted_delta"])
        c["joint_dense_bytes"] = int(
            joint.stats.dense_weight_bytes_materialized)
        print("joint", rank, tuple(chosen.values()),
              round(c["joint_cal_nll"], 6),
              round(c["interaction_gap"], 6), flush=True)
    sel = min(cands, key=lambda c: (c["joint_cal_nll"],
                                    -c["saving_bytes"],
                                    tuple(s["stages"]
                                          for s in c["selected"])))
    print("winner", sel, flush=True)
    chosen = {s["name"]: s["stages"] for s in sel["selected"]}
    encoded = EncodedModel(
        reps={**base.reps,
              **{n: reps[(n, s)] for n, s in chosen.items()}},
        raw={n: arr.astype(np.float16) for n, arr in base.raw.items()
             if n not in chosen},
        layers=6, residual=())
    write_encoded(a.container_out, encoded)
    model = load_encoded(a.container_out)
    fp16_ppl, _ = F.ppl(W, ids)
    t = time.perf_counter(); ppl, nll = model.perplexity(ids)
    inference_s = time.perf_counter() - t
    compression = fp16_linears / model.linears_payload_bytes
    probe = max(model.reps, key=lambda n: int(np.prod(model.reps[n].shape)))
    stats = codec.KernelStats()
    tracemalloc.start()
    codec.scaled_additive_kernel(
        np.zeros((1, model.reps[probe].shape[1]), np.float32),
        model.reps[probe], stats)
    peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    whole = int(np.prod(model.reps[probe].shape)) * 2
    dense = int(model.stats.dense_weight_bytes_materialized)
    deg, checks, passed = verdict(fp16_ppl, ppl, compression, dense,
                                  int(peak), whole, MIN_COMPRESSION)
    r = dict(experiment="top-16 joint-CAL exact allocation veto L3<7 "
                        ">=2.9x QKV on pipeline, CAL512, pythia-70m, "
                        "not G0",
             thresholds=dict(max_ppl_degradation=MAX_DEGRADATION,
                             min_linears_compression=MIN_COMPRESSION,
                             saving_window_bytes=SAVING_WINDOW,
                             top_k=TOP_K, l3_min_stages=L3_MIN_STAGES,
                             selection="min joint CAL NLL among top-K",
                             no_dense="dense_bytes==0",
                             allocation="tracemalloc peak < whole fp16"),
             inputs=dict(calibration=input_fingerprint(F.CAL, cal),
                         evaluation=input_fingerprint(F.EVAL, ids)),
             fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
             candidates=[o for opts in options.values() for o in opts],
             base_payload_bytes=base.linears_payload_bytes,
             base_cal_nll=base_cal_nll, fp16_cal_nll=float(cal_nll),
             budget_bytes=budget, needed_saving_bytes=int(needed),
             top_k_joint_cal=cands, selection=sel,
             residual=list(model.residual),
             fp16_ppl=fp16_ppl, ppl=ppl, nll=nll, ppl_degradation=deg,
             compression=compression,
             linears_payload_bytes=model.linears_payload_bytes,
             container_bytes=model.container_bytes,
             dense_bytes_materialized=dense,
             allocation_probe=dict(tensor=probe, kernel_peak_bytes=int(peak),
                                   whole_fp16_bytes=whole,
                                   dense_bytes=int(
                                       stats.dense_weight_bytes_materialized)),
             inference_s_512_tokens=inference_s, checks=checks,
             verdict="PASSOU" if passed else "FALHOU")
    Path(a.result_out).write_text(json.dumps(r, indent=2) + "\n")
    print(json.dumps({k: r[k] for k in ("selection", "ppl_degradation",
                                        "compression", "checks",
                                        "verdict")}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
