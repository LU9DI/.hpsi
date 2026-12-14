"""Cycle: top-12 joint-CAL allocation over ALL 24 linears >=3.0x (not G0).
Prior: 2.905x PASSOU +4.398% (QKV-only, veto L3<7, top-16 joint CAL).
Need +409600B saving. Pool widened: QKV candidates reused from
predictive_alloc29c.json + new @3 L0-L2 (veto L3<7 kept); non-QKV
18 linears stages {3,4,5,6} (base @5; saving/predicted-delta are
incremental vs base @5, single-tensor CAL512 delta-NLL vs fp16).
Exact DP top-12 by additive predicted delta, saving in [needed,
needed+262144]; each evaluated JOINTLY on CAL512 (dense=0 kernel);
winner=min joint CAL NLL (tie larger saving, lexicographic stages).
cal!=eval, eval touched once, winner only. Thresholds fixed BEFORE
running (committed before execution): PASSOU iff eval PPL degradation
<=5% AND compression >=3.0x AND dense=0 AND batch-1 kernel
tracemalloc peak < largest coded tensor whole fp16 bytes. 70M only;
PASS does not approve G0. No download; fixture SHA verified by loader.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time, tracemalloc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi import codec
from hpsi.experimental_pipeline import (
    EncodedModel, ExperimentalModel, encode_model, input_fingerprint,
    linear_names, load_encoded, residual_names, write_encoded)
from predictive_alloc import verdict

MAX_DEGRADATION, MIN_COMPRESSION, TOP_K = 0.05, 3.0, 12
SAVING_WINDOW, L3_MIN_STAGES = 262144, 7
NON_QKV_STAGES = (3, 4, 5, 6)


def top_k_dp(options_by_name, needed, k=TOP_K, window=SAVING_WINDOW):
    """Exact DP keeping k best (pred, stages-tuple) per saving state,
    Pareto-pruned; returns top-k feasible by additive predicted delta."""
    names = sorted(options_by_name)
    l3_idx = names.index("gpt_neox.layers.3.attention.query_key_value.weight")
    dp = {0: [(0.0, ())]}
    for name in names:
        new = {}
        for saving, entries in dp.items():
            for o in options_by_name[name]:
                ns = saving + int(o["saving_bytes"])
                if ns > needed + window:
                    continue
                lst = new.setdefault(ns, [])
                for pred, stages in entries:
                    lst.append((pred + float(o["predicted_delta"]),
                                stages + (int(o["stages"]),)))
        for ns in new:  # per-saving top-k is exact for final top-k
            new[ns] = sorted(set(new[ns]))[:k]
        dp = new
    combos = []
    for saving, entries in dp.items():
        if saving >= needed:
            for pred, stages in entries:
                if stages[l3_idx] >= L3_MIN_STAGES:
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
        Path(__file__).parent / "results/predictive_alloc30.json"))
    ap.add_argument("--container-out", default=str(
        Path.home() / "workspace/.hpsi-checkpoint"
        / "hpsi-predictive-alloc30.hpsi"))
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
                       / "predictive_alloc29c.json").read_text())
    assert prev["inputs"]["calibration"]["token_ids_sha256"] == \
        input_fingerprint(F.CAL, cal)["token_ids_sha256"]
    options, reps = {}, {}

    def train(name, stages):
        key = (name, stages)
        if key not in reps:
            reps[key] = codec.train_scaled_additive(
                W[name], stages, group=128, moments=moments.get(name),
                sample_size=F.SAMPLE_SIZE, iterations=F.ITERATIONS,
                init="kmeans++")
        return reps[key]

    def delta_of(name, rep):
        w1 = dict(W); w1[name] = codec.decode_scaled_additive_reference(rep)
        return float(F.ppl(w1, cal)[1] - cal_nll)

    for o in prev["candidates"]:  # QKV, saving vs fp16, delta vs fp16
        options.setdefault(o["name"], []).append(o)
    for layer in (0, 1, 2):  # new QKV @3 early layers
        name = residual_names(6)[layer]
        rep = train(name, 3)
        options[name].append(dict(
            name=name, stages=3, predicted_delta=delta_of(name, rep),
            saving_bytes=int(W[name].size * 2 - rep.artifact_bytes),
            artifact_bytes=int(rep.artifact_bytes)))
        print("qkv@3", layer, options[name][-1], flush=True)
    qkv = set(residual_names(6))
    for name in linear_names(6):
        if name in qkv:
            continue
        base_rep = base.reps[name]
        assert base_rep.stages == 5
        d5 = delta_of(name, base_rep)
        reps[(name, 5)] = base_rep
        opts = []
        for stages in NON_QKV_STAGES:
            if stages == 5:
                opts.append(dict(name=name, stages=5, predicted_delta=0.0,
                                 saving_bytes=0,
                                 artifact_bytes=int(base_rep.artifact_bytes),
                                 delta_vs_fp16=d5))
                continue
            rep = train(name, stages)
            d = delta_of(name, rep)
            opts.append(dict(
                name=name, stages=stages, predicted_delta=float(d - d5),
                saving_bytes=int(base_rep.artifact_bytes
                                 - rep.artifact_bytes),
                artifact_bytes=int(rep.artifact_bytes), delta_vs_fp16=d))
            print("cand", name, stages, round(d - d5, 6),
                  opts[-1]["saving_bytes"], flush=True)
        options[name] = opts
    names = sorted(options)
    fp16_linears = sum(W[n].size for n in linear_names(6)) * 2
    budget = int(fp16_linears / MIN_COMPRESSION)
    needed = base.linears_payload_bytes - budget
    cands = top_k_dp(options, needed)
    print("needed", needed, "topk",
          [tuple(s["stages"] for s in c["selected"]) for c in cands],
          flush=True)
    for c in cands:  # train any reused QKV reps not yet trained
        for s in c["selected"]:
            if (s["name"], s["stages"]) not in reps:
                train(s["name"], s["stages"])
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
        print("joint", rank, tuple(chosen[n] for n in names),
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
    r = dict(experiment="top-12 joint-CAL exact-DP allocation all-24-linears "
                        "veto L3<7 >=3.0x, CAL512, pythia-70m, not G0",
             thresholds=dict(max_ppl_degradation=MAX_DEGRADATION,
                             min_linears_compression=MIN_COMPRESSION,
                             saving_window_bytes=SAVING_WINDOW,
                             top_k=TOP_K, l3_min_stages=L3_MIN_STAGES,
                             non_qkv_stages=list(NON_QKV_STAGES),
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
