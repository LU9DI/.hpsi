"""Cycle: pooled tempered moments, regularized top-12 >=3.3x.
Prior alloc32 PASSOU 3.206x/+4.828% (margin 0.172pp, thin). New
mechanism (not just raising target): reps trained with diagonal moments
pooled over CAL_A512+CAL_B512 (1024 cal tokens, disjoint from eval)
and moments_power=0.5 tempering (codec doc: raw moments span orders of
magnitude and capture training; 0.5 measured better), vs alloc32
CAL_A-only power=1.0. Same restricted pool QKV{4..7} non-QKV{4..6}
veto L3<7 (expanded pool alloc30 FALHOU 6.041% despite predicted
gain: interaction/overfit), candidates reused from
predictive_alloc30.json for DP ranking only, top-12 additive exact DP
(window +262144), winner=min mean joint NLL CAL_A+CAL_B. cal!=eval,
eval touched once, winner only. Thresholds fixed BEFORE running
(committed before execution): PASSOU iff eval PPL degradation <=5%
AND compression >=3.3x AND dense=0 AND batch-1 kernel tracemalloc
peak < largest coded tensor whole fp16 bytes. 70M only; PASS does
not approve G0. No download.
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
from pipeline_stability import CAL_B

MAX_DEGRADATION, MIN_COMPRESSION, TOP_K = 0.05, 3.3, 12
MOMENTS_POWER = 0.5
SAVING_WINDOW, L3_MIN_STAGES = 262144, 7
NON_QKV_STAGES = (4, 5, 6)
QKV_STAGES = (4, 5, 6, 7)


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
        Path(__file__).parent / "results/predictive_alloc33.json"))
    ap.add_argument("--container-out", default=str(
        Path.home() / "workspace/.hpsi-checkpoint"
        / "hpsi-predictive-alloc33.hpsi"))
    a = ap.parse_args()
    W = F.load_weights(a.model_file)
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    cal = np.array(encode(F.CAL)[:512]); ids = np.array(encode(F.EVAL)[:512])
    cal_b = np.array(encode(CAL_B)[:512])
    assert len(cal_b) == 512
    assert hashlib.sha256(CAL_B.encode()).hexdigest() != \
        hashlib.sha256(F.EVAL.encode()).hexdigest()
    assert hashlib.sha256(F.CAL.encode()).hexdigest() != \
        hashlib.sha256(F.EVAL.encode()).hexdigest()
    if Path(a.container_in).exists():
        base = load_encoded(a.container_in)
        assert set(base.residual) == set(residual_names(6))
    else:
        write_encoded(a.container_in, encode_model(W, cal))
        base = load_encoded(a.container_in)
    cap_a, cap_b = {}, {}
    F.forward(W, cal, capture=cap_a); F.forward(W, cal_b, capture=cap_b)
    assert set(cap_a) == set(cap_b)
    moments = {k: codec.diagonal_moments(
        np.concatenate([cap_a[k], cap_b[k]], axis=0)) for k in cap_a}
    _, cal_nll = F.ppl(W, cal)
    prev = json.loads((Path(__file__).parent / "results"
                       / "predictive_alloc30.json").read_text())
    assert prev["inputs"]["calibration"]["token_ids_sha256"] == \
        input_fingerprint(F.CAL, cal)["token_ids_sha256"]
    options, reps = {}, {}

    def train(name, stages):
        key = (name, stages)
        if key not in reps:
            reps[key] = codec.train_scaled_additive(
                W[name], stages, group=128, moments=moments.get(name),
                moments_power=MOMENTS_POWER,
                sample_size=F.SAMPLE_SIZE, iterations=F.ITERATIONS,
                init="kmeans++")
        return reps[key]

    assert set(linear_names(6)) <= set(moments)
    qkv = set(residual_names(6))
    for o in prev["candidates"]:
        allowed = QKV_STAGES if o["name"] in qkv else NON_QKV_STAGES
        if o["stages"] in allowed:
            options.setdefault(o["name"], []).append(o)
    assert set(options) == set(linear_names(6))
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
    _, base_cal_b_nll = base.perplexity(cal_b)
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
        c["joint_cal_b_ppl"], c["joint_cal_b_nll"] = joint.perplexity(cal_b)
        c["joint_mean_cal_nll"] = 0.5 * (c["joint_cal_nll"]
                                         + c["joint_cal_b_nll"])
        c["joint_delta_vs_base_cal"] = c["joint_cal_nll"] - base_cal_nll
        c["interaction_gap"] = (c["joint_delta_vs_base_cal"]
                                - c["predicted_delta"])
        c["joint_dense_bytes"] = int(
            joint.stats.dense_weight_bytes_materialized)
        print("joint", rank, tuple(chosen[n] for n in names),
              round(c["joint_cal_nll"], 6), round(c["joint_cal_b_nll"], 6),
              round(c["interaction_gap"], 6), flush=True)
    sel = min(cands, key=lambda c: (c["joint_mean_cal_nll"],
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
    r = dict(experiment="pooled CAL_A+CAL_B tempered moments p=0.5 regularized "
                        "top-12 joint exact-DP QKV{4..7} non-QKV{4..6} "
                        "veto L3<7 >=3.3x, CAL1024 moments, not G0",
             thresholds=dict(max_ppl_degradation=MAX_DEGRADATION,
                             min_linears_compression=MIN_COMPRESSION,
                             saving_window_bytes=SAVING_WINDOW,
                             top_k=TOP_K, l3_min_stages=L3_MIN_STAGES,
                             non_qkv_stages=list(NON_QKV_STAGES),
                             qkv_stages=list(QKV_STAGES),
                             selection="min mean joint CAL_A+CAL_B NLL among top-K",
                             moments="pooled CAL_A+CAL_B diagonal, power 0.5",
                             no_dense="dense_bytes==0",
                             allocation="tracemalloc peak < whole fp16"),
             inputs=dict(calibration=input_fingerprint(F.CAL, cal),
                         calibration_b=input_fingerprint(CAL_B, cal_b),
                         evaluation=input_fingerprint(F.EVAL, ids)),
             fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
             candidates=[o for opts in options.values() for o in opts],
             base_payload_bytes=base.linears_payload_bytes,
             base_cal_nll=base_cal_nll,
             base_cal_b_nll=base_cal_b_nll, fp16_cal_nll=float(cal_nll),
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
