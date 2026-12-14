"""Cycle: resume alloc36 TOP_K=192 joint CAL_A+CAL_B >=3.4x with
checkpoint/resume + parallel joint evaluation (code evolution: no
>30min without checkpoint; each joint fsynced to JSONL outside Git,
rerun skips done ranks). alloc36 was INTERROMPIDO at 114/192 joints
(best partial rank9 mean CAL 1.345883, eval untouched, 90640f7).
Thresholds/selection UNCHANGED from preregistration c4f02f6, fixed
before this resume run: pool regularized QKV{4..7} non-QKV{4..6}
veto L3<7, top-192 additive exact DP (window +262144, candidates
reused from predictive_alloc30.json), winner=min mean joint NLL
CAL_A512+CAL_B512 among all 192 (114 reused from
predictive_alloc36_interrupted.json after stage-tuple validation
against recomputed DP; remaining evaluated now). cal!=eval, eval
touched once, winner only. PASSOU iff eval PPL degradation <=5% AND
compression >=3.4x AND dense=0 AND batch-1 kernel tracemalloc peak
< largest coded tensor whole fp16 bytes. 70M only; PASS does not
approve G0. No download; fixture outside Git.
"""
from __future__ import annotations
import argparse, hashlib, json, multiprocessing as mp, os, sys, time, tracemalloc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi import codec
from hpsi.experimental_pipeline import (
    EncodedModel, ExperimentalModel, input_fingerprint, linear_names,
    load_encoded, residual_names, write_encoded)
from predictive_alloc import verdict
from predictive_alloc36 import (L3_MIN_STAGES, MAX_DEGRADATION,
    MIN_COMPRESSION, NON_QKV_STAGES, QKV_STAGES, SAVING_WINDOW, TOP_K,
    top_k_dp)
from pipeline_stability import CAL_B

G = {}  # fork-shared worker state


def _train(name_stages):
    name, stages = name_stages
    return name, stages, codec.train_scaled_additive(
        G["W"][name], stages, group=128, moments=G["moments"].get(name),
        sample_size=F.SAMPLE_SIZE, iterations=F.ITERATIONS, init="kmeans++")


def _joint(rank_stages):
    rank, stages = rank_stages
    chosen = dict(zip(G["names"], stages))
    joint = ExperimentalModel(
        reps={**G["base"].reps,
              **{n: G["reps"][(n, s)] for n, s in chosen.items()}},
        raw={n: a for n, a in G["base"].raw.items() if n not in chosen},
        layers=6, manifest={}, residual=())
    _, nll_a = joint.perplexity(G["cal"])
    _, nll_b = joint.perplexity(G["cal_b"])
    return dict(rank=rank, stages=list(stages), joint_cal_nll=nll_a,
                joint_cal_b_nll=nll_b,
                joint_mean_cal_nll=0.5 * (nll_a + nll_b),
                joint_dense_bytes=int(
                    joint.stats.dense_weight_bytes_materialized))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ck = Path.home() / "workspace/.hpsi-checkpoint"
    ap.add_argument("--container-in", default=str(
        ck / "hpsi-stability-cal_a_cooking_city.hpsi"))
    ap.add_argument("--checkpoint", default=str(ck / "alloc37_joints.jsonl"))
    ap.add_argument("--result-out", default=str(
        Path(__file__).parent / "results/predictive_alloc37.json"))
    ap.add_argument("--container-out", default=str(
        ck / "hpsi-predictive-alloc37.hpsi"))
    a = ap.parse_args()
    t0 = time.perf_counter()
    W = F.load_weights(a.model_file)
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    cal = np.array(encode(F.CAL)[:512]); ids = np.array(encode(F.EVAL)[:512])
    cal_b = np.array(encode(CAL_B)[:512])
    assert len(cal_b) == 512
    for txt in (CAL_B, F.CAL):
        assert hashlib.sha256(txt.encode()).hexdigest() != \
            hashlib.sha256(F.EVAL.encode()).hexdigest()
    base = load_encoded(a.container_in)
    assert set(base.residual) == set(residual_names(6))
    cap = {}; F.forward(W, cal, capture=cap)
    moments = {k: codec.diagonal_moments(v) for k, v in cap.items()}
    _, cal_nll = F.ppl(W, cal)
    prev = json.loads((Path(__file__).parent / "results"
                       / "predictive_alloc30.json").read_text())
    assert prev["inputs"]["calibration"]["token_ids_sha256"] == \
        input_fingerprint(F.CAL, cal)["token_ids_sha256"]
    qkv = set(residual_names(6)); options = {}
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
    stages_of = [tuple(s["stages"] for s in c["selected"]) for c in cands]
    # seed/resume checkpoint: interrupted alloc36 joints + prior alloc37
    done = {}
    inter = json.loads((Path(__file__).parent / "results"
                        / "predictive_alloc36_interrupted.json").read_text())
    for j in inter["joints"]:
        assert tuple(j["stages"]) == stages_of[j["rank"]], j["rank"]
        done[j["rank"]] = {k: j[k] for k in
            ("rank", "stages", "joint_cal_nll", "joint_cal_b_nll",
             "joint_mean_cal_nll", "interaction_gap")}
    ckpt = Path(a.checkpoint)
    if ckpt.exists():
        for line in ckpt.read_text().splitlines():
            if line.strip():
                j = json.loads(line)
                assert tuple(j["stages"]) == stages_of[j["rank"]]
                done[j["rank"]] = j
    todo = [r for r in range(TOP_K) if r not in done]
    print(f"resume done={len(done)} todo={len(todo)} needed={needed}",
          flush=True)
    reps = {}
    def train(name, stages):
        if (name, stages) not in reps:
            reps[(name, stages)] = codec.train_scaled_additive(
                W[name], stages, group=128, moments=moments.get(name),
                sample_size=F.SAMPLE_SIZE, iterations=F.ITERATIONS,
                init="kmeans++")
        return reps[(name, stages)]
    # train only reps the remaining joints (or current best) need
    need_ranks = todo + [min(done, key=lambda r: done[r]["joint_mean_cal_nll"])]
    keys = sorted({(n, s) for r in need_ranks
                   for n, s in zip(names, stages_of[r])})
    G.update(W=W, moments=moments)  # fixed seed: parallel == sequential
    with mp.get_context("fork").Pool(a.workers) as pool:
        for n, s, rep in pool.imap_unordered(_train, keys):
            reps[(n, s)] = rep
            print(f"rep {len(reps)}/{len(keys)} {n} s={s} "
                  f"t={time.perf_counter()-t0:.0f}s", flush=True)
    print(f"reps trained={len(reps)} t={time.perf_counter()-t0:.0f}s",
          flush=True)
    _, base_cal_nll = base.perplexity(cal)
    _, base_cal_b_nll = base.perplexity(cal_b)
    if todo:
        G.update(names=names, base=base, reps=reps, cal=cal, cal_b=cal_b)
        with open(ckpt, "a") as fh, mp.get_context("fork").Pool(
                a.workers) as pool:
            for j in pool.imap_unordered(
                    _joint, [(r, stages_of[r]) for r in todo]):
                j["interaction_gap"] = (j["joint_cal_nll"] - base_cal_nll
                                        - cands[j["rank"]]["predicted_delta"])
                done[j["rank"]] = j
                fh.write(json.dumps(j) + "\n"); fh.flush()
                os.fsync(fh.fileno())
                print("joint", j["rank"], round(j["joint_mean_cal_nll"], 6),
                      f"{len(done)}/{TOP_K}",
                      f"t={time.perf_counter()-t0:.0f}s", flush=True)
    assert len(done) == TOP_K
    for r, c in enumerate(cands):
        c.update(rank_additive=r, **{k: done[r][k] for k in
            ("joint_cal_nll", "joint_cal_b_nll", "joint_mean_cal_nll",
             "interaction_gap") if k in done[r]})
        c["joint_cal_ppl"] = float(np.exp(c["joint_cal_nll"]))
        c["joint_cal_b_ppl"] = float(np.exp(c["joint_cal_b_nll"]))
    sel = min(cands, key=lambda c: (c["joint_mean_cal_nll"],
                                    -c["saving_bytes"],
                                    tuple(s["stages"] for s in c["selected"])))
    print("winner rank", sel["rank_additive"], sel["joint_mean_cal_nll"],
          flush=True)
    chosen = {s["name"]: s["stages"] for s in sel["selected"]}
    for n, s in chosen.items():
        train(n, s)
    encoded = EncodedModel(
        reps={**base.reps, **{n: reps[(n, s)] for n, s in chosen.items()}},
        raw={n: arr.astype(np.float16) for n, arr in base.raw.items()
             if n not in chosen}, layers=6, residual=())
    write_encoded(a.container_out, encoded)
    model = load_encoded(a.container_out)
    fp16_ppl, _ = F.ppl(W, ids)
    t = time.perf_counter(); ppl, nll = model.perplexity(ids)
    inference_s = time.perf_counter() - t
    compression = fp16_linears / model.linears_payload_bytes
    probe = max(model.reps, key=lambda n: int(np.prod(model.reps[n].shape)))
    stats = codec.KernelStats(); tracemalloc.start()
    codec.scaled_additive_kernel(
        np.zeros((1, model.reps[probe].shape[1]), np.float32),
        model.reps[probe], stats)
    peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    whole = int(np.prod(model.reps[probe].shape)) * 2
    dense = int(model.stats.dense_weight_bytes_materialized)
    deg, checks, passed = verdict(fp16_ppl, ppl, compression, dense,
                                  int(peak), whole, MIN_COMPRESSION)
    r = dict(experiment="alloc37 resume alloc36 TOP_K192 joint CAL_A+CAL_B "
                        ">=3.4x checkpoint/parallel, CAL512, not G0",
             g0_approved=False, preregistration_commit="c4f02f6",
             resumed_joints=len(inter["joints"]), evaluated_now=len(todo),
             thresholds=dict(max_ppl_degradation=MAX_DEGRADATION,
                             min_linears_compression=MIN_COMPRESSION,
                             saving_window_bytes=SAVING_WINDOW, top_k=TOP_K,
                             l3_min_stages=L3_MIN_STAGES,
                             non_qkv_stages=list(NON_QKV_STAGES),
                             qkv_stages=list(QKV_STAGES),
                             selection="min mean joint CAL_A+CAL_B NLL among top-K",
                             no_dense="dense_bytes==0",
                             allocation="tracemalloc peak < whole fp16"),
             inputs=dict(calibration=input_fingerprint(F.CAL, cal),
                         calibration_b=input_fingerprint(CAL_B, cal_b),
                         evaluation=input_fingerprint(F.EVAL, ids)),
             fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
             candidates=[o for opts in options.values() for o in opts],
             base_payload_bytes=base.linears_payload_bytes,
             base_cal_nll=base_cal_nll, base_cal_b_nll=base_cal_b_nll,
             fp16_cal_nll=float(cal_nll), budget_bytes=budget,
             needed_saving_bytes=int(needed), top_k_joint_cal=cands,
             selection=sel, residual=list(model.residual),
             fp16_ppl=fp16_ppl, ppl=ppl, nll=nll, ppl_degradation=deg,
             compression=compression,
             linears_payload_bytes=model.linears_payload_bytes,
             container_bytes=model.container_bytes,
             dense_bytes_materialized=dense,
             allocation_probe=dict(tensor=probe, kernel_peak_bytes=int(peak),
                                   whole_fp16_bytes=whole,
                                   dense_bytes=int(
                                       stats.dense_weight_bytes_materialized)),
             inference_s_512_tokens=inference_s,
             wall_s=time.perf_counter() - t0, checks=checks,
             verdict="PASSOU" if passed else "FALHOU")
    Path(a.result_out).write_text(json.dumps(r, indent=2) + "\n")
    print(json.dumps(dict(winner_rank=sel["rank_additive"],
        mean_cal=sel["joint_mean_cal_nll"], ppl_degradation=deg,
        compression=compression, checks=checks, verdict=r["verdict"])))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
