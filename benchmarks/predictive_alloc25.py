"""Cycle: predictive multi-stage allocation targeting >=2.5x (not G0).

Coarse {6,8,10} DP reached 2.423x/+0.909% PPL; 5 QKV@6 overshot to
2.669x/+7.818%. Here each QKV chooses residual or stages in
{5,6,7,8,9,10} (finer granularity: hit 2.5x saving with minimum
predicted delta, no coarse-step overshoot);
predicted cost = single-tensor delta-NLL on CAL512 (cal != eval).
Exact multiple-choice DP minimises total predicted delta subject to
saving in [needed_for_2.5x, needed+262144] (near-target window: no
reward for overshooting compression). Eval touched once, final only.
Thresholds fixed BEFORE running (this file committed before execution):
PASSOU iff eval PPL degradation <=5% AND linears compression >=2.5x
AND dense=0 AND batch-1 kernel tracemalloc peak < largest coded
tensor's whole fp16 bytes. 70M only; PASS does not approve G0.
Fixture outside Git, size+SHA verified by loader; no download.
Candidates {6,8,10} reused from predictive_alloc24.json (same fixture,
same CAL512, deterministic training: L0@6 delta reproduced exactly);
only {5,7,9} trained here, chosen reps retrained deterministically.
Eval still untouched at amendment time.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time, tracemalloc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi import codec
from hpsi.experimental_pipeline import (
    EncodedModel, encode_model, input_fingerprint, linear_names,
    load_encoded, residual_names, write_encoded)
from predictive_alloc import verdict

MAX_DEGRADATION, MIN_COMPRESSION = 0.05, 2.5
STAGE_OPTIONS, SAVING_WINDOW = (5, 6, 7, 8, 9, 10), 262144


def select_allocation(options_by_name, needed, window=SAVING_WINDOW):
    """Exact DP: one option (or residual) per tensor, min predicted
    delta with total saving in [needed, needed+window]; tie-break
    smallest saving. options: {name: [{stages,saving_bytes,
    predicted_delta}]}. Raises ValueError if unreachable."""
    dp = {0: (0.0, ())}  # saving -> (predicted, ((name, stages), ...))
    for name, opts in options_by_name.items():
        new = dict(dp)
        for saving, (pred, chosen) in dp.items():
            for o in opts:
                ns = saving + int(o["saving_bytes"])
                if ns > needed + window:
                    continue
                npred = pred + float(o["predicted_delta"])
                cur = new.get(ns)
                if cur is None or npred < cur[0]:
                    new[ns] = (npred, chosen + ((name, int(o["stages"])),))
        best, keep = None, {}
        for saving in sorted(new, reverse=True):
            pred, chosen = new[saving]
            if best is None or pred <= best:
                keep[saving] = (pred, chosen); best = pred
        dp = keep
    feasible = [(pred, saving, chosen) for saving, (pred, chosen)
                in dp.items() if saving >= needed]
    if not feasible:
        raise ValueError("needed saving unreachable within window")
    pred, saving, chosen = min(feasible)
    return dict(selected=[dict(name=n, stages=s) for n, s in chosen],
                saving_bytes=int(saving), predicted_delta=float(pred))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    ap.add_argument("--container-in", default=str(
        Path.home() / "workspace/.hpsi-checkpoint"
        / "hpsi-stability-cal_a_cooking_city.hpsi"))
    ap.add_argument("--result-out", default=str(
        Path(__file__).parent / "results/predictive_alloc25.json"))
    ap.add_argument("--container-out", default=str(
        Path.home() / "workspace/.hpsi-checkpoint"
        / "hpsi-predictive-alloc25.hpsi"))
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
    options, reps = {}, {}
    cached = {}
    prev = json.loads((Path(__file__).parent / "results"
                       / "predictive_alloc24.json").read_text())
    assert prev["inputs"]["calibration"]["token_ids_sha256"] == \
        input_fingerprint(F.CAL, cal)["token_ids_sha256"]
    for o in prev["candidates"]:
        cached[(o["name"], o["stages"])] = o
    for name in residual_names(6):
        options[name] = []
        for stages in STAGE_OPTIONS:
            if (name, stages) in cached:
                options[name].append(cached[(name, stages)])
                print(name, stages, "cached", flush=True)
                continue
            rep = codec.train_scaled_additive(
                W[name], stages, group=128, moments=moments.get(name),
                sample_size=F.SAMPLE_SIZE, iterations=F.ITERATIONS,
                init="kmeans++")
            reps[(name, stages)] = rep
            w1 = dict(W)
            w1[name] = codec.decode_scaled_additive_reference(rep)
            delta = F.ppl(w1, cal)[1] - cal_nll
            opt = dict(name=name, stages=stages,
                       predicted_delta=float(delta),
                       saving_bytes=int(W[name].size * 2
                                        - rep.artifact_bytes),
                       artifact_bytes=int(rep.artifact_bytes))
            options[name].append(opt)
            print(name, stages, round(delta, 6), opt["saving_bytes"],
                  flush=True)
    fp16_linears = sum(W[n].size for n in linear_names(6)) * 2
    budget = int(fp16_linears / MIN_COMPRESSION)
    needed = base.linears_payload_bytes - budget
    sel = select_allocation(options, needed)
    print("selected", sel, flush=True)
    chosen = {s["name"]: s["stages"] for s in sel["selected"]}
    for n, st in chosen.items():
        if (n, st) not in reps:
            reps[(n, st)] = codec.train_scaled_additive(
                W[n], st, group=128, moments=moments.get(n),
                sample_size=F.SAMPLE_SIZE, iterations=F.ITERATIONS,
                init="kmeans++")
    encoded = EncodedModel(
        reps={**base.reps,
              **{n: reps[(n, s)] for n, s in chosen.items()}},
        raw={n: arr.astype(np.float16) for n, arr in base.raw.items()
             if n not in chosen},
        layers=6, residual=tuple(sorted(set(residual_names(6))
                                        - set(chosen))))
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
    r = dict(experiment="predictive exact-DP multi-stage {5,6,7,8,9,10} QKV "
                        "allocation anchored on pipeline, CAL512 "
                        "delta-NLL, pythia-70m, not G0",
             thresholds=dict(max_ppl_degradation=MAX_DEGRADATION,
                             min_linears_compression=MIN_COMPRESSION,
                             saving_window_bytes=SAVING_WINDOW,
                             stage_options=list(STAGE_OPTIONS),
                             no_dense="dense_bytes==0",
                             allocation="tracemalloc peak < whole fp16"),
             inputs=dict(calibration=input_fingerprint(F.CAL, cal),
                         evaluation=input_fingerprint(F.EVAL, ids)),
             fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
             candidates=[o for opts in options.values() for o in opts],
             base_payload_bytes=base.linears_payload_bytes,
             budget_bytes=budget, needed_saving_bytes=int(needed),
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
             inference_s_512_tokens=inference_s, checks=checks,
             verdict="PASSOU" if passed else "FALHOU")
    Path(a.result_out).write_text(json.dumps(r, indent=2) + "\n")
    print(json.dumps({k: r[k] for k in ("selection", "ppl_degradation",
                                        "compression", "checks",
                                        "verdict")}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
