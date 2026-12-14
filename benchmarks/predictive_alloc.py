"""Cycle 2: predictive selection (not the failed greedy, PR #99).

Anchored on the proven pipeline (QKV6 fp16 residual + scaled+calib5
rest: +0.72% PPL, 2.00x). Only downgrade allowed: code a QKV tensor
at stages=6. Predicted cost per QKV = single-tensor delta-NLL on the
full 512-token CAL text (greedy used 128 tokens, all tensors, and
spent up to budget on noise upgrades; here: CAL only, anchored, no
upgrades, extra compression not rewarded). Selection = exact DP
subset minimising total predicted delta subject to saving enough
bytes for >=2.2x linears compression, tie-break smallest saving.
Evaluation text touched once, for the final container.
Thresholds fixed BEFORE running (committed before execution):
PASSOU iff eval PPL degradation <=5% AND linears compression >=2.2x
AND dense=0 AND batch-1 kernel tracemalloc peak < largest coded
tensor's whole fp16 bytes. 70M only; PASS does not approve G0.
Fixture outside Git, size+SHA verified; no download. Reuses the
cycle-1 cal_A container when present (same reps as encode_model);
otherwise encodes it.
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
    load_encoded, residual_names, select_coded_subset, write_encoded)

MAX_DEGRADATION, MIN_COMPRESSION, QKV_STAGES = 0.05, 2.2, 6


def verdict(fp16_ppl, ppl, compression, dense, peak, whole,
            min_compression=MIN_COMPRESSION):
    deg = ppl / fp16_ppl - 1
    checks = dict(ppl_ok=deg <= MAX_DEGRADATION,
                  compression_ok=compression >= min_compression,
                  no_dense_ok=dense == 0,
                  allocation_ok=peak < whole)
    return deg, checks, all(checks.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    ap.add_argument("--container-in", default=str(
        Path.home() / "workspace/.hpsi-checkpoint"
        / "hpsi-stability-cal_a_cooking_city.hpsi"))
    ap.add_argument("--min-compression", type=float, default=MIN_COMPRESSION)
    ap.add_argument("--result-out", default=str(
        Path(__file__).parent / "results/predictive_alloc.json"))
    ap.add_argument("--container-out", default=str(
        Path.home() / "workspace/.hpsi-checkpoint"
        / "hpsi-predictive-alloc.hpsi"))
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
    candidates, qkv_reps = [], {}
    for name in residual_names(6):
        rep = codec.train_scaled_additive(
            W[name], QKV_STAGES, group=128, moments=moments.get(name),
            sample_size=F.SAMPLE_SIZE, iterations=F.ITERATIONS,
            init="kmeans++")
        qkv_reps[name] = rep
        w1 = dict(W); w1[name] = codec.decode_scaled_additive_reference(rep)
        delta = F.ppl(w1, cal)[1] - cal_nll
        cand = dict(name=name, predicted_delta=float(delta),
                    saving_bytes=int(W[name].size * 2 - rep.artifact_bytes),
                    artifact_bytes=int(rep.artifact_bytes))
        candidates.append(cand)
        print(name, round(delta, 6), cand["saving_bytes"], flush=True)
    fp16_linears = sum(W[n].size for n in linear_names(6)) * 2
    budget = int(fp16_linears / a.min_compression)
    needed = base.linears_payload_bytes - budget
    sel = select_coded_subset(candidates, needed)
    print("selected", sel, flush=True)
    selected = set(sel["selected"])
    encoded = EncodedModel(
        reps={**base.reps, **{n: qkv_reps[n] for n in selected}},
        raw={n: arr.astype(np.float16) for n, arr in base.raw.items()
             if n not in selected},
        layers=6, residual=tuple(sorted(set(residual_names(6)) - selected)))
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
                                  int(peak), whole, a.min_compression)
    r = dict(experiment="predictive exact-DP QKV stage6 subset anchored on "
                        "pipeline, CAL512 delta-NLL, pythia-70m, not G0",
             thresholds=dict(max_ppl_degradation=MAX_DEGRADATION,
                             min_linears_compression=a.min_compression,
                             no_dense="dense_bytes==0",
                             allocation="tracemalloc peak < whole fp16"),
             inputs=dict(calibration=input_fingerprint(F.CAL, cal),
                         evaluation=input_fingerprint(F.EVAL, ids)),
             fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
             qkv_stages=QKV_STAGES, candidates=candidates,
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
    out = Path(a.result_out)
    out.write_text(json.dumps(r, indent=2) + "\n")
    print(json.dumps({k: r[k] for k in ("selection", "ppl_degradation",
                                        "compression", "checks",
                                        "verdict")}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
