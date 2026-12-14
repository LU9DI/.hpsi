"""Cycle 2: entropy-constrained (RD) code reassignment >=3.5x.

New mechanism, not allocation search: alloc40 joint BCD FALHOU
(+6.559% eval despite CAL distortion ratios 0.66-0.96; diagonal
CAL_A moments overfit). Here alloc39 reps (3.451x/+4.625%, quality
from alloc34) keep stages/codebooks; codes are reassigned by
codec.rd_reassign_scaled minimising distortion + rho*d0*(-log2 p)
per stage plane (p = empirical code distribution the rANS coder
prices), 1 sweep, scales re-fitted. Objective weights are
regularised moments 0.5 + 0.5*moments_CAL_A (alloc40 lesson:
raw diagonal moments overfit). rho selection uses NO eval and NO
CAL NLL: smallest rho in the pre-fixed grid whose estimated
payload (histogram entropy + freq tables + alloc39 aux bytes)
fits fp16/3.52; if none fits, largest rho. cal!=eval, eval
touched once, winner only. Thresholds fixed BEFORE running
(committed before execution): PASSOU iff eval PPL degradation
<=5% AND compression >=3.50x AND dense=0 AND batch-1 kernel
tracemalloc peak < largest coded tensor whole fp16 bytes AND
exact container roundtrip. 70M only; PASS does not approve G0.
No download; fixture/container outside Git.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time, tracemalloc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi import codec, entropy
from hpsi.experimental_pipeline import (
    EncodedModel, input_fingerprint, linear_names, load_encoded,
    write_encoded)
from predictive_alloc import verdict
from pipeline_stability import CAL_B

MAX_DEGRADATION, MIN_COMPRESSION = 0.05, 3.50
TARGET_COMPRESSION = 3.52
RHO_GRID = (0.01, 0.02, 0.04, 0.08, 0.16, 0.32)
MOMENT_MIX = 0.5


def code_entropy_bytes(reps):
    total = 0.0
    for rep in reps.values():
        for s in range(rep.stages):
            c = np.bincount(rep.codes[s].ravel(),
                            minlength=256).astype(np.float64)
            p = c[c > 0] / c.sum()
            total += float(-(p * np.log2(p)).sum()) * c.sum() / 8.0
            total += 512 + 4  # freq table + stream length, counted
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    ck = Path.home() / "workspace/.hpsi-checkpoint"
    ap.add_argument("--container-in", default=str(
        ck / "hpsi-predictive-alloc39.hpsi"))
    ap.add_argument("--result-out", default=str(
        Path(__file__).parent / "results/predictive_alloc41.json"))
    ap.add_argument("--container-out", default=str(
        ck / "hpsi-predictive-alloc41.hpsi"))
    a = ap.parse_args()
    W = F.load_weights(a.model_file)
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    cal = np.array(encode(F.CAL)[:512]); ids = np.array(encode(F.EVAL)[:512])
    cal_b = np.array(encode(CAL_B)[:512])
    for txt in (CAL_B, F.CAL):
        assert hashlib.sha256(txt.encode()).hexdigest() != \
            hashlib.sha256(F.EVAL.encode()).hexdigest()
    cap = {}; F.forward(W, cal, capture=cap)
    moments = {k: (1 - MOMENT_MIX) + MOMENT_MIX
               * codec.diagonal_moments(v) for k, v in cap.items()}
    src = load_encoded(a.container_in)
    assert src.residual == ()
    fp16_linears = sum(W[n].size for n in linear_names(6)) * 2
    budget = fp16_linears / TARGET_COMPRESSION
    aux_bytes = src.linears_payload_bytes - code_entropy_bytes(src.reps)
    d0 = {n: codec._scaled_weighted_distortion(W[n], src.reps[n],
                                               moments[n])
          for n in src.reps}
    print("budget", int(budget), "aux_est", int(aux_bytes), flush=True)
    curve, chosen = [], None
    for rho in RHO_GRID:
        reps = {n: codec.rd_reassign_scaled(
                    W[n], src.reps[n], moments=moments[n],
                    rate_weight=rho * d0[n] * src.reps[n].dim, passes=1)
                for n in sorted(src.reps)}
        est = code_entropy_bytes(reps) * 1.001 + aux_bytes
        dist = {n: codec._scaled_weighted_distortion(W[n], reps[n],
                                                     moments[n]) / d0[n]
                for n in reps}
        curve.append(dict(rho=rho, estimated_payload_bytes=int(est),
                          mean_distortion_ratio=float(
                              np.mean(list(dist.values()))),
                          max_distortion_ratio=float(
                              np.max(list(dist.values())))))
        print(curve[-1], flush=True)
        chosen = (rho, reps, dist)
        if est <= budget:
            break
    rho, reps, dist_ratio = chosen
    enc = EncodedModel(
        reps=reps,
        raw={n: arr.astype(np.float16) for n, arr in src.raw.items()},
        layers=6, residual=(), entropy_codes=True, entropy_aux=True)
    write_encoded(a.container_out, enc)
    model = load_encoded(a.container_out)
    exact = all(np.array_equal(model.reps[n].codes, reps[n].codes)
                and np.array_equal(model.reps[n].codebooks,
                                   reps[n].codebooks)
                and np.array_equal(model.reps[n].scales, reps[n].scales)
                for n in reps)
    print("exact", exact, "rho", rho,
          "payload", model.linears_payload_bytes, flush=True)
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
    checks["exact_roundtrip_ok"] = bool(exact)
    passed = bool(all(checks.values()))
    r = dict(experiment="alloc41 RD entropy-constrained reassignment "
                        ">=3.5x on alloc39 reps, CAL512, not G0",
             g0_approved=False,
             thresholds=dict(max_ppl_degradation=MAX_DEGRADATION,
                             min_linears_compression=MIN_COMPRESSION,
                             target_compression_for_rho=TARGET_COMPRESSION,
                             rho_grid=list(RHO_GRID),
                             moment_mix=MOMENT_MIX,
                             selection="smallest rho fitting estimated "
                                       "payload budget; no eval/CAL NLL",
                             no_dense="dense_bytes==0",
                             allocation="tracemalloc peak < whole fp16",
                             exact_roundtrip=True),
             inputs=dict(calibration=input_fingerprint(F.CAL, cal),
                         calibration_b=input_fingerprint(CAL_B, cal_b),
                         evaluation=input_fingerprint(F.EVAL, ids)),
             fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
             stages={n: int(rep.stages) for n, rep in sorted(reps.items())},
             rho_curve=curve, rho_selected=rho,
             cal_weighted_distortion_ratio=dist_ratio,
             fp16_linears_bytes=int(fp16_linears),
             fp16_ppl=fp16_ppl, ppl=ppl, nll=nll, ppl_degradation=deg,
             compression=compression,
             linears_payload_bytes=model.linears_payload_bytes,
             container_bytes=model.container_bytes,
             dense_bytes_materialized=dense, exact_roundtrip=bool(exact),
             allocation_probe=dict(tensor=probe, kernel_peak_bytes=int(peak),
                                   whole_fp16_bytes=whole,
                                   dense_bytes=int(
                                       stats.dense_weight_bytes_materialized)),
             inference_s_512_tokens=inference_s, checks=checks,
             verdict="PASSOU" if passed else "FALHOU")
    Path(a.result_out).write_text(json.dumps(r, indent=2) + "\n")
    print(json.dumps({k: r[k] for k in ("exact_roundtrip", "ppl_degradation",
                                        "compression", "checks", "verdict")}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
