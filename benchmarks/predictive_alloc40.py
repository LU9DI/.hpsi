"""Cycle 1: joint BCD (codes+codebooks+scales) on alloc34 allocation.

New quality mechanism, not allocation search and not lossless
recoding: alloc39 PASSOU 3.451x/+4.625% with quality inherited from
alloc34. Here every rep of the alloc34 allocation (same stages,
same v4 entropy container) is refined by
codec.refine_scaled_additive_joint (2 passes, CAL_A512 diagonal
moments, moment-weighted distortion in original weight space,
scales re-fitted each pass, never-worse guard per tensor).
cal!=eval, eval touched once. Thresholds fixed BEFORE running
(committed before execution): PASSOU iff eval PPL degradation
<=4.325% (>=0.30pp better than alloc39's 4.625% at same rate) AND
compression >=3.44x AND dense=0 AND batch-1 kernel tracemalloc
peak < largest coded tensor whole fp16 bytes AND exact container
roundtrip. 70M only; PASS does not approve G0. No download;
fixture/container outside Git.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time, tracemalloc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi import codec
from hpsi.experimental_pipeline import (
    EncodedModel, input_fingerprint, linear_names, load_encoded,
    write_encoded)
from predictive_alloc import verdict
from pipeline_stability import CAL_B

MAX_DEGRADATION, MIN_COMPRESSION, BCD_PASSES = 0.04325, 3.44, 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    ck = Path.home() / "workspace/.hpsi-checkpoint"
    ap.add_argument("--container-in", default=str(
        ck / "hpsi-predictive-alloc39.hpsi"))
    ap.add_argument("--result-out", default=str(
        Path(__file__).parent / "results/predictive_alloc40.json"))
    ap.add_argument("--container-out", default=str(
        ck / "hpsi-predictive-alloc40.hpsi"))
    a = ap.parse_args()
    W = F.load_weights(a.model_file)
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    cal = np.array(encode(F.CAL)[:512]); ids = np.array(encode(F.EVAL)[:512])
    cal_b = np.array(encode(CAL_B)[:512])
    for txt in (CAL_B, F.CAL):
        assert hashlib.sha256(txt.encode()).hexdigest() != \
            hashlib.sha256(F.EVAL.encode()).hexdigest()
    cap = {}; F.forward(W, cal, capture=cap)
    moments = {k: codec.diagonal_moments(v) for k, v in cap.items()}
    src = load_encoded(a.container_in)
    assert src.residual == ()
    reps, dist_ratio = {}, {}
    for name in sorted(src.reps):
        t = time.perf_counter()
        d0 = codec._scaled_weighted_distortion(W[name], src.reps[name],
                                               moments[name])
        reps[name] = codec.refine_scaled_additive_joint(
            W[name], src.reps[name], moments=moments[name],
            passes=BCD_PASSES)
        d1 = codec._scaled_weighted_distortion(W[name], reps[name],
                                               moments[name])
        dist_ratio[name] = d1 / d0
        print(name, "dist_ratio", round(dist_ratio[name], 4),
              "s", round(time.perf_counter() - t, 1), flush=True)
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
    print("exact", exact, "payload", model.linears_payload_bytes,
          flush=True)
    fp16_linears = sum(W[n].size for n in linear_names(6)) * 2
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
    checks["ppl_ok"] = bool(deg <= MAX_DEGRADATION)
    checks["exact_roundtrip_ok"] = bool(exact)
    passed = bool(all(checks.values()))
    r = dict(experiment="alloc40 joint BCD codes+codebooks+scales on "
                        "alloc34 allocation, CAL512, not G0",
             g0_approved=False,
             thresholds=dict(max_ppl_degradation=MAX_DEGRADATION,
                             min_linears_compression=MIN_COMPRESSION,
                             bcd_passes=BCD_PASSES,
                             selection="alloc34 allocation fixed; BCD "
                                       "refinement CAL_A moments only",
                             no_dense="dense_bytes==0",
                             allocation="tracemalloc peak < whole fp16",
                             exact_roundtrip=True),
             inputs=dict(calibration=input_fingerprint(F.CAL, cal),
                         calibration_b=input_fingerprint(CAL_B, cal_b),
                         evaluation=input_fingerprint(F.EVAL, ids)),
             fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
             stages={n: int(rep.stages) for n, rep in sorted(reps.items())},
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
