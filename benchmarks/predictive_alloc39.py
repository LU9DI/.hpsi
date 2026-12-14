"""Cycle: rANS codes + byte-split rANS scales/codebooks on alloc34 >=3.44x.
alloc37 (top-192 joint CAL search, raw codes) FALHOU +9.028% at
3.403x; allocation search at raw 3.4x is exhausted in this pool.
Mechanism change vs alloc38 (PASSOU 3.410x): additionally lossless
byte-split rANS of scales+codebooks with 4 shared pooled freq
tables (stored and counted, +4B/length counted); adaptive-context
coding was estimated on codes and rejected (no honest gain). Applied to the alloc34 winner
allocation (selected by joint CAL_A+CAL_B in alloc34, PASSOU
3.302x/+4.625% raw); coding is exact, so quality is inherited by
construction -- this measures stored-bytes compression, not new
quality. cal!=eval, eval touched once. Thresholds fixed BEFORE
running (committed before execution): PASSOU iff codes roundtrip
exact AND eval PPL degradation <=5% AND compression >=3.44x AND
dense=0 AND batch-1 kernel tracemalloc peak < largest coded tensor
whole fp16 bytes. 70M only; PASS does not approve G0. No download;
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

MAX_DEGRADATION, MIN_COMPRESSION = 0.05, 3.44


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    ck = Path.home() / "workspace/.hpsi-checkpoint"
    ap.add_argument("--container-in", default=str(
        ck / "hpsi-predictive-alloc34.hpsi"))
    ap.add_argument("--result-out", default=str(
        Path(__file__).parent / "results/predictive_alloc39.json"))
    ap.add_argument("--container-out", default=str(
        ck / "hpsi-predictive-alloc39.hpsi"))
    a = ap.parse_args()
    W = F.load_weights(a.model_file)
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    cal = np.array(encode(F.CAL)[:512]); ids = np.array(encode(F.EVAL)[:512])
    cal_b = np.array(encode(CAL_B)[:512])
    for txt in (CAL_B, F.CAL):
        assert hashlib.sha256(txt.encode()).hexdigest() != \
            hashlib.sha256(F.EVAL.encode()).hexdigest()
    src = load_encoded(a.container_in)
    assert src.residual == ()
    enc = EncodedModel(
        reps=src.reps,
        raw={n: arr.astype(np.float16) for n, arr in src.raw.items()},
        layers=6, residual=(), entropy_codes=True, entropy_aux=True)
    raw_payload = src.linears_payload_bytes
    write_encoded(a.container_out, enc)
    model = load_encoded(a.container_out)
    exact = all(np.array_equal(model.reps[n].codes, src.reps[n].codes)
                and np.array_equal(model.reps[n].codebooks,
                                   src.reps[n].codebooks)
                and np.array_equal(model.reps[n].scales, src.reps[n].scales)
                for n in src.reps)
    print("exact", exact, "raw_payload", raw_payload,
          "entropy_payload", model.linears_payload_bytes, flush=True)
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
    checks["exact_roundtrip_ok"] = bool(exact)
    passed = bool(passed and exact)
    r = dict(experiment="alloc39 rANS codes+aux on alloc34 allocation "
                        ">=3.44x lossless, CAL512, not G0",
             g0_approved=False,
             thresholds=dict(max_ppl_degradation=MAX_DEGRADATION,
                             min_linears_compression=MIN_COMPRESSION,
                             selection="alloc34 CAL-selected allocation, "
                                       "lossless recoding",
                             no_dense="dense_bytes==0",
                             allocation="tracemalloc peak < whole fp16",
                             exact_roundtrip=True),
             inputs=dict(calibration=input_fingerprint(F.CAL, cal),
                         calibration_b=input_fingerprint(CAL_B, cal_b),
                         evaluation=input_fingerprint(F.EVAL, ids)),
             fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
             stages={n: int(rep.stages) for n, rep in sorted(src.reps.items())},
             raw_payload_bytes=raw_payload,
             entropy_saving_bytes=raw_payload - model.linears_payload_bytes,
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
