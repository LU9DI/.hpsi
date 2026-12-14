"""Cycle 3: proximal RD + CAL affine output calibration >=3.5x.

alloc41 unanchored RD FALHOU catastrophically (+30.321% at
3.528x; up to 52% of codes churned in L5 QKV for diagonal-proxy
gains). Two mechanism changes, both pre-fixed here:
(1) proximal RD: every code flip vs the trained rep pays
gamma*d0 (gamma=0.05, d0 = per-subvector mixed-moment distortion)
on top of rho*d0*(-log2 p); rho = smallest in grid whose
estimated payload fits fp16/3.52 (payload-only selection, no
eval/CAL NLL), mixed moments 0.5+0.5*moments_CAL_A, 1 sweep,
scales re-fitted, stages/codebooks unchanged.
(2) affine output calibration on CAL_A+CAL_B (1024 tokens,
disjoint from eval): per output row, alpha/beta least squares
matching dense linear output (dense input) from quantized output
(quantized input), shrunk 0.5 toward identity; alpha folds into
the row's stored scales, beta into the already-stored bias
tensor (values change, byte count does not; linears payload
accounting unchanged). CAL mean-NLL ablation (RD-only vs
+affine) is recorded as diagnostic only, not selection.
cal!=eval, eval touched once. Thresholds fixed BEFORE running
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
from hpsi import codec
from hpsi import experimental_pipeline as P
from hpsi.experimental_pipeline import (
    EncodedModel, ExperimentalModel, input_fingerprint, linear_names,
    load_encoded, write_encoded)
from predictive_alloc import verdict
from predictive_alloc41 import code_entropy_bytes
from pipeline_stability import CAL_B

MAX_DEGRADATION, MIN_COMPRESSION = 0.05, 3.50
TARGET_COMPRESSION = 3.52
RHO_GRID = (0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64)
GAMMA, MOMENT_MIX, SHRINKAGE = 0.05, 0.5, 0.5


def capture_inputs(model, ids_list):
    caps = []
    for ids in ids_list:
        cap = {}

        def linear(name, x, cap=cap):
            cap[name] = np.array(x, np.float32)
            return model.linear(name, x)

        P._forward(linear, model.raw, model.layers, ids)
        caps.append(cap)
    return {n: np.concatenate([c[n] for c in caps]) for n in caps[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    ck = Path.home() / "workspace/.hpsi-checkpoint"
    ap.add_argument("--container-in", default=str(
        ck / "hpsi-predictive-alloc39.hpsi"))
    ap.add_argument("--result-out", default=str(
        Path(__file__).parent / "results/predictive_alloc42.json"))
    ap.add_argument("--container-out", default=str(
        ck / "hpsi-predictive-alloc42.hpsi"))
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
    curve, chosen = [], None
    for rho in RHO_GRID:
        reps = {n: codec.rd_reassign_scaled(
                    W[n], src.reps[n], moments=moments[n],
                    rate_weight=rho * d0[n] * src.reps[n].dim, passes=1,
                    prox_weight=GAMMA * d0[n] * src.reps[n].dim)
                for n in sorted(src.reps)}
        est = code_entropy_bytes(reps) * 1.001 + aux_bytes
        changed = {n: float((reps[n].codes != src.reps[n].codes).mean())
                   for n in reps}
        curve.append(dict(rho=rho, estimated_payload_bytes=int(est),
                          mean_code_change=float(
                              np.mean(list(changed.values()))),
                          max_code_change=float(
                              np.max(list(changed.values())))))
        print(curve[-1], flush=True)
        chosen = (rho, reps, changed)
        if est <= budget:
            break
    rho, reps, changed = chosen
    raw = {n: arr.astype(np.float16) for n, arr in src.raw.items()}
    rd_model = ExperimentalModel(
        reps=reps, raw={n: arr.astype(np.float32)
                        for n, arr in raw.items()},
        layers=6, manifest={}, residual=())
    # CAL ablation diagnostic (not selection) + affine fit inputs.
    cal_nll_rd = float(np.mean([rd_model.perplexity(c)[1]
                                for c in (cal, cal_b)]))
    dense_cap, quant_cap = {}, {}
    for c in (cal, cal_b):
        dc = {}; F.forward(W, c, capture=dc)
        for n, v in dc.items():
            dense_cap.setdefault(n, []).append(v)
    dense_cap = {n: np.concatenate(v) for n, v in dense_cap.items()
                 if n in reps}
    quant_cap = capture_inputs(rd_model, [cal, cal_b])
    alpha_stats = {}
    for name in sorted(reps):
        bias_name = name[:-len("weight")] + "bias"
        bias = raw[bias_name].astype(np.float32)
        y = dense_cap[name] @ W[name].astype(np.float32).T + bias
        yhat = codec.scaled_additive_kernel(
            np.ascontiguousarray(quant_cap[name], np.float32),
            reps[name]) + bias
        ym, hm = y.mean(0), yhat.mean(0)
        cov = ((yhat - hm) * (y - ym)).mean(0)
        var = ((yhat - hm) ** 2).mean(0)
        alpha = np.where(var > 0, cov / np.maximum(var, 1e-30), 1.0)
        beta = ym - alpha * hm
        alpha = 1.0 + SHRINKAGE * (alpha - 1.0)
        beta = SHRINKAGE * beta
        rep = reps[name]
        reps[name] = codec.ScaledAdditiveRepresentation(
            rep.codes, rep.codebooks,
            (rep.scales.astype(np.float32)
             * alpha[:, None]).astype(np.float16),
            rep.shape, dim=rep.dim, group=rep.group)
        raw[bias_name] = (bias + beta).astype(np.float16)
        alpha_stats[name] = dict(
            alpha_mean=float(alpha.mean()), alpha_std=float(alpha.std()),
            beta_abs_mean=float(np.abs(beta).mean()))
        print(name, alpha_stats[name], flush=True)
    enc = EncodedModel(reps=reps, raw=raw, layers=6, residual=(),
                       entropy_codes=True, entropy_aux=True)
    write_encoded(a.container_out, enc)
    model = load_encoded(a.container_out)
    exact = all(np.array_equal(model.reps[n].codes, reps[n].codes)
                and np.array_equal(model.reps[n].codebooks,
                                   reps[n].codebooks)
                and np.array_equal(model.reps[n].scales, reps[n].scales)
                for n in reps)
    cal_nll_affine = float(np.mean([model.perplexity(c)[1]
                                    for c in (cal, cal_b)]))
    print("exact", exact, "rho", rho,
          "payload", model.linears_payload_bytes,
          "cal_nll_rd", cal_nll_rd, "cal_nll_affine", cal_nll_affine,
          flush=True)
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
    r = dict(experiment="alloc42 proximal RD + CAL affine output "
                        "calibration >=3.5x, CAL512+512, not G0",
             g0_approved=False,
             thresholds=dict(max_ppl_degradation=MAX_DEGRADATION,
                             min_linears_compression=MIN_COMPRESSION,
                             target_compression_for_rho=TARGET_COMPRESSION,
                             rho_grid=list(RHO_GRID), gamma=GAMMA,
                             moment_mix=MOMENT_MIX, shrinkage=SHRINKAGE,
                             selection="smallest rho fitting estimated "
                                       "payload budget; affine fixed",
                             no_dense="dense_bytes==0",
                             allocation="tracemalloc peak < whole fp16",
                             exact_roundtrip=True),
             inputs=dict(calibration=input_fingerprint(F.CAL, cal),
                         calibration_b=input_fingerprint(CAL_B, cal_b),
                         evaluation=input_fingerprint(F.EVAL, ids)),
             fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
             stages={n: int(rep.stages) for n, rep in sorted(reps.items())},
             rho_curve=curve, rho_selected=rho, code_change_fraction=changed,
             affine_alpha_stats=alpha_stats,
             cal_mean_nll_rd_only=cal_nll_rd,
             cal_mean_nll_with_affine=cal_nll_affine,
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
