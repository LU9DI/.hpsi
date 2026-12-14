"""alloc48/49/50: tres ciclos pre-registrados (commit antes de rodar).

Base alloc39 (+4.625%, 3.451x, payload 10.938.534B); fechar 3.50x
honesta incl provenance (~5.292B) exige economizar >=158.473B.
Drop de stage custa qualidade demais (alloc45 +6.523%); refit+afim
sem drop piorou a base (alloc46 +4.896%, overfit CAL_A). Gargalo e
qualidade, nao bytes: snap de mantissa nos dois aux fecha a conta
SEM drop. Economias medidas so no stream rANS aux da base (bytes,
sem eval/gate): scales keep6 73.676B (relRMS 0,331%), keep5 92.084B
(0,659%); codebooks keep8 56.800B (0,090%), keep7 85.203B (0,178%),
keep6 113.586B (0,341%). scales5+cb8 ficaria 9.589B curto e
scales6+cb8 27.997B curto; por isso cb7/cb6, nao cb8.

Limiares FIXOS p/ os tres, antes de qualquer eval/gate: PASSOU iff
eval PPL <=5% E comp honesta >=3.50x incl provenance E gate CAL_B
apertado (cand NLL <= base alloc39 + 0.006) E cal!=eval E dense=0
E peak<fp16 E roundtrip exato E provenance verifica E churn=0
(codes/stages = base, sem drop). Gate +0.006 (era +0.02): nos
ciclos 44-47 o gate antigo nao discriminou (todos passaram); o
unico candidato com eval <=5% (alloc46) teve delta CAL_B +0.0040 e
os reprovados em eval tiveram +0.0082/+0.0102/+0.0143, logo +0.006
fica entre o unico bom e o menor ruim. PASS nao aprova G0.

48 snap minimo sem drop/refit/afim: base + snap scales keep6 +
  snap codebooks keep7; economia aux est. 158.879B, margem est.
  +406B (perturbacao relRMS combinada ~0,375%).
49 scales keep5 financiando stage restaurado: base sem drop (stage
  de alloc45 restaurado) + snap scales keep5 + codebooks keep7;
  economia est. 177.287B, margem est. +18.814B, relRMS ~0,683%.
50 refit shrinkage maior: refit Hessian CAL_A com
  center_shrinkage 0.05->0.50 (10x, codes fixos) + afim CAL_A com
  fator 0.5->0.25 (mais shrinkage p/ identidade), sem drop, + snap
  scales keep6 + codebooks keep6 (margem est. na base +28.789B,
  folga p/ mudanca de entropia pos-refit).
Assinado Ed25519+ML-DSA-65 efemero, overhead no payload honesto.
Sem download; fixture/container fora do Git.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time, tracemalloc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi import codec, entropy, provenance
from hpsi.experimental_pipeline import (
    EncodedModel, ExperimentalModel, input_fingerprint, load_encoded,
    write_encoded)
from predictive_alloc import verdict
from predictive_alloc42 import capture_inputs
from pipeline_stability import CAL_B

MAX_DEGRADATION, MIN_COMPRESSION = 0.05, 3.50
CAL_B_MAX_NLL_DELTA = 0.006
# cycle -> (scales keep, codebooks keep)
SNAP = {48: (6, 7), 49: (5, 7), 50: (6, 6)}
CENTER_SHRINKAGE_50 = 0.50
AFFINE_SHRINKAGE_50 = 0.25


def aux_bytes(reps, kind):
    flo, fhi = entropy.pooled_fp16_freq(
        [getattr(r, kind) for r in reps.values()])
    total = flo.nbytes + fhi.nbytes
    for rep in reps.values():
        stream, lengths = entropy.encode_fp16_split(
            getattr(rep, kind), flo, fhi)
        total += len(stream) + 4 * len(lengths)
    return int(total)


def affine_one(name, reps, raw, W, cap_dense, quant_cap, shrinkage):
    bias_name = name[:-len("weight")] + "bias"
    bias = raw[bias_name].astype(np.float32)
    y = cap_dense[name] @ W[name].astype(np.float32).T + bias
    yhat = codec.scaled_additive_kernel(
        np.ascontiguousarray(quant_cap[name], np.float32),
        reps[name]) + bias
    ym, hm = y.mean(0), yhat.mean(0)
    cov = ((yhat - hm) * (y - ym)).mean(0)
    var = ((yhat - hm) ** 2).mean(0)
    alpha = np.where(var > 0, cov / np.maximum(var, 1e-30), 1.0)
    beta = ym - alpha * hm
    alpha = 1.0 + shrinkage * (alpha - 1.0)
    beta = shrinkage * beta
    rep = reps[name]
    reps[name] = codec.ScaledAdditiveRepresentation(
        rep.codes, rep.codebooks,
        (rep.scales.astype(np.float32) * alpha[:, None]).astype(np.float16),
        rep.shape, dim=rep.dim, group=rep.group)
    raw[bias_name] = (bias + beta).astype(np.float16)
    return float(alpha.mean()), float(np.abs(beta).mean())


def snap_all(reps, scales_keep, codebooks_keep):
    stats = {}
    for kind, keep, fn in (
            ("scales", scales_keep, codec.snap_scales_mantissa),
            ("codebooks", codebooks_keep, codec.snap_codebooks_mantissa)):
        before = aux_bytes(reps, kind)
        rel, exceptions, violations = [], 0, 0
        for n in sorted(reps):
            old = getattr(reps[n], kind)
            reps[n] = fn(reps[n], keep)
            new = getattr(reps[n], kind)
            mask = (1 << (10 - keep)) - 1
            off_grid = (new.view(np.uint16) & mask) != 0
            exceptions += int((off_grid & (new == old)).sum())
            violations += int((off_grid & (new != old)).sum())
            nz = old != 0
            rel.append(((new[nz].astype(np.float32)
                         - old[nz].astype(np.float32))
                        / np.abs(old[nz].astype(np.float32))).ravel())
        rel = np.concatenate(rel)
        after = aux_bytes(reps, kind)
        stats[kind] = dict(keep_bits=keep, aux_bytes_before=before,
                           aux_bytes_after=after,
                           aux_saving_bytes=before - after,
                           rel_rms=float(np.sqrt((rel ** 2).mean())),
                           rel_max=float(np.abs(rel).max()),
                           grid_exceptions_kept_original=exceptions,
                           grid_violations=violations)
        print("snap", kind, stats[kind], flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycle", type=int, choices=(48, 49, 50), required=True)
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    a = ap.parse_args()
    cycle = a.cycle
    scales_keep, codebooks_keep = SNAP[cycle]
    ck = Path.home() / "workspace/.hpsi-checkpoint"
    container_out = str(ck / f"hpsi-predictive-alloc{cycle}.hpsi")
    result_out = Path(__file__).parent / f"results/predictive_alloc{cycle}.json"
    prior = json.load(open(Path(__file__).parent
                           / "results/predictive_alloc44.json"))
    fp16_ppl = prior["fp16_ppl"]
    base_cal_b_nll = prior["cal_b"]["base_nll"]
    fp16_cal_b_nll = prior["cal_b"]["fp16_nll"]
    t0 = time.perf_counter(); phases = {}
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    cal = np.array(encode(F.CAL)[:512]); ids = np.array(encode(F.EVAL)[:512])
    cal_b = np.array(encode(CAL_B)[:512])
    assert len({hashlib.sha256(t.encode()).hexdigest()
                for t in (F.CAL, CAL_B, F.EVAL)}) == 3
    src = load_encoded(str(ck / "hpsi-predictive-alloc39.hpsi"))
    assert src.residual == ()
    fp16_linears = sum(int(np.prod(r.shape)) for r in src.reps.values()) * 2
    reps = dict(src.reps)
    raw = {n: arr.astype(np.float16) for n, arr in src.raw.items()}
    mse_ratio_a, alpha_stats = {}, {}

    if cycle == 50:
        W = F.load_weights(a.model_file)
        cap_a = {}; F.forward(W, cal, capture=cap_a)
        for n in sorted(reps):
            before = codec.scaled_output_mse(W[n], reps[n], cap_a[n])
            reps[n] = codec.refine_codebooks_hessian(
                W[n], reps[n], cap_a[n],
                center_shrinkage=CENTER_SHRINKAGE_50)
            mse_ratio_a[n] = (codec.scaled_output_mse(
                W[n], reps[n], cap_a[n]) / before)
            print("refit", n, round(mse_ratio_a[n], 4),
                  round(time.perf_counter() - t0), flush=True)
        phases["refit_s"] = time.perf_counter() - t0
        model_q = ExperimentalModel(
            reps=reps, raw={n: v.astype(np.float32) for n, v in raw.items()},
            layers=6, manifest={}, residual=())
        quant_cap = capture_inputs(model_q, [cal])
        for n in sorted(reps):
            alpha_stats[n] = affine_one(
                n, reps, raw, W, cap_a, quant_cap, AFFINE_SHRINKAGE_50)
    phases["calibration_s"] = time.perf_counter() - t0

    snap_stats = snap_all(reps, scales_keep, codebooks_keep)
    phases["aux_s"] = time.perf_counter() - t0

    enc = EncodedModel(reps=reps, raw=raw, layers=6, residual=(),
                       entropy_codes=True, entropy_aux=True)
    unsigned = str(Path(container_out).with_suffix(".unsigned.hpsi"))
    write_encoded(unsigned, enc)
    priv = provenance.generate_signing_keys()
    pub = provenance.public_keys(priv)
    t = time.perf_counter()
    provenance.sign_container_file(
        unsigned, container_out, priv,
        claims={"experiment": f"alloc{cycle}", "g0_approved": False})
    sign_s = time.perf_counter() - t
    t = time.perf_counter()
    model = load_encoded(container_out,
                         provenance_policy=provenance.ProvenancePolicy(),
                         trusted_public_keys=pub)
    verify_load_s = time.perf_counter() - t
    exact = all(np.array_equal(model.reps[n].codes, reps[n].codes)
                and np.array_equal(model.reps[n].codebooks,
                                   reps[n].codebooks)
                and np.array_equal(model.reps[n].scales, reps[n].scales)
                for n in reps) and all(
        np.array_equal(model.raw[n], raw[n]) for n in raw)
    overhead = (model.linears_payload_bytes
                - load_encoded(unsigned).linears_payload_bytes)
    print("exact", exact, "payload_honest", model.linears_payload_bytes,
          "overhead", overhead, "t", round(time.perf_counter() - t0),
          flush=True)
    _, cand_cal_b_nll = model.perplexity(cal_b)
    cal_b_gate = bool(cand_cal_b_nll
                      <= base_cal_b_nll + CAL_B_MAX_NLL_DELTA)
    print("CAL_B gate", cal_b_gate, "base", base_cal_b_nll,
          "cand", cand_cal_b_nll, flush=True)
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
    deg, checks, _ = verdict(fp16_ppl, ppl, compression, dense, int(peak),
                             whole, MIN_COMPRESSION)
    checks["exact_roundtrip_ok"] = bool(exact)
    checks["cal_b_gate_ok"] = cal_b_gate
    checks["zero_churn_ok"] = bool(all(
        np.array_equal(reps[n].codes, src.reps[n].codes)
        and reps[n].stages == src.reps[n].stages for n in reps))
    checks["provenance_verified_ok"] = bool(
        model.provenance_manifest is not None)
    checks["snap_grid_ok"] = bool(all(
        s["grid_violations"] == 0 for s in snap_stats.values()))
    passed = bool(all(checks.values()))
    mech = {48: "base alloc39 sem drop/refit/afim + snap scales keep6 "
                "+ codebooks keep7",
            49: "base alloc39 sem drop (stage restaurado) + snap "
                "scales keep5 + codebooks keep7",
            50: "refit Hessian center_shrinkage0.50 + afim fator0.25 "
                "sem drop + snap scales keep6 + codebooks keep6"}
    r = dict(experiment=f"alloc{cycle} {mech[cycle]}, gate CAL_B "
                        "+0.006, signed, not G0",
             g0_approved=False, cycle=cycle, mechanism=mech[cycle],
             thresholds=dict(max_ppl_degradation=MAX_DEGRADATION,
                             min_linears_compression=MIN_COMPRESSION,
                             cal_b_max_nll_delta_vs_base=CAL_B_MAX_NLL_DELTA,
                             snap_scales_keep_bits=scales_keep,
                             snap_codebooks_keep_bits=codebooks_keep,
                             center_shrinkage=(CENTER_SHRINKAGE_50
                                               if cycle == 50 else None),
                             affine_shrinkage=(AFFINE_SHRINKAGE_50
                                               if cycle == 50 else None),
                             drop_tensor=None,
                             no_dense="dense_bytes==0",
                             allocation="tracemalloc peak < whole fp16",
                             exact_roundtrip=True,
                             provenance="hybrid verified, overhead in "
                                        "honest payload"),
             inputs=dict(calibration=input_fingerprint(F.CAL, cal),
                         calibration_b=input_fingerprint(CAL_B, cal_b),
                         evaluation=input_fingerprint(F.EVAL, ids)),
             fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
             prior_constants_source="predictive_alloc44.json "
                                    "(fp16_ppl, cal_b base/fp16)",
             stages={n: int(rep.stages) for n, rep in sorted(reps.items())},
             refit_output_mse_ratio_cal_a=mse_ratio_a,
             affine_alpha_mean={n: v[0] for n, v in alpha_stats.items()},
             snap=snap_stats,
             cal_b=dict(fp16_nll=fp16_cal_b_nll, base_nll=base_cal_b_nll,
                        candidate_nll=cand_cal_b_nll,
                        delta_vs_base=cand_cal_b_nll - base_cal_b_nll,
                        gate_ok=cal_b_gate),
             fp16_linears_bytes=int(fp16_linears),
             budget_bytes_3p50=fp16_linears / MIN_COMPRESSION,
             margin_bytes=fp16_linears / MIN_COMPRESSION
             - model.linears_payload_bytes,
             fp16_ppl=fp16_ppl, ppl=ppl, nll=nll, ppl_degradation=deg,
             compression=compression,
             linears_payload_bytes=model.linears_payload_bytes,
             provenance_overhead_bytes=int(overhead),
             sign_s=sign_s, verify_load_s=verify_load_s,
             container_bytes=model.container_bytes,
             dense_bytes_materialized=dense, exact_roundtrip=bool(exact),
             allocation_probe=dict(tensor=probe, kernel_peak_bytes=int(peak),
                                   whole_fp16_bytes=whole,
                                   dense_bytes=int(
                                       stats.dense_weight_bytes_materialized)),
             inference_s_512_tokens=inference_s,
             phases_s={k: round(v, 1) for k, v in phases.items()},
             total_s=round(time.perf_counter() - t0, 1),
             checks=checks, verdict="PASSOU" if passed else "FALHOU")
    result_out.write_text(json.dumps(r, indent=2) + "\n")
    print(json.dumps({k: r[k] for k in ("ppl_degradation", "compression",
                                        "margin_bytes", "checks",
                                        "verdict")}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
