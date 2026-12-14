"""alloc44: refit Hessian + stage-drop guloso >=3.5x, sem churn.

alloc43 FALHOU (+43.129% a 3.517x): reassignment de codes, mesmo
sob Hessiana completa e prox gamma=0.20, churnou 12.0% medio e o
gate CAL_B previu (NLL 1.508 vs base 1.345). Mecanismo deste
ciclo: NENHUM code muda. Base alloc39 (3.451x, +4.625%):
(1) refine_codebooks_hessian em todos os tensores (codes fixos,
    CAL_A entradas densas, shrinkage 0.05) + escalas output-matching;
(2) drop do ULTIMO stage de tensores escolhidos gulosamente so
    por CAL_A: ranking pre-fixado por (MSE_saida_CAL_A_drop/
    MSE_refit - 1) / bytes_entropia_economizados crescente, no
    maximo 1 stage por tensor, escalas do rep dropado re-ajustadas
    por output-matching CAL_A, ate payload estimado <= fp16/3.52;
(3) calibracao afim CAL_A shrinkage 0.5 (alpha escalas, beta bias).
Gate CAL_B antes do eval: candidato NLL_CAL_B <= base + 0.02.
Assinado Ed25519+ML-DSA-65 (chaves efemeras), load verificado,
overhead no payload honesto. Limiares ANTES de rodar (commit
antes): PASSOU iff eval PPL <=5% E comp honesta >=3.50x E gate
CAL_B E dense=0 E peak<fp16 E roundtrip exato E provenance
verifica E codes restantes identicos aos da base (churn=0).
cal!=eval. 70M; PASS nao aprova G0. Sem download.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time, tracemalloc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi import codec, provenance
from hpsi import experimental_pipeline as P
from hpsi.experimental_pipeline import (
    EncodedModel, ExperimentalModel, input_fingerprint, linear_names,
    load_encoded, write_encoded)
from predictive_alloc import verdict
from predictive_alloc41 import code_entropy_bytes
from predictive_alloc42 import capture_inputs
from pipeline_stability import CAL_B

MAX_DEGRADATION, MIN_COMPRESSION = 0.05, 3.50
TARGET_COMPRESSION = 3.52
SHRINKAGE = 0.5
CAL_B_MAX_NLL_DELTA = 0.02


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    ck = Path.home() / "workspace/.hpsi-checkpoint"
    ap.add_argument("--container-in", default=str(
        ck / "hpsi-predictive-alloc39.hpsi"))
    ap.add_argument("--result-out", default=str(
        Path(__file__).parent / "results/predictive_alloc44.json"))
    ap.add_argument("--container-out", default=str(
        ck / "hpsi-predictive-alloc44.hpsi"))
    a = ap.parse_args()
    W = F.load_weights(a.model_file)
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    cal = np.array(encode(F.CAL)[:512]); ids = np.array(encode(F.EVAL)[:512])
    cal_b = np.array(encode(CAL_B)[:512])
    hashes = {hashlib.sha256(t.encode()).hexdigest()
              for t in (F.CAL, CAL_B, F.EVAL)}
    assert len(hashes) == 3, "cal_a/cal_b/eval must be distinct"
    cap_a, cap_b = {}, {}
    F.forward(W, cal, capture=cap_a)
    F.forward(W, cal_b, capture=cap_b)
    src = load_encoded(a.container_in)
    assert src.residual == ()
    fp16_linears = sum(W[n].size for n in linear_names(6)) * 2
    budget = fp16_linears / TARGET_COMPRESSION
    aux_bytes = src.linears_payload_bytes - code_entropy_bytes(src.reps)
    # (1) Hessian codebook refit on CAL_A dense inputs, codes fixed.
    refit, mse_ratio_a, mse_ratio_b = {}, {}, {}
    for n in sorted(src.reps):
        refit[n] = codec.refine_codebooks_hessian(W[n], src.reps[n], cap_a[n])
        for cap, acc in ((cap_a, mse_ratio_a), (cap_b, mse_ratio_b)):
            base = codec.scaled_output_mse(W[n], src.reps[n], cap[n])
            acc[n] = codec.scaled_output_mse(W[n], refit[n], cap[n]) / base
        print("refit", n, round(mse_ratio_a[n], 4),
              round(mse_ratio_b[n], 4), flush=True)
    # (2) Greedy last-stage drop, CAL_A ranking only, codes fixed.
    def dropped_rep(n):
        rep = refit[n]
        cand = codec.ScaledAdditiveRepresentation(
            rep.codes[:-1], rep.codebooks[:-1], rep.scales, rep.shape,
            dim=rep.dim, group=rep.group)
        return codec.fit_scales_output_matching(W[n], cand, cap_a[n])
    ranking = []
    for n in sorted(refit):
        cand = dropped_rep(n)
        mse_refit = codec.scaled_output_mse(W[n], refit[n], cap_a[n])
        mse_drop = codec.scaled_output_mse(W[n], cand, cap_a[n])
        saved = (code_entropy_bytes({n: refit[n]})
                 - code_entropy_bytes({n: cand}))
        ranking.append(dict(tensor=n, mse_ratio=mse_drop / mse_refit,
                            bytes_saved=float(saved),
                            cost=(mse_drop / mse_refit - 1.0) / saved,
                            rep=cand))
        print("drop-cand", n, round(mse_drop / mse_refit, 4),
              int(saved), flush=True)
    ranking.sort(key=lambda r: r["cost"])
    reps = dict(refit)
    dropped = []
    est = code_entropy_bytes(reps) * 1.001 + aux_bytes
    for entry in ranking:
        if est <= budget:
            break
        reps[entry["tensor"]] = entry["rep"]
        dropped.append(entry["tensor"])
        est = code_entropy_bytes(reps) * 1.001 + aux_bytes
    curve = [dict(tensor=e["tensor"], mse_ratio_cal_a=e["mse_ratio"],
                  bytes_saved=e["bytes_saved"], cost=e["cost"],
                  dropped=e["tensor"] in dropped) for e in ranking]
    changed = {n: 0.0 for n in reps}
    print("dropped", dropped, "est_payload", int(est), flush=True)
    raw = {n: arr.astype(np.float16) for n, arr in src.raw.items()}
    rd_model = ExperimentalModel(
        reps=reps, raw={n: arr.astype(np.float32)
                        for n, arr in raw.items()},
        layers=6, manifest={}, residual=())
    # (3) Affine on CAL_A only (quant inputs vs dense output).
    quant_cap = capture_inputs(rd_model, [cal])
    alpha_stats = {}
    for name in sorted(reps):
        bias_name = name[:-len("weight")] + "bias"
        bias = raw[bias_name].astype(np.float32)
        y = cap_a[name] @ W[name].astype(np.float32).T + bias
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
    enc = EncodedModel(reps=reps, raw=raw, layers=6, residual=(),
                       entropy_codes=True, entropy_aux=True)
    unsigned = str(Path(a.container_out).with_suffix(".unsigned.hpsi"))
    write_encoded(unsigned, enc)
    # Sign (ephemeral keys) + verified load; overhead in payload.
    priv = provenance.generate_signing_keys()
    pub = provenance.public_keys(priv)
    t = time.perf_counter()
    provenance.sign_container_file(
        unsigned, a.container_out, priv,
        claims={"experiment": "alloc44", "g0_approved": False})
    sign_s = time.perf_counter() - t
    t = time.perf_counter()
    model = load_encoded(a.container_out,
                         provenance_policy=provenance.ProvenancePolicy(),
                         trusted_public_keys=pub)
    verify_load_s = time.perf_counter() - t
    exact = all(np.array_equal(model.reps[n].codes, reps[n].codes)
                and np.array_equal(model.reps[n].codebooks,
                                   reps[n].codebooks)
                and np.array_equal(model.reps[n].scales, reps[n].scales)
                for n in reps)
    unsigned_model = load_encoded(unsigned)
    overhead = (model.linears_payload_bytes
                - unsigned_model.linears_payload_bytes)
    print("exact", exact, "dropped", dropped, "payload_honest",
          model.linears_payload_bytes, "provenance_overhead", overhead,
          flush=True)
    # CAL_B validation gate BEFORE eval.
    _, base_cal_b_nll = src.perplexity(cal_b)
    _, cand_cal_b_nll = model.perplexity(cal_b)
    _, fp16_cal_b_nll = F.ppl(W, cal_b)
    cal_b_gate = bool(cand_cal_b_nll
                      <= base_cal_b_nll + CAL_B_MAX_NLL_DELTA)
    print("CAL_B gate", cal_b_gate, "fp16_nll", fp16_cal_b_nll,
          "base_nll", base_cal_b_nll, "cand_nll", cand_cal_b_nll,
          flush=True)
    # Eval once, after gate.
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
    checks["cal_b_gate_ok"] = cal_b_gate
    checks["zero_churn_ok"] = bool(all(
        np.array_equal(reps[n].codes,
                       src.reps[n].codes[:reps[n].stages])
        for n in reps))
    checks["provenance_verified_ok"] = bool(
        model.provenance_manifest is not None)
    passed = bool(all(checks.values()))
    r = dict(experiment="alloc44 Hessian refit+stage-drop+affine CAL_A, "
                        "gate CAL_B, signed, >=3.5x, churn=0, not G0",
             g0_approved=False,
             thresholds=dict(max_ppl_degradation=MAX_DEGRADATION,
                             min_linears_compression=MIN_COMPRESSION,
                             target_compression_for_drop=TARGET_COMPRESSION,
                             shrinkage=SHRINKAGE,
                             cal_b_max_nll_delta_vs_base=CAL_B_MAX_NLL_DELTA,
                             selection="greedy last-stage drop by CAL_A MSE "
                                       "cost/byte until payload budget",
                             no_dense="dense_bytes==0",
                             allocation="tracemalloc peak < whole fp16",
                             exact_roundtrip=True,
                             provenance="hybrid verified, overhead in "
                                        "honest payload"),
             inputs=dict(calibration=input_fingerprint(F.CAL, cal),
                         calibration_b=input_fingerprint(CAL_B, cal_b),
                         evaluation=input_fingerprint(F.EVAL, ids)),
             fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
             stages={n: int(rep.stages) for n, rep in sorted(reps.items())},
             refit_output_mse_ratio_cal_a=mse_ratio_a,
             refit_output_mse_ratio_cal_b=mse_ratio_b,
             drop_ranking=curve, dropped_tensors=dropped,
             code_change_fraction=changed,
             affine_alpha_stats=alpha_stats,
             cal_b=dict(fp16_nll=fp16_cal_b_nll, base_nll=base_cal_b_nll,
                        candidate_nll=cand_cal_b_nll,
                        delta_vs_base=cand_cal_b_nll - base_cal_b_nll,
                        gate_ok=cal_b_gate),
             fp16_linears_bytes=int(fp16_linears),
             fp16_ppl=fp16_ppl, ppl=ppl, nll=nll, ppl_degradation=deg,
             compression=compression,
             linears_payload_bytes=model.linears_payload_bytes,
             unsigned_linears_payload_bytes=(
                 unsigned_model.linears_payload_bytes),
             provenance_overhead_bytes=int(overhead),
             sign_s=sign_s, verify_load_s=verify_load_s,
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
