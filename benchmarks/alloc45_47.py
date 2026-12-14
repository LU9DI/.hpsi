"""alloc45/46/47: tres ciclos pre-registrados (commit antes de rodar).

Base alloc39 (3.451x, +4.625%); alloc44 refit+2 drops+afim FALHOU
+6.995% a 3.529x (margem 89.379B; 1 drop fica ~38KB curto de 3.50x).
Limiares FIXOS p/ os tres, antes de qualquer eval: PASSOU iff eval
PPL <=5% E comp honesta >=3.50x incl provenance E gate CAL_B
(cand NLL <= base alloc39 + 0.02, base/fp16 de predictive_alloc44.json)
E cal!=eval E dense=0 E peak<fp16 E roundtrip exato E provenance
verifica E churn=0 (codes = prefixo da base). PASS nao aprova G0.

45 aux/scales+1drop: refit Hessian CAL_A (codes fixos) + drop do
  ultimo stage SO de L5 mlp.dense_4h_to_h (melhor custo CAL_A no
  ranking alloc44) + afim CAL_A shrinkage 0.5 + snap das scales p/
  grade mantissa keep=6 bits (codec.snap_scales_mantissa) DEPOIS do
  afim; economia aux medida no stream rANS real das scales.
46 refit+afim sem drop isolado: idem 45 sem drop e sem snap;
  isola o ganho refit+afim (comp esperada <3.50x, diagnostico).
47 sequencial camada-a-camada: como 45 (1 drop L5 + snap keep6),
  mas refit+afim camada a camada 0..5, cada camada calibrada nas
  entradas quantizadas do modelo parcial ja calibrado (captura por
  camada; dentro da camada, captura unica) contra saida densa CAL_A.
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
    EncodedModel, ExperimentalModel, input_fingerprint, linear_names,
    load_encoded, write_encoded)
from predictive_alloc import verdict
from predictive_alloc42 import capture_inputs
from pipeline_stability import CAL_B

MAX_DEGRADATION, MIN_COMPRESSION = 0.05, 3.50
CAL_B_MAX_NLL_DELTA = 0.02
SHRINKAGE = 0.5
SNAP_KEEP_BITS = 6
DROP_TENSOR = "gpt_neox.layers.5.mlp.dense_4h_to_h.weight"
LAYER_ORDER = ("attention.query_key_value", "attention.dense",
               "mlp.dense_h_to_4h", "mlp.dense_4h_to_h")


def scales_aux_bytes(reps):
    """Actual byte-split rANS bytes of all scales (+len fields/freqs)."""
    flo, fhi = entropy.pooled_fp16_freq([r.scales for r in reps.values()])
    total = flo.nbytes + fhi.nbytes
    for rep in reps.values():
        stream, lengths = entropy.encode_fp16_split(rep.scales, flo, fhi)
        total += len(stream) + 4 * len(lengths)
    return int(total)


def affine_one(name, reps, raw, W, cap_dense, quant_cap):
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
    alpha = 1.0 + SHRINKAGE * (alpha - 1.0)
    beta = SHRINKAGE * beta
    rep = reps[name]
    reps[name] = codec.ScaledAdditiveRepresentation(
        rep.codes, rep.codebooks,
        (rep.scales.astype(np.float32) * alpha[:, None]).astype(np.float16),
        rep.shape, dim=rep.dim, group=rep.group)
    raw[bias_name] = (bias + beta).astype(np.float16)
    return float(alpha.mean()), float(np.abs(beta).mean())


def drop_last_stage(name, reps, W, x):
    rep = reps[name]
    cand = codec.ScaledAdditiveRepresentation(
        rep.codes[:-1], rep.codebooks[:-1], rep.scales, rep.shape,
        dim=rep.dim, group=rep.group)
    reps[name] = codec.fit_scales_output_matching(W[name], cand, x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycle", type=int, choices=(45, 46, 47), required=True)
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    a = ap.parse_args()
    cycle = a.cycle
    ck = Path.home() / "workspace/.hpsi-checkpoint"
    container_out = str(ck / f"hpsi-predictive-alloc{cycle}.hpsi")
    result_out = Path(__file__).parent / f"results/predictive_alloc{cycle}.json"
    prior = json.load(open(Path(__file__).parent
                           / "results/predictive_alloc44.json"))
    fp16_ppl = prior["fp16_ppl"]
    base_cal_b_nll = prior["cal_b"]["base_nll"]
    fp16_cal_b_nll = prior["cal_b"]["fp16_nll"]
    t0 = time.perf_counter(); phases = {}
    W = F.load_weights(a.model_file)
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    cal = np.array(encode(F.CAL)[:512]); ids = np.array(encode(F.EVAL)[:512])
    cal_b = np.array(encode(CAL_B)[:512])
    assert len({hashlib.sha256(t.encode()).hexdigest()
                for t in (F.CAL, CAL_B, F.EVAL)}) == 3
    cap_a = {}; F.forward(W, cal, capture=cap_a)
    src = load_encoded(str(ck / "hpsi-predictive-alloc39.hpsi"))
    assert src.residual == ()
    fp16_linears = sum(W[n].size for n in linear_names(6)) * 2
    reps = dict(src.reps)
    raw = {n: arr.astype(np.float16) for n, arr in src.raw.items()}
    mse_ratio_a, alpha_stats = {}, {}

    def refit(name, x):
        before = codec.scaled_output_mse(W[name], reps[name], cap_a[name])
        reps[name] = codec.refine_codebooks_hessian(W[name], reps[name], x)
        mse_ratio_a[name] = (codec.scaled_output_mse(
            W[name], reps[name], cap_a[name]) / before)
        print("refit", name, round(mse_ratio_a[name], 4),
              round(time.perf_counter() - t0), flush=True)

    if cycle in (45, 46):
        for n in sorted(reps):
            refit(n, cap_a[n])
        phases["refit_s"] = time.perf_counter() - t0
        if cycle == 45:
            drop_last_stage(DROP_TENSOR, reps, W, cap_a[DROP_TENSOR])
        model_q = ExperimentalModel(
            reps=reps, raw={n: v.astype(np.float32) for n, v in raw.items()},
            layers=6, manifest={}, residual=())
        quant_cap = capture_inputs(model_q, [cal])
        for n in sorted(reps):
            alpha_stats[n] = affine_one(n, reps, raw, W, cap_a, quant_cap)
    else:  # 47 sequential, layer by layer
        for layer in range(6):
            model_q = ExperimentalModel(
                reps=reps,
                raw={n: v.astype(np.float32) for n, v in raw.items()},
                layers=6, manifest={}, residual=())
            quant_cap = capture_inputs(model_q, [cal])
            for suffix in LAYER_ORDER:
                n = f"gpt_neox.layers.{layer}.{suffix}.weight"
                refit(n, quant_cap[n])
                if n == DROP_TENSOR:
                    drop_last_stage(n, reps, W, quant_cap[n])
                alpha_stats[n] = affine_one(n, reps, raw, W, cap_a,
                                            quant_cap)
            print("layer done", layer, round(time.perf_counter() - t0),
                  flush=True)
    phases["calibration_s"] = time.perf_counter() - t0

    aux_before = scales_aux_bytes(reps)
    snap_stats = None
    if cycle in (45, 47):
        rel = []
        for n in sorted(reps):
            snapped = codec.snap_scales_mantissa(reps[n], SNAP_KEEP_BITS)
            old = reps[n].scales.astype(np.float32)
            rel.append(((snapped.scales.astype(np.float32) - old)
                        / np.maximum(np.abs(old), 1e-30)).ravel())
            reps[n] = snapped
        rel = np.concatenate(rel)
        aux_after = scales_aux_bytes(reps)
        snap_stats = dict(keep_bits=SNAP_KEEP_BITS,
                          scales_aux_bytes_before=aux_before,
                          scales_aux_bytes_after=aux_after,
                          scales_aux_saving_bytes=aux_before - aux_after,
                          rel_rms=float(np.sqrt((rel ** 2).mean())),
                          rel_max=float(np.abs(rel).max()))
        print("snap", snap_stats, flush=True)
    else:
        aux_after = aux_before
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
                for n in reps)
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
        np.array_equal(reps[n].codes, src.reps[n].codes[:reps[n].stages])
        for n in reps))
    checks["provenance_verified_ok"] = bool(
        model.provenance_manifest is not None)
    if cycle in (45, 47):
        checks["snap_grid_ok"] = bool(all(
            ((reps[n].scales.view(np.uint16) & 0xF) == 0).all()
            for n in reps))
        checks["one_drop_ok"] = bool(
            reps[DROP_TENSOR].stages == src.reps[DROP_TENSOR].stages - 1
            and all(reps[n].stages == src.reps[n].stages
                    for n in reps if n != DROP_TENSOR))
    if cycle == 46:
        checks["no_drop_ok"] = bool(all(
            reps[n].stages == src.reps[n].stages for n in reps))
    passed = bool(all(checks.values()))
    mech = {45: "refit+1drop L5 mlp4h2h+afim+snap scales keep6",
            46: "refit+afim sem drop sem snap (isolado)",
            47: "sequencial camada-a-camada refit+afim+1drop L5+snap keep6"}
    r = dict(experiment=f"alloc{cycle} {mech[cycle]}, gate CAL_B, signed, "
                        "not G0",
             g0_approved=False, cycle=cycle, mechanism=mech[cycle],
             thresholds=dict(max_ppl_degradation=MAX_DEGRADATION,
                             min_linears_compression=MIN_COMPRESSION,
                             cal_b_max_nll_delta_vs_base=CAL_B_MAX_NLL_DELTA,
                             shrinkage=SHRINKAGE,
                             snap_keep_bits=(SNAP_KEEP_BITS
                                             if cycle in (45, 47) else None),
                             drop_tensor=(DROP_TENSOR
                                          if cycle in (45, 47) else None),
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
             snap=snap_stats, scales_aux_bytes=int(aux_after),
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
