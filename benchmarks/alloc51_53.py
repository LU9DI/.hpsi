"""alloc51/52/53: robustez/margem/custo do alloc50 (pre-registrado).

Contexto: alloc48-50 PASSOU 3/3 sem drop (50: +4,101%, 3,5092x,
margem 28.339B, gate CAL_B delta +0,00069), mas evidencia e 1 fixture
pythia-70m, eval/CAL_B 512 tokens. G0 NAO aprovado, sem claim de
generalizacao. Estes ciclos NAO revalidam o aprovado sem motivo:
testam gargalos novos sobre o container alloc50 ja existente
(unsigned fora do Git; re-assinado efemero Ed25519+ML-DSA-65 a cada
ciclo, overhead no payload honesto). Sem refit/afim novos.

51 robustez fatias novas: EVAL_B (ports) e EVAL_C (leaves/code) de
  pipeline_stability, 512 tokens cada (1024 no total), nunca usadas
  na calibracao (CAL_A) nem no gate (CAL_B) do alloc50. Baseline
  fp16 medido no mesmo ciclo. PASSOU iff degradacao de CADA fatia
  <=5% E pooled (NLL medio ponderado) <=5% E spread entre fatias
  <=3pp (precedente pipeline_stability) E comp honesta >=3.50x incl
  provenance E dense=0 E peak<fp16 E roundtrip exato E provenance
  verifica E churn=0 (codes vs alloc39) E hashes cal!=eval.
52 sensibilidade de margem: snap aninhado 1 bit mais grosso a partir
  dos reps alloc50 (keep6->5; grade keep5 e subconjunto da keep6,
  arredondamento duplo possivel e declarado): variante A scales
  keep5+codebooks keep6, variante B scales keep6+codebooks keep5.
  PASSOU iff AMBAS comp honesta >=3.50x (margem>0) E gate CAL_B
  delta<=+0,006 vs base alloc39 E dense=0 E peak<fp16 E roundtrip
  exato E provenance verifica E churn=0 E grade snap sem violacao.
  Mede quanto a margem de 28.339B pode crescer sem quebrar o gate.
53 custo encode/decode container: medianas de 3 repeticoes de
  write_encoded (entropy codes+aux), sign, load+verify provenance,
  inferencia 128 tokens (EVAL_A) vs forward fp16 denso mesmos 128
  tokens na mesma sessao. Orcamentos de engenharia fixados ANTES:
  write<=120s, sign<=30s, load+verify<=60s, inferencia128<=90s,
  razao candidato/fp16<=25x, dense=0, peak<fp16, roundtrip exato,
  comp>=3.50x, provenance verifica. Refit/afim NAO rerodados; custo
  previo registrado no alloc50 (refit 355,9s, calibracao 656,9s) e
  citado, nao revalidado. Tempos absolutos sofrem contencao de CPU;
  razao na mesma sessao e o numero robusto.
PASS nao aprova G0. Sem download; fixture/container fora do Git.
"""
from __future__ import annotations
import argparse, hashlib, json, os, statistics, sys, time, tracemalloc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi import codec, provenance
from hpsi.experimental_pipeline import (
    EncodedModel, input_fingerprint, load_encoded, write_encoded)
from alloc48_50 import snap_all
from pipeline_stability import CAL_B, EVAL_B, EVAL_C

CK = Path.home() / "workspace/.hpsi-checkpoint"
MAX_DEG, MIN_COMP, MAX_SPREAD = 0.05, 3.50, 0.03
CAL_B_MAX_DELTA = 0.006
BUDGET = dict(write_s=120.0, sign_s=30.0, load_verify_s=60.0,
              inference128_s=90.0, ratio_vs_fp16=25.0)


def signed_model(reps, raw, tag):
    enc = EncodedModel(reps=reps, raw=raw, layers=6, residual=(),
                       entropy_codes=True, entropy_aux=True)
    unsigned = str(CK / f"hpsi-predictive-{tag}.unsigned.hpsi")
    signed = str(CK / f"hpsi-predictive-{tag}.hpsi")
    t = time.perf_counter(); write_encoded(unsigned, enc)
    write_s = time.perf_counter() - t
    priv = provenance.generate_signing_keys()
    pub = provenance.public_keys(priv)
    t = time.perf_counter()
    provenance.sign_container_file(
        unsigned, signed, priv,
        claims={"experiment": tag, "g0_approved": False})
    sign_s = time.perf_counter() - t
    t = time.perf_counter()
    model = load_encoded(signed,
                         provenance_policy=provenance.ProvenancePolicy(),
                         trusted_public_keys=pub)
    load_s = time.perf_counter() - t
    exact = all(np.array_equal(model.reps[n].codes, reps[n].codes)
                and np.array_equal(model.reps[n].codebooks,
                                   reps[n].codebooks)
                and np.array_equal(model.reps[n].scales, reps[n].scales)
                for n in reps) and all(
        np.array_equal(model.raw[n], raw[n].astype(np.float32))
        for n in raw)
    overhead = (model.linears_payload_bytes
                - load_encoded(unsigned).linears_payload_bytes)
    return model, dict(write_s=write_s, sign_s=sign_s,
                       load_verify_s=load_s, exact=bool(exact),
                       provenance_overhead_bytes=int(overhead),
                       provenance_verified=bool(
                           model.provenance_manifest is not None))


def probe_peak(model):
    probe = max(model.reps, key=lambda n: int(np.prod(model.reps[n].shape)))
    stats = codec.KernelStats(); tracemalloc.start()
    codec.scaled_additive_kernel(
        np.zeros((1, model.reps[probe].shape[1]), np.float32),
        model.reps[probe], stats)
    peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    return dict(tensor=probe, kernel_peak_bytes=int(peak),
                whole_fp16_bytes=int(np.prod(model.reps[probe].shape)) * 2,
                dense_bytes=int(stats.dense_weight_bytes_materialized))


def base_reps_raw():
    src = load_encoded(str(CK / "hpsi-predictive-alloc50.unsigned.hpsi"))
    assert src.residual == ()
    reps = dict(src.reps)
    raw = {n: arr.astype(np.float16) for n, arr in src.raw.items()}
    fp16_linears = sum(int(np.prod(r.shape)) for r in reps.values()) * 2
    return reps, raw, fp16_linears


def common(model, fp16_linears, info, churn_ok):
    peak = probe_peak(model)
    comp = fp16_linears / model.linears_payload_bytes
    checks = dict(compression_ok=bool(comp >= MIN_COMP),
                  no_dense_ok=bool(
                      model.stats.dense_weight_bytes_materialized == 0),
                  allocation_ok=bool(
                      peak["kernel_peak_bytes"] < peak["whole_fp16_bytes"]
                      and peak["dense_bytes"] == 0),
                  exact_roundtrip_ok=info["exact"],
                  provenance_verified_ok=info["provenance_verified"],
                  zero_churn_ok=bool(churn_ok))
    return comp, peak, checks


def finish(cycle, result):
    out = Path(__file__).parent / f"results/predictive_alloc{cycle}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result.get(k) for k in
                      ("verdict", "checks")}), flush=True)
    return 0 if result["verdict"] == "PASSOU" else 1


def cycle51(a):
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    texts = {"eval_b_ports": EVAL_B, "eval_c_leaves_code": EVAL_C}
    ids = {k: np.array(encode(v)[:512]) for k, v in texts.items()}
    hashes = {hashlib.sha256(t.encode()).hexdigest()
              for t in (F.CAL, CAL_B, F.EVAL, EVAL_B, EVAL_C)}
    reps, raw, fp16_linears = base_reps_raw()
    base39 = load_encoded(str(CK / "hpsi-predictive-alloc39.hpsi"))
    churn_ok = all(np.array_equal(reps[n].codes, base39.reps[n].codes)
                   and reps[n].stages == base39.reps[n].stages
                   for n in reps)
    model, info = signed_model(reps, raw, "alloc51")
    W = F.load_weights(a.model_file)
    slices = {}
    for k, tok in ids.items():
        fp_ppl, fp_nll = F.ppl(W, tok)
        t = time.perf_counter(); ppl, nll = model.perplexity(tok)
        slices[k] = dict(tokens=int(len(tok)), fp16_ppl=fp_ppl,
                         fp16_nll=fp_nll, ppl=ppl, nll=nll,
                         degradation=ppl / fp_ppl - 1,
                         inference_s=time.perf_counter() - t)
        print(k, slices[k], flush=True)
    w = {k: s["tokens"] - 1 for k, s in slices.items()}
    pooled_fp = sum(slices[k]["fp16_nll"] * w[k] for k in w) / sum(w.values())
    pooled_cand = sum(slices[k]["nll"] * w[k] for k in w) / sum(w.values())
    pooled_deg = float(np.exp(pooled_cand - pooled_fp) - 1)
    degs = [s["degradation"] for s in slices.values()]
    spread = max(degs) - min(degs)
    comp, peak, checks = common(model, fp16_linears, info, churn_ok)
    checks.update(
        each_slice_ppl_ok=bool(all(d <= MAX_DEG for d in degs)),
        pooled_ppl_ok=bool(pooled_deg <= MAX_DEG),
        spread_ok=bool(spread <= MAX_SPREAD),
        cal_eval_distinct_ok=bool(len(hashes) == 5))
    passed = all(checks.values())
    return finish(51, dict(
        experiment="alloc51 robustez alloc50 fatias novas EVAL_B/C "
                   "512+512 tokens, signed, not G0",
        g0_approved=False, cycle=51,
        thresholds=dict(max_each_slice_degradation=MAX_DEG,
                        max_pooled_degradation=MAX_DEG,
                        max_spread_pp=MAX_SPREAD,
                        min_linears_compression=MIN_COMP),
        inputs={k: input_fingerprint(texts[k], ids[k]) for k in texts},
        fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
        slices=slices, pooled_degradation=pooled_deg, spread=spread,
        compression=comp, linears_payload_bytes=model.linears_payload_bytes,
        margin_bytes=fp16_linears / MIN_COMP - model.linears_payload_bytes,
        provenance_overhead_bytes=info["provenance_overhead_bytes"],
        container_bytes=model.container_bytes,
        dense_bytes_materialized=int(
            model.stats.dense_weight_bytes_materialized),
        allocation_probe=peak, timings_s={k: info[k] for k in
                                          ("write_s", "sign_s",
                                           "load_verify_s")},
        checks=checks, verdict="PASSOU" if passed else "FALHOU"))


def cycle52(a):
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    cal_b = np.array(encode(CAL_B)[:512])
    prior = json.load(open(Path(__file__).parent
                           / "results/predictive_alloc44.json"))
    base_cal_b_nll = prior["cal_b"]["base_nll"]
    reps0, raw, fp16_linears = base_reps_raw()
    variants = {}
    for tag, (sk, ck_) in {"scales5_codebooks6": (5, 6),
                           "scales6_codebooks5": (6, 5)}.items():
        reps = dict(reps0)
        snap = snap_all(reps, sk, ck_)
        churn_ok = all(np.array_equal(reps[n].codes, reps0[n].codes)
                       and reps[n].stages == reps0[n].stages for n in reps)
        model, info = signed_model(reps, raw, f"alloc52-{tag}")
        _, cand_nll = model.perplexity(cal_b)
        comp, peak, checks = common(model, fp16_linears, info, churn_ok)
        checks.update(
            cal_b_gate_ok=bool(cand_nll <= base_cal_b_nll + CAL_B_MAX_DELTA),
            snap_grid_ok=bool(all(s["grid_violations"] == 0
                                  for s in snap.values())))
        variants[tag] = dict(
            snap_scales_keep=sk, snap_codebooks_keep=ck_, snap=snap,
            compression=comp,
            linears_payload_bytes=model.linears_payload_bytes,
            margin_bytes=fp16_linears / MIN_COMP
            - model.linears_payload_bytes,
            provenance_overhead_bytes=info["provenance_overhead_bytes"],
            cal_b=dict(base_nll=base_cal_b_nll, candidate_nll=cand_nll,
                       delta_vs_base=cand_nll - base_cal_b_nll),
            dense_bytes_materialized=int(
                model.stats.dense_weight_bytes_materialized),
            allocation_probe=peak, checks=checks,
            passed=bool(all(checks.values())))
        print(tag, variants[tag]["compression"],
              variants[tag]["margin_bytes"],
              variants[tag]["cal_b"], checks, flush=True)
    passed = all(v["passed"] for v in variants.values())
    return finish(52, dict(
        experiment="alloc52 sensibilidade margem snap aninhado 1 bit "
                   "mais grosso (scales5/cb6 e scales6/cb5) sobre "
                   "alloc50, gate CAL_B, signed, not G0",
        g0_approved=False, cycle=52,
        thresholds=dict(min_linears_compression=MIN_COMP,
                        cal_b_max_nll_delta_vs_base=CAL_B_MAX_DELTA),
        inputs=dict(calibration_b=input_fingerprint(CAL_B, cal_b)),
        fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
        alloc50_margin_bytes=28339.142857143655,
        variants=variants,
        checks=dict(both_variants_ok=bool(passed)),
        verdict="PASSOU" if passed else "FALHOU"))


def cycle53(a):
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    ids128 = np.array(encode(F.EVAL)[:128])
    reps, raw, fp16_linears = base_reps_raw()
    churn_ok = True  # reps identicos ao alloc50 por construcao
    runs = []
    model = info = None
    for i in range(3):
        model, info = signed_model(reps, raw, "alloc53")
        t = time.perf_counter(); model.perplexity(ids128)
        inf_s = time.perf_counter() - t
        runs.append(dict(write_s=info["write_s"], sign_s=info["sign_s"],
                         load_verify_s=info["load_verify_s"],
                         inference128_s=inf_s))
        print("run", i, runs[-1], flush=True)
    W = F.load_weights(a.model_file)
    fp_runs = []
    for _ in range(3):
        t = time.perf_counter(); F.ppl(W, ids128)
        fp_runs.append(time.perf_counter() - t)
    med = {k: float(statistics.median(r[k] for r in runs)) for k in runs[0]}
    fp_med = float(statistics.median(fp_runs))
    ratio = med["inference128_s"] / fp_med
    comp, peak, checks = common(model, fp16_linears, info, churn_ok)
    checks.update(
        write_budget_ok=bool(med["write_s"] <= BUDGET["write_s"]),
        sign_budget_ok=bool(med["sign_s"] <= BUDGET["sign_s"]),
        load_verify_budget_ok=bool(
            med["load_verify_s"] <= BUDGET["load_verify_s"]),
        inference_budget_ok=bool(
            med["inference128_s"] <= BUDGET["inference128_s"]),
        ratio_budget_ok=bool(ratio <= BUDGET["ratio_vs_fp16"]))
    passed = all(checks.values())
    return finish(53, dict(
        experiment="alloc53 custo encode/decode container alloc50 "
                   "medianas de 3, inferencia128 vs fp16 mesma sessao, "
                   "signed, not G0",
        g0_approved=False, cycle=53, thresholds=BUDGET,
        loadavg=os.getloadavg(), runs=runs, medians_s=med,
        fp16_forward128_runs_s=fp_runs, fp16_forward128_median_s=fp_med,
        ratio_candidate_vs_fp16=ratio,
        prior_alloc50_encode_phases_s=dict(refit_s=355.9,
                                           calibration_s=656.9,
                                           note="registrado alloc50, "
                                                "nao rerodado"),
        compression=comp, linears_payload_bytes=model.linears_payload_bytes,
        margin_bytes=fp16_linears / MIN_COMP - model.linears_payload_bytes,
        provenance_overhead_bytes=info["provenance_overhead_bytes"],
        container_bytes=model.container_bytes,
        dense_bytes_materialized=int(
            model.stats.dense_weight_bytes_materialized),
        allocation_probe=peak, checks=checks,
        verdict="PASSOU" if passed else "FALHOU"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycle", type=int, choices=(51, 52, 53), required=True)
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    a = ap.parse_args()
    return {51: cycle51, 52: cycle52, 53: cycle53}[a.cycle](a)


if __name__ == "__main__":
    raise SystemExit(main())
