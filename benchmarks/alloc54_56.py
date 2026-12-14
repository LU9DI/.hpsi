"""alloc54/55/56: financiar qualidade c/ margem + shrinkage (pre-reg).

Contexto: alloc50 +4,101% EVAL_A comp3,5092x margem28.339B gate
CAL_B delta+0,00069; alloc51 FALHOU fatias novas (EVAL_B +5,722%,
pooled +5,056%): nao generaliza. EVAL_B/C QUEIMADAS: diagnostico,
NAO selecionar nelas (nem medir aqui). alloc52: snap mais grosso
da margem 46-57kB c/ gate CAL_B ok. Gargalo=qualidade/robustez.
G0 NAO aprovado. Selecao de candidato SOMENTE por CAL_B (gate);
veredito final em fatias novas intocadas EVAL_D/E (alloc56).

54 financiar qualidade com a margem: refaz refit Hessian
  center_shrinkage0,50+afim0,25 (reproducao alloc50 pre-snap;
  sanidade: snap6/6 == reps alloc50 exato, registrado) e testa
  snap mais fino pago pela margem: scales7/cb6, scales6/cb7,
  scales5/cb7. PASSOU iff >=1 variante comp honesta>=3,50x E
  CAL_B delta<=+0,00069 (nao pior que alloc50) E dense0 E
  peak<fp16 E roundtrip exato E provenance E churn0.
55 shrinkage sweep afim: do reps pos-refit pre-afim salvo no 54,
  fator {0; 0,125; 0,5} (0,25=alloc50, referencia conhecida) +
  snap6/6. PASSOU iff >=1 comp>=3,50x E CAL_B delta<+0,00069
  (melhora estrita vs alloc50) E checks comuns.
56 veredito fatia intocada: candidato = variante 54/55 elegivel
  (comp>=3,50x, CAL_B delta<=+0,006, checks ok) de MENOR delta
  CAL_B; se nenhuma, alloc50. EVAL_D/E novas 512+512, nunca
  usadas. PASSOU iff cada fatia <=5% E pooled<=5% E spread<=3pp
  E comp>=3,50x E checks comuns. alloc50 nas mesmas fatias e
  diagnostico pos-veredito, nao altera selecao/veredito.
Assinado efemero, overhead no payload honesto. Sem download.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi import codec
from hpsi.experimental_pipeline import (
    EncodedModel, ExperimentalModel, input_fingerprint, load_encoded,
    write_encoded)
from alloc48_50 import affine_one, snap_all
from alloc51_53 import CK, common, finish, signed_model
from pipeline_stability import CAL_B, EVAL_B, EVAL_C
from predictive_alloc42 import capture_inputs

MIN_COMP, MAX_DEG, MAX_SPREAD = 3.50, 0.05, 0.03
GATE_DELTA = 0.006
ALLOC50_DELTA = 0.0006926059722900391
EVAL_D = ("Mountain weather changes quickly when warm air from the "
"valley rises over cold ridges, building clouds that drop rain on "
"one slope and leave the other dry. Farmers watch the sky, repair "
"fences before winter, and store grain in dry barns. A narrow road "
"climbs through pine forest to a village where the school, the "
"mill and the chapel share one square, and travellers rest beside "
"the fountain before descending to the plain. ") * 8
EVAL_E = ("A public library lends far more than books: children hear "
"stories in the morning, students share long tables in the "
"afternoon, and neighbours meet to repair bicycles, practise "
"languages or plan the street festival. Librarians catalogue maps, "
"recordings and local photographs so that a town can remember its "
"own past. When the reading room closes, the last bus carries "
"readers home through quiet streets lit by shop windows. ") * 8


def churn_ok(reps):
    base = load_encoded(str(CK / "hpsi-predictive-alloc39.hpsi"))
    return all(np.array_equal(reps[n].codes, base.reps[n].codes)
               and reps[n].stages == base.reps[n].stages for n in reps)


def variant(reps, raw, tag, cal_b, fp16_linears, base_nll):
    model, info = signed_model(reps, raw, tag)
    _, nll = model.perplexity(cal_b)
    comp, peak, checks = common(model, fp16_linears, info,
                                 churn_ok(reps))
    out = dict(tag=tag, compression=comp,
               margin_bytes=fp16_linears / MIN_COMP
               - model.linears_payload_bytes,
               linears_payload_bytes=model.linears_payload_bytes,
               provenance_overhead_bytes=info["provenance_overhead_bytes"],
               cal_b=dict(base_nll=base_nll, candidate_nll=nll,
                          delta_vs_base=nll - base_nll),
               container_unsigned=str(CK / f"hpsi-predictive-{tag}.unsigned.hpsi"),
               dense_bytes_materialized=int(
                   model.stats.dense_weight_bytes_materialized),
               allocation_probe=peak, checks=checks,
               eligible=bool(all(checks.values())
                             and nll - base_nll <= GATE_DELTA))
    print(tag, round(comp, 4), round(out["margin_bytes"]),
          out["cal_b"]["delta_vs_base"], checks, flush=True)
    return out


def ctx(a):
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    cal_b = np.array(encode(CAL_B)[:512])
    prior = json.load(open(Path(__file__).parent
                           / "results/predictive_alloc44.json"))
    src = load_encoded(str(CK / "hpsi-predictive-alloc39.hpsi"))
    fp16_linears = sum(int(np.prod(r.shape))
                       for r in src.reps.values()) * 2
    return encode, cal_b, prior["cal_b"]["base_nll"], src, fp16_linears


def cycle54(a):
    encode, cal_b, base_nll, src, fp16_linears = ctx(a)
    cal = np.array(encode(F.CAL)[:512])
    W = F.load_weights(a.model_file)
    reps = dict(src.reps)
    raw = {n: arr.astype(np.float16) for n, arr in src.raw.items()}
    t0 = time.perf_counter(); cap_a = {}
    F.forward(W, cal, capture=cap_a)
    for n in sorted(reps):
        reps[n] = codec.refine_codebooks_hessian(
            W[n], reps[n], cap_a[n], center_shrinkage=0.50)
    print("refit_s", round(time.perf_counter() - t0), flush=True)
    write_encoded(str(CK / "hpsi-predictive-alloc54-preaffine.unsigned.hpsi"),
                  EncodedModel(reps=reps, raw=raw, layers=6, residual=(),
                               entropy_codes=True, entropy_aux=True))
    model_q = ExperimentalModel(
        reps=reps, raw={n: v.astype(np.float32) for n, v in raw.items()},
        layers=6, manifest={}, residual=())
    quant_cap = capture_inputs(model_q, [cal])
    for n in sorted(reps):
        affine_one(n, reps, raw, W, cap_a, quant_cap, 0.25)
    print("affine_s", round(time.perf_counter() - t0), flush=True)
    # sanidade reproducao: snap6/6 == alloc50
    reps66 = dict(reps); snap_all(reps66, 6, 6)
    a50 = load_encoded(str(CK / "hpsi-predictive-alloc50.unsigned.hpsi"))
    repro = all(np.array_equal(reps66[n].codebooks, a50.reps[n].codebooks)
                and np.array_equal(reps66[n].scales, a50.reps[n].scales)
                and np.array_equal(reps66[n].codes, a50.reps[n].codes)
                for n in reps66)
    print("repro_alloc50_exact", repro, flush=True)
    variants = {}
    for sk, ck_ in ((7, 6), (6, 7), (5, 7)):
        r2, raw2 = dict(reps), dict(raw)
        snap = snap_all(r2, sk, ck_)
        tag = f"alloc54-scales{sk}_cb{ck_}"
        v = variant(r2, raw2, tag, cal_b, fp16_linears, base_nll)
        v.update(snap_scales_keep=sk, snap_codebooks_keep=ck_, snap=snap)
        variants[tag] = v
    passed = any(v["eligible"]
                 and v["cal_b"]["delta_vs_base"] <= ALLOC50_DELTA
                 for v in variants.values())
    return finish(54, dict(
        experiment="alloc54 snap fino financiado pela margem "
                   "(7/6,6/7,5/7) pos refit0.50+afim0.25, gate "
                   "CAL_B, signed, not G0",
        g0_approved=False, cycle=54,
        thresholds=dict(min_linears_compression=MIN_COMP,
                        cal_b_max_delta_vs_alloc50=ALLOC50_DELTA,
                        cal_b_gate_delta=GATE_DELTA),
        inputs=dict(calibration_b=input_fingerprint(CAL_B, cal_b)),
        fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
        repro_alloc50_exact=bool(repro), variants=variants,
        checks=dict(any_variant_not_worse_than_alloc50=bool(passed)),
        verdict="PASSOU" if passed else "FALHOU"))


def cycle55(a):
    encode, cal_b, base_nll, src, fp16_linears = ctx(a)
    cal = np.array(encode(F.CAL)[:512])
    W = F.load_weights(a.model_file)
    pre = load_encoded(
        str(CK / "hpsi-predictive-alloc54-preaffine.unsigned.hpsi"))
    reps0 = dict(pre.reps)
    raw0 = {n: arr.astype(np.float16) for n, arr in pre.raw.items()}
    cap_a = {}; F.forward(W, cal, capture=cap_a)
    model_q = ExperimentalModel(
        reps=reps0,
        raw={n: v.astype(np.float32) for n, v in raw0.items()},
        layers=6, manifest={}, residual=())
    quant_cap = capture_inputs(model_q, [cal])
    variants = {}
    for f in (0.0, 0.125, 0.5):
        reps, raw = dict(reps0), dict(raw0)
        for n in sorted(reps):
            affine_one(n, reps, raw, W, cap_a, quant_cap, f)
        snap = snap_all(reps, 6, 6)
        tag = f"alloc55-affine{f}"
        v = variant(reps, raw, tag, cal_b, fp16_linears, base_nll)
        v.update(affine_shrinkage=f, snap=snap)
        variants[tag] = v
    passed = any(v["eligible"]
                 and v["cal_b"]["delta_vs_base"] < ALLOC50_DELTA
                 for v in variants.values())
    return finish(55, dict(
        experiment="alloc55 shrinkage sweep afim {0,0.125,0.5} "
                   "snap6/6 (0.25=alloc50 ref), gate CAL_B, "
                   "signed, not G0",
        g0_approved=False, cycle=55,
        thresholds=dict(min_linears_compression=MIN_COMP,
                        cal_b_delta_strictly_below_alloc50=ALLOC50_DELTA,
                        cal_b_gate_delta=GATE_DELTA),
        inputs=dict(calibration_b=input_fingerprint(CAL_B, cal_b)),
        fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
        alloc50_reference_delta=ALLOC50_DELTA, variants=variants,
        checks=dict(any_variant_better_than_alloc50=bool(passed)),
        verdict="PASSOU" if passed else "FALHOU"))


def cycle56(a):
    encode, cal_b, base_nll, src, fp16_linears = ctx(a)
    texts = {"eval_d_mountain": EVAL_D, "eval_e_library": EVAL_E}
    ids = {k: np.array(encode(v)[:512]) for k, v in texts.items()}
    assert all(len(v) == 512 for v in ids.values())
    hashes = {hashlib.sha256(t.encode()).hexdigest()
              for t in (F.CAL, CAL_B, F.EVAL, EVAL_B, EVAL_C,
                        EVAL_D, EVAL_E)}
    cands = []
    for cyc in (54, 55):
        d = json.load(open(Path(__file__).parent
                           / f"results/predictive_alloc{cyc}.json"))
        for tag, v in d["variants"].items():
            if v["eligible"]:
                cands.append((v["cal_b"]["delta_vs_base"], tag, v))
    cands.sort(key=lambda x: x[0])
    if cands and cands[0][0] <= ALLOC50_DELTA:
        _, tag, sel = cands[0]
        cand_src = load_encoded(sel["container_unsigned"])
        reps = dict(cand_src.reps)
        raw = {n: arr.astype(np.float16)
               for n, arr in cand_src.raw.items()}
        sel_info = dict(tag=tag, cal_b_delta=cands[0][0],
                        source="min CAL_B delta entre elegiveis 54/55")
    else:
        tag = "alloc50"
        cand_src = load_encoded(
            str(CK / "hpsi-predictive-alloc50.unsigned.hpsi"))
        reps = dict(cand_src.reps)
        raw = {n: arr.astype(np.float16)
               for n, arr in cand_src.raw.items()}
        sel_info = dict(tag=tag, cal_b_delta=ALLOC50_DELTA,
                        source="nenhuma variante <= alloc50; fallback")
    print("selected", sel_info, flush=True)
    model, info = signed_model(reps, raw, "alloc56")
    W = F.load_weights(a.model_file)
    slices = {}
    for k, tok in ids.items():
        fp_ppl, fp_nll = F.ppl(W, tok)
        ppl, nll = model.perplexity(tok)
        slices[k] = dict(tokens=int(len(tok)), fp16_ppl=fp_ppl,
                         fp16_nll=fp_nll, ppl=ppl, nll=nll,
                         degradation=ppl / fp_ppl - 1)
        print(k, slices[k], flush=True)
    w = {k: s["tokens"] - 1 for k, s in slices.items()}
    pooled = float(np.exp(
        sum(slices[k]["nll"] * w[k] for k in w) / sum(w.values())
        - sum(slices[k]["fp16_nll"] * w[k] for k in w)
        / sum(w.values())) - 1)
    degs = [s["degradation"] for s in slices.values()]
    spread = max(degs) - min(degs)
    comp, peak, checks = common(model, fp16_linears, info, churn_ok(reps))
    checks.update(each_slice_ppl_ok=bool(all(d <= MAX_DEG for d in degs)),
                  pooled_ppl_ok=bool(pooled <= MAX_DEG),
                  spread_ok=bool(spread <= MAX_SPREAD),
                  cal_eval_distinct_ok=bool(len(hashes) == 7))
    passed = all(checks.values())
    # diagnostico pos-veredito: alloc50 nas mesmas fatias
    diag = None
    if tag != "alloc50":
        a50 = load_encoded(str(CK / "hpsi-predictive-alloc50.hpsi"))
        diag = {k: a50.perplexity(tok)[0] / slices[k]["fp16_ppl"] - 1
                for k, tok in ids.items()}
        print("alloc50_diag_degradation", diag, flush=True)
    return finish(56, dict(
        experiment="alloc56 veredito candidato selecionado por CAL_B "
                   "em fatias novas intocadas EVAL_D/E 512+512, "
                   "signed, not G0",
        g0_approved=False, cycle=56, selected=sel_info,
        thresholds=dict(max_each_slice_degradation=MAX_DEG,
                        max_pooled_degradation=MAX_DEG,
                        max_spread_pp=MAX_SPREAD,
                        min_linears_compression=MIN_COMP),
        inputs={k: input_fingerprint(texts[k], ids[k]) for k in texts},
        fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
        slices=slices, pooled_degradation=pooled, spread=spread,
        compression=comp,
        margin_bytes=fp16_linears / MIN_COMP
        - model.linears_payload_bytes,
        provenance_overhead_bytes=info["provenance_overhead_bytes"],
        alloc50_diagnostic_degradation=diag,
        dense_bytes_materialized=int(
            model.stats.dense_weight_bytes_materialized),
        allocation_probe=peak, checks=checks,
        verdict="PASSOU" if passed else "FALHOU"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycle", type=int, choices=(54, 55, 56), required=True)
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    a = ap.parse_args()
    return {54: cycle54, 55: cycle55, 56: cycle56}[a.cycle](a)


if __name__ == "__main__":
    raise SystemExit(main())
