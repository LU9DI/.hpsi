"""alloc57/58/59 robustez: calibracao multi-dominio (pre-reg).

Contexto: alloc54 snap fino scales7/cb6 CAL_B delta-0,00105, mas
alloc56 FALHOU fatias intocadas D+1,188% E+10,313% pooled+5,652%
spread9,14pp: robustez e o gargalo, CAL_B nao preve fatia nova.
B/C/D/E QUEIMADAS: nao selecionar/medir nelas (so hash p/ distincao).
Hipotese: refit/afim calibrados so em CAL_A (512 tok, 1 dominio)
sobreajustam; calibracao ampla reduz variancia entre dominios.
G0 NAO aprovado. Selecao SOMENTE por CAL_B (gate, nunca calibrado
aqui); veredito em fatias novas intocadas EVAL_F/G (alloc59).

57 multi-dominio: refit Hessian center_shrinkage0,50 + afim0,25
  sobre CAL_A+CAL_RAIL+CAL_BODY+CAL_MARKET (512 tok cada, topicos
  disjuntos de CAL_B e das fatias queimadas/novas), snap scales7/cb6
  (alloc54) e scales6/cb6. PASSOU iff >=1 variante comp honesta
  >=3,50x E CAL_B delta<=+0,00069 (alloc50) E dense0 E peak<fp16 E
  roundtrip exato E provenance E churn0.
58 shrinkage de centro maior no multi-dominio: center_shrinkage
  {1,0; 2,0} (0,50=alloc57), afim0,25, snap7/cb6. PASSOU iff >=1
  comp>=3,50x E CAL_B delta<=-0,00105 (alloc54) E checks comuns.
59 veredito fatia intocada: candidato = variante 57/58 elegivel
  (comp>=3,50x, CAL_B delta<=+0,006, checks ok) de MENOR delta
  CAL_B (alloc54 ja falhou robustez, nao e fallback). EVAL_F teatro
  + EVAL_G aviacao, 512+512, nunca usadas. PASSOU iff cada<=5% E
  pooled<=5% E spread<=3pp E comp>=3,50x E checks comuns. alloc54
  nas mesmas fatias e diagnostico pos-veredito, nao altera nada.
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
    ExperimentalModel, input_fingerprint, load_encoded)
from alloc48_50 import affine_one, snap_all
from alloc51_53 import CK, common, finish, signed_model
from alloc54_56 import (ALLOC50_DELTA, EVAL_D, EVAL_E, churn_ok, ctx,
                        variant)
from pipeline_stability import CAL_B, EVAL_B, EVAL_C
from predictive_alloc42 import capture_inputs

MIN_COMP, MAX_DEG, MAX_SPREAD = 3.50, 0.05, 0.03
ALLOC54_DELTA = -0.0010505914688110352
CAL_RAIL = ("A railway timetable is a promise made of steel and "
"clocks: signals clear a path, points switch a train from one line "
"to another, and drivers brake early because a loaded freight "
"train needs a long distance to stop. Engineers inspect rails for "
"cracks, grease the bearings of each axle, and replace worn sleepers "
"before winter. When fog covers the valley, dispatchers slow every "
"service, passengers wait with hot tea, and the station announcer "
"repeats each delay until the platforms empty. ") * 8
CAL_BODY = ("The human heart beats about one hundred thousand times "
"a day, pushing blood through arteries to muscles, organs and skin. "
"Doctors listen for murmurs, measure pressure in the arm, and ask "
"about sleep, exercise and family history before ordering tests. "
"When a patient arrives with chest pain, nurses attach electrodes, "
"take blood samples and watch the monitor while the physician "
"decides whether medicine, rest or surgery is the safest course. "
"Recovery often depends on small habits repeated daily. ") * 8
CAL_MARKET = ("A street market opens before dawn as traders unload "
"crates of oranges, onions, herbs and dried beans from small "
"trucks. Prices change with the weather, the harvest and the cost "
"of fuel, so experienced buyers compare stalls before they commit. "
"Credit is recorded in worn notebooks, change is counted twice, "
"and unsold fish must be iced again or discounted by noon. By "
"evening the square is swept, crates are stacked, and accounts are "
"settled in cash. ") * 8
EVAL_F = ("A small theatre company rehearses in a borrowed hall, "
"marking the stage with tape while the director argues about pace, "
"silence and where the audience should look. Actors learn lines, "
"miss cues, laugh, and begin again until a scene that felt false "
"suddenly holds together. Costumes are sewn from old curtains, "
"lights are borrowed from a school, and posters appear in shop "
"windows. On opening night, nervous hands check props twice "
"before the curtain rises. ") * 8
EVAL_G = ("An airport at dawn is a choreography of fuel trucks, "
"baggage carts and crews walking around aircraft with torches. "
"Pilots study weather charts, calculate weight and fuel, and "
"brief the cabin crew before passengers board. Controllers space "
"departures so that wakes from one jet do not disturb the next, "
"while mechanics sign logbooks for every inspection. When storms "
"close a runway, airlines rebook travellers, hand out meal "
"vouchers and wait for the sky to clear. ") * 8
CAL_TEXTS = {"cal_a": F.CAL, "cal_rail": CAL_RAIL,
             "cal_body": CAL_BODY, "cal_market": CAL_MARKET}


def cal_ids(encode):
    ids = {k: np.array(encode(v)[:512]) for k, v in CAL_TEXTS.items()}
    assert all(len(v) == 512 for v in ids.values()), \
        {k: len(v) for k, v in ids.items()}
    return ids


def refit_affine(a, encode, src, shrink):
    """Refit+afim multi-dominio; devolve reps/raw pre-snap."""
    ids = cal_ids(encode)
    W = F.load_weights(a.model_file)
    caps = []
    for tok in ids.values():
        cap = {}; F.forward(W, tok, capture=cap); caps.append(cap)
    cap_dense = {n: np.concatenate([c[n] for c in caps])
                 for n in caps[0]}
    reps = dict(src.reps)
    raw = {n: arr.astype(np.float16) for n, arr in src.raw.items()}
    t0 = time.perf_counter()
    for n in sorted(reps):
        reps[n] = codec.refine_codebooks_hessian(
            W[n], reps[n], cap_dense[n], center_shrinkage=shrink)
    print("refit_s", shrink, round(time.perf_counter() - t0),
          flush=True)
    model_q = ExperimentalModel(
        reps=reps, raw={n: v.astype(np.float32)
                        for n, v in raw.items()},
        layers=6, manifest={}, residual=())
    quant_cap = capture_inputs(model_q, list(ids.values()))
    for n in sorted(reps):
        affine_one(n, reps, raw, W, cap_dense, quant_cap, 0.25)
    print("affine_s", shrink, round(time.perf_counter() - t0),
          flush=True)
    return reps, raw, ids


def run_variant(reps, raw, tag, sk, ck_, cal_b, fp16, base_nll):
    r2, raw2 = dict(reps), dict(raw)
    snap = snap_all(r2, sk, ck_)
    v = variant(r2, raw2, tag, cal_b, fp16, base_nll)
    v.update(snap_scales_keep=sk, snap_codebooks_keep=ck_, snap=snap)
    return v


def cycle57(a):
    encode, cal_b, base_nll, src, fp16 = ctx(a)
    reps, raw, ids = refit_affine(a, encode, src, 0.50)
    variants = {}
    for sk, ck_ in ((7, 6), (6, 6)):
        tag = f"alloc57-multical-scales{sk}_cb{ck_}"
        variants[tag] = run_variant(reps, raw, tag, sk, ck_,
                                    cal_b, fp16, base_nll)
    passed = any(v["eligible"]
                 and v["cal_b"]["delta_vs_base"] <= ALLOC50_DELTA
                 for v in variants.values())
    return finish(57, dict(
        experiment="alloc57 refit0.50+afim0.25 multi-dominio "
                   "CAL_A+rail+body+market 4x512 snap7/6,6/6 gate "
                   "CAL_B, signed, not G0",
        g0_approved=False, cycle=57,
        thresholds=dict(min_linears_compression=MIN_COMP,
                        cal_b_max_delta_vs_alloc50=ALLOC50_DELTA),
        inputs={k: input_fingerprint(CAL_TEXTS[k], ids[k])
                for k in ids},
        fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
        variants=variants,
        checks=dict(any_variant_not_worse_than_alloc50=bool(passed)),
        verdict="PASSOU" if passed else "FALHOU"))


def cycle58(a):
    encode, cal_b, base_nll, src, fp16 = ctx(a)
    variants, ids = {}, None
    for shrink in (1.0, 2.0):
        reps, raw, ids = refit_affine(a, encode, src, shrink)
        tag = f"alloc58-multical-shrink{shrink}"
        v = run_variant(reps, raw, tag, 7, 6, cal_b, fp16, base_nll)
        v.update(center_shrinkage=shrink)
        variants[tag] = v
    passed = any(v["eligible"]
                 and v["cal_b"]["delta_vs_base"] <= ALLOC54_DELTA
                 for v in variants.values())
    return finish(58, dict(
        experiment="alloc58 multi-dominio center_shrinkage{1,2} "
                   "afim0.25 snap7/6 gate CAL_B, signed, not G0",
        g0_approved=False, cycle=58,
        thresholds=dict(min_linears_compression=MIN_COMP,
                        cal_b_max_delta_vs_alloc54=ALLOC54_DELTA),
        inputs={k: input_fingerprint(CAL_TEXTS[k], ids[k])
                for k in ids},
        fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
        variants=variants,
        checks=dict(any_variant_not_worse_than_alloc54=bool(passed)),
        verdict="PASSOU" if passed else "FALHOU"))


def cycle59(a):
    encode, cal_b, base_nll, src, fp16 = ctx(a)
    texts = {"eval_f_theatre": EVAL_F, "eval_g_aviation": EVAL_G}
    ids = {k: np.array(encode(v)[:512]) for k, v in texts.items()}
    assert all(len(v) == 512 for v in ids.values())
    all_texts = [F.CAL, CAL_RAIL, CAL_BODY, CAL_MARKET, CAL_B,
                 F.EVAL, EVAL_B, EVAL_C, EVAL_D, EVAL_E,
                 EVAL_F, EVAL_G]
    hashes = {hashlib.sha256(t.encode()).hexdigest()
              for t in all_texts}
    cands = []
    for cyc in (57, 58):
        d = json.load(open(Path(__file__).parent
                           / f"results/predictive_alloc{cyc}.json"))
        for tag, v in d["variants"].items():
            if v["eligible"]:
                cands.append((v["cal_b"]["delta_vs_base"], tag, v))
    assert cands, "nenhuma variante elegivel 57/58"
    cands.sort(key=lambda x: x[0])
    _, tag, sel = cands[0]
    cand = load_encoded(sel["container_unsigned"])
    reps = dict(cand.reps)
    raw = {n: arr.astype(np.float16) for n, arr in cand.raw.items()}
    sel_info = dict(tag=tag, cal_b_delta=cands[0][0],
                    source="min CAL_B delta entre elegiveis 57/58")
    print("selected", sel_info, flush=True)
    model, info = signed_model(reps, raw, "alloc59")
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
    comp, peak, checks = common(model, fp16, info, churn_ok(reps))
    checks.update(each_slice_ppl_ok=bool(all(d <= MAX_DEG
                                             for d in degs)),
                  pooled_ppl_ok=bool(pooled <= MAX_DEG),
                  spread_ok=bool(spread <= MAX_SPREAD),
                  cal_eval_distinct_ok=bool(
                      len(hashes) == len(all_texts)))
    passed = all(checks.values())
    a54 = load_encoded(str(
        CK / "hpsi-predictive-alloc54-scales7_cb6.unsigned.hpsi"))
    diag = {k: a54.perplexity(tok)[0] / slices[k]["fp16_ppl"] - 1
            for k, tok in ids.items()}
    print("alloc54_diag_degradation", diag, flush=True)
    return finish(59, dict(
        experiment="alloc59 veredito candidato multi-dominio "
                   "selecionado por CAL_B em fatias novas intocadas "
                   "EVAL_F/G 512+512, signed, not G0",
        g0_approved=False, cycle=59, selected=sel_info,
        thresholds=dict(max_each_slice_degradation=MAX_DEG,
                        max_pooled_degradation=MAX_DEG,
                        max_spread_pp=MAX_SPREAD,
                        min_linears_compression=MIN_COMP),
        inputs={k: input_fingerprint(texts[k], ids[k]) for k in texts},
        fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
        slices=slices, pooled_degradation=pooled, spread=spread,
        compression=comp,
        margin_bytes=fp16 / MIN_COMP - model.linears_payload_bytes,
        provenance_overhead_bytes=info["provenance_overhead_bytes"],
        alloc54_diagnostic_degradation=diag,
        dense_bytes_materialized=int(
            model.stats.dense_weight_bytes_materialized),
        allocation_probe=peak, checks=checks,
        verdict="PASSOU" if passed else "FALHOU"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycle", type=int, choices=(57, 58, 59),
                    required=True)
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    a = ap.parse_args()
    return {57: cycle57, 58: cycle58, 59: cycle59}[a.cycle](a)


if __name__ == "__main__":
    raise SystemExit(main())
