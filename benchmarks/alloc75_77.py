"""alloc75/76/77 damping {2.25,2.75} + refit seletivo MLP (pre-reg).

Contexto: alloc72 damping2.5 CAL_B delta-0.0067768096923828125
comp3.5033x PASSOU; alloc73 2a passagem damping3.0 FALHOU (como
63/67/70); alloc74 PASSOU fatias intocadas P+1.252% Q+0.774%
pooled+1.013% spread0.48pp. B-Q QUEIMADAS: nao selecionar/medir
nelas (so hash p/ distincao). G0 NAO aprovado, nao declarar.
AGPL provavel NAO aplicada. Selecao SOMENTE por CAL_B.
Base=alloc58/72: calibracao 4x512, shrink2.0, afim0.25, snap7/6.
Gate comum 75/76: PASSOU iff >=1 variante elegivel comp>=3.50x
honesta incl provenance E CAL_B delta<-0.006777 (alloc72
damping2.5, estrito) E dense0 E peak<fp16 E roundtrip exato E
provenance E churn0.
75 damping Hessian {2.25;2.75} (refina em torno do otimo 2.5:
   2.0->-0.005822, 2.5->-0.006777, 3.0->-0.006249).
76 variacao estrutural distinta nunca tentada: refit Hessian
   SELETIVO so nas linears MLP (dense_h_to_4h/dense_4h_to_h,
   damping2.5); atencao (query_key_value/dense) SEM refit
   (reps alloc39 intactas), afim0.25 em todas. Refits anteriores
   sempre cobriram todas as linears; 2a passagem NAO repetida
   (reprovou 63/67/70/73). Hipotese: atencao overfita a
   calibracao no refit e MLP concentra os parametros.
77 veredito: candidato=min CAL_B entre elegiveis 75/76; SOMENTE
   se delta<-0.006777 mede fatias novas intocadas EVAL_R vinhedo
   + EVAL_S orquestra 512+512 (senao FALHOU sem queimar R/S).
   PASSOU iff cada<=5% E pooled<=5% E spread<=3pp E comp>=3.50x
   E checks comuns. Negativos registrados nos JSONs, sem
   re-selecao, mesmo destaque que positivos.
Assinado efemero, overhead no payload honesto. Sem download.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi.experimental_pipeline import input_fingerprint, load_encoded
from alloc48_50 import snap_all
from alloc51_53 import common, finish, signed_model
from alloc54_56 import EVAL_D, EVAL_E, churn_ok, ctx, variant
from alloc57_59 import CAL_TEXTS, EVAL_F, EVAL_G
from alloc60_62 import CAL_TEXTS as CAL8, EVAL_H, EVAL_I
from alloc63_65 import EVAL_J, EVAL_K, build
from alloc66_68 import EVAL_L, EVAL_M
from alloc69_71 import EVAL_N, EVAL_O
from alloc72_74 import EVAL_P, EVAL_Q
from alloc48_50 import affine_one
from hpsi import codec
from hpsi.experimental_pipeline import ExperimentalModel
from predictive_alloc42 import capture_inputs
import time
from pipeline_stability import CAL_B, EVAL_B, EVAL_C

MIN_COMP, MAX_DEG, MAX_SPREAD = 3.50, 0.05, 0.03
ALLOC72_DELTA = -0.006777
EVAL_R = ("Harvest crews move through the vineyard at dawn: "
"pickers clip bunches into crates, the tractor ferries them to "
"the crush pad, and the winemaker tastes juice from each tank "
"to judge sugar and acid. Nets keep starlings off the ripest "
"rows, barrels are steamed and rolled into the cellar, and by "
"evening the first must is already foaming in the fermenters. ") * 8
EVAL_S = ("An orchestra rehearses in a hall with tall windows: "
"the conductor stops the strings to fix a bowing, brass players "
"empty water valves between phrases, and the timpanist tunes "
"each drum by ear. Scores are marked in pencil, stands are "
"shared in pairs, and when the full ensemble finally plays the "
"opening together the sound fills the room like weather. ") * 8


def build_mlp_only(a, encode, src, damping=2.5):
    ids = {k: np.array(encode(v)[:512]) for k, v in CAL_TEXTS.items()}
    assert all(len(v) == 512 for v in ids.values())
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
        if ".mlp." in n:
            reps[n] = codec.refine_codebooks_hessian(
                W[n], reps[n], cap_dense[n], center_shrinkage=2.0,
                damping=damping)
    print("refit_mlp_only_s", round(time.perf_counter() - t0),
          flush=True)
    mq = ExperimentalModel(
        reps=reps, raw={n: v.astype(np.float32)
                        for n, v in raw.items()},
        layers=6, manifest={}, residual=())
    qcap = capture_inputs(mq, list(ids.values()))
    for n in sorted(reps):
        affine_one(n, reps, raw, W, cap_dense, qcap, 0.25)
    print("affine_s", round(time.perf_counter() - t0), flush=True)
    return reps, raw, ids


def run_variants(a, cycle, specs, experiment):
    encode, cal_b, base_nll, src, fp16 = ctx(a)
    variants, ids = {}, None
    for tag, kw in specs:
        reps, raw, ids = (build_mlp_only(a, encode, src, damping=kw['damping'])
                          if kw.get('mlp_only')
                          else build(a, encode, src, **kw))
        snap = snap_all(reps, 7, 6)
        v = variant(reps, raw, tag, cal_b, fp16, base_nll)
        v.update(snap_scales_keep=7, snap_codebooks_keep=6,
                 snap=snap, **kw)
        variants[tag] = v
    passed = any(v["eligible"]
                 and v["cal_b"]["delta_vs_base"] < ALLOC72_DELTA
                 for v in variants.values())
    return finish(cycle, dict(
        experiment=experiment, g0_approved=False, cycle=cycle,
        thresholds=dict(min_linears_compression=MIN_COMP,
                        cal_b_delta_strictly_below_alloc72=
                        ALLOC72_DELTA),
        inputs={k: input_fingerprint(CAL_TEXTS[k], ids[k])
                for k in ids},
        fixture=dict(size=F.EXPECTED_SIZE,
                     sha256=F.EXPECTED_SHA256),
        variants=variants,
        checks=dict(any_variant_better_than_alloc72=bool(passed)),
        verdict="PASSOU" if passed else "FALHOU"))


def cycle77(a):
    cands = []
    for cyc in (75, 76):
        d = json.load(open(Path(__file__).parent
                           / f"results/predictive_alloc{cyc}.json"))
        for tag, v in d["variants"].items():
            if v["eligible"]:
                cands.append((v["cal_b"]["delta_vs_base"], tag, v))
    cands.sort(key=lambda x: x[0])
    if not cands or cands[0][0] >= ALLOC72_DELTA:
        return finish(77, dict(
            experiment="alloc77 sem candidato 75/76 melhor que "
                       "alloc72 em CAL_B; R/S nao medidas/"
                       "preservadas, not G0",
            g0_approved=False, cycle=77,
            thresholds=dict(cal_b_delta_strictly_below_alloc72=
                            ALLOC72_DELTA),
            best_cal_b_delta=cands[0][0] if cands else None,
            best_tag=cands[0][1] if cands else None,
            checks=dict(candidate_better_than_alloc72=False),
            verdict="FALHOU"))
    _, tag, sel = cands[0]
    encode, cal_b, base_nll, src, fp16 = ctx(a)
    texts = {"eval_r_vineyard": EVAL_R, "eval_s_orchestra": EVAL_S}
    ids = {k: np.array(encode(v)[:512]) for k, v in texts.items()}
    assert all(len(v) == 512 for v in ids.values())
    all_texts = list(CAL8.values()) + [CAL_B, F.EVAL, EVAL_B,
                 EVAL_C, EVAL_D, EVAL_E, EVAL_F, EVAL_G, EVAL_H,
                 EVAL_I, EVAL_J, EVAL_K, EVAL_L, EVAL_M,
                 EVAL_N, EVAL_O, EVAL_P, EVAL_Q,
                 EVAL_R, EVAL_S]
    hashes = {hashlib.sha256(t.encode()).hexdigest()
              for t in all_texts}
    cand = load_encoded(sel["container_unsigned"])
    reps = dict(cand.reps)
    raw = {n: arr.astype(np.float16) for n, arr in cand.raw.items()}
    sel_info = dict(tag=tag, cal_b_delta=cands[0][0],
                    source="min CAL_B delta entre elegiveis 75/76")
    print("selected", sel_info, flush=True)
    model, info = signed_model(reps, raw, "alloc77")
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
    return finish(77, dict(
        experiment="alloc77 veredito candidato 75/76 selecionado "
                   "por CAL_B em fatias novas intocadas EVAL_R/S "
                   "512+512, signed, not G0",
        g0_approved=False, cycle=77, selected=sel_info,
        thresholds=dict(max_each_slice_degradation=MAX_DEG,
                        max_pooled_degradation=MAX_DEG,
                        max_spread_pp=MAX_SPREAD,
                        min_linears_compression=MIN_COMP,
                        cal_b_delta_strictly_below_alloc72=
                        ALLOC72_DELTA),
        inputs={k: input_fingerprint(texts[k], ids[k])
                for k in texts},
        fixture=dict(size=F.EXPECTED_SIZE,
                     sha256=F.EXPECTED_SHA256),
        slices=slices, pooled_degradation=pooled, spread=spread,
        compression=comp,
        margin_bytes=fp16 / MIN_COMP - model.linears_payload_bytes,
        provenance_overhead_bytes=info["provenance_overhead_bytes"],
        dense_bytes_materialized=int(
            model.stats.dense_weight_bytes_materialized),
        allocation_probe=peak, checks=checks,
        verdict="PASSOU" if all(checks.values()) else "FALHOU"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycle", type=int, choices=(75, 76, 77),
                    required=True)
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    a = ap.parse_args()
    if a.cycle == 75:
        return run_variants(
            a, 75, [(f"alloc75-damping{d}", dict(damping=d))
                    for d in (2.25, 2.75)],
            "alloc75 damping Hessian {2.25,2.75} 4x512 shrink2.0 "
            "afim0.25 snap7/6 gate CAL_B estrito vs alloc72, "
            "signed, not G0")
    if a.cycle == 76:
        return run_variants(
            a, 76, [("alloc76-mlponly-damping2.5",
                     dict(damping=2.5, mlp_only=True))],
            "alloc76 refit Hessian seletivo so MLP damping2.5, "
            "atencao sem refit, 4x512 shrink2.0 afim0.25 snap7/6 "
            "gate CAL_B estrito vs alloc72, signed, not G0")
    return cycle77(a)


if __name__ == "__main__":
    raise SystemExit(main())
