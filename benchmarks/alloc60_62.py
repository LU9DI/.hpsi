"""alloc60/61/62 robustez: calibracao 8 dominios + shrink maior (pre-reg).

Contexto: alloc58 multi-dominio 4x512 shrink2.0 CAL_B delta-0,00390
comp3,5032x; alloc59 FALHOU fatias intocadas F+2,995% G+5,506%
pooled+4,245% spread2,51pp. B/C/D/E/F/G QUEIMADAS: nao selecionar/
medir nelas (so hash p/ distincao). Shrinkage de centro melhorou
monotonicamente 0,5->1->2 no CAL_B; hipotese: mais dominios de
calibracao + shrinkage maior reduzem variancia entre dominios.
G0 NAO aprovado. Selecao SOMENTE por CAL_B (gate, nunca calibrado
aqui); veredito em fatias novas intocadas EVAL_H/I (alloc62).

60 calibracao expandida: refit Hessian center_shrinkage2,0 + afim
  0,25 sobre 8x512 (CAL_A+rail+body+market alloc57 + geologia+
  direito+esporte+musica novos, disjuntos de CAL_B/queimadas/novas),
  snap scales7/cb6. PASSOU iff comp honesta>=3,50x E CAL_B
  delta<=-0,003895401954650879 (alloc58-shrink2.0) E dense0 E
  peak<fp16 E roundtrip exato E provenance E churn0.
61 shrinkage maior: mesma calibracao 8x512, center_shrinkage4,0,
  afim0,25, snap7/cb6. PASSOU iff comp>=3,50x E CAL_B delta<
  -0,003895401954650879 (melhora estrita vs alloc58) E checks comuns.
62 veredito fatia intocada: candidato = variante 60/61 elegivel
  (comp>=3,50x, CAL_B delta<=+0,006, checks ok) de MENOR delta
  CAL_B (alloc58 ja falhou robustez, nao e fallback; sem elegivel=
  FALHOU). EVAL_H pesca/oceano + EVAL_I construcao, 512+512, nunca
  usadas. PASSOU iff cada<=5% E pooled<=5% E spread<=3pp E
  comp>=3,50x E checks comuns. alloc58-shrink2 nas mesmas fatias e
  diagnostico pos-veredito, nao altera nada.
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
from alloc54_56 import EVAL_D, EVAL_E, churn_ok, ctx, variant
from alloc57_59 import CAL_BODY, CAL_MARKET, CAL_RAIL, EVAL_F, EVAL_G
from pipeline_stability import CAL_B, EVAL_B, EVAL_C
from predictive_alloc42 import capture_inputs

MIN_COMP, MAX_DEG, MAX_SPREAD = 3.50, 0.05, 0.03
ALLOC58_DELTA = -0.003895401954650879
CAL_GEO = ("Geologists read cliffs the way others read books, layer "
"upon layer of sandstone, shale and limestone recording ancient "
"seas and vanished rivers. Miners follow seams of coal and veins "
"of copper deep underground, timbering tunnels and pumping water "
"so that galleries stay open. Earthquakes shift faults by metres "
"in seconds, while erosion works grain by grain for a million "
"years, carving canyons and rounding hills until the landscape "
"looks calm again. ") * 8
CAL_LAW = ("A courtroom runs on procedure: witnesses swear to tell "
"the truth, lawyers question them in turn, and a judge rules on "
"which evidence the jury may hear. Contracts bind strangers who "
"will never meet, provided the terms are clear and both sides "
"sign freely. When a dispute reaches appeal, senior judges study "
"the record for errors of law rather than rehearing every fact, "
"and their written reasons guide lower courts for years. ") * 8
CAL_SPORT = ("Training for a marathon begins months before race day, "
"with long slow runs on Sundays and shorter faster sessions "
"during the week. Coaches watch heart rates, sleep and appetite, "
"because fitness grows during recovery as much as during effort. "
"On the morning itself, runners pin numbers to their shirts, tie "
"laces twice, and start slower than pride suggests, saving "
"strength for the final hills when crowds shout loudest and legs "
"feel heaviest. ") * 8
CAL_MUSIC = ("An orchestra tunes to a single oboe note, then silence "
"falls before the conductor raises both arms. Strings carry the "
"melody while brass answers from the back, and percussion marks "
"time like a heartbeat under everything. Composers write themes "
"that return transformed, so listeners feel both surprise and "
"recognition. In rehearsal, a passage is repeated slowly until "
"fingers, breath and bows agree, and only then does tempo rise "
"to performance speed. ") * 8
EVAL_H = ("Fishing boats leave harbour before first light, crews "
"checking nets, ice and fuel while gulls circle overhead. "
"Skippers read currents and bird flocks to guess where shoals "
"feed, then haul lines hand over hand as silver fish flash in "
"the nets. Back on shore, buyers inspect the catch, auctioneers "
"call prices quickly, and lorries carry boxed fish inland before "
"the sun warms the quay. Storm warnings keep smaller boats "
"moored for days. ") * 8
EVAL_I = ("Building a house starts with foundations dug below the "
"frost line and concrete poured into wooden forms. Carpenters "
"raise stud walls, plumbers run pipes before floors close, and "
"electricians thread cables through drilled joists. Bricklayers "
"check each course with a level, roofers nail shingles from the "
"eaves upward, and inspectors visit at every stage. Only when "
"paint dries and locks turn smoothly does a building site become "
"a home. ") * 8
CAL_TEXTS = {"cal_a": F.CAL, "cal_rail": CAL_RAIL,
             "cal_body": CAL_BODY, "cal_market": CAL_MARKET,
             "cal_geo": CAL_GEO, "cal_law": CAL_LAW,
             "cal_sport": CAL_SPORT, "cal_music": CAL_MUSIC}


def refit_affine8(a, encode, src, shrink):
    ids = {k: np.array(encode(v)[:512]) for k, v in CAL_TEXTS.items()}
    assert all(len(v) == 512 for v in ids.values()), \
        {k: len(v) for k, v in ids.items()}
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


def run_cycle(a, cycle, shrink, strict):
    encode, cal_b, base_nll, src, fp16 = ctx(a)
    tag = f"alloc{cycle}-multical8-shrink{shrink}"
    if a.from_unsigned:
        # retomada: refit/afim/snap ja rodaram e gravaram unsigned;
        # assinatura falhou por env sem cryptography (venv tem).
        # Mesmos reps, limiares inalterados.
        cand = load_encoded(str(CK / f"hpsi-predictive-{tag}.unsigned.hpsi"))
        reps = dict(cand.reps)
        raw = {n: arr.astype(np.float16) for n, arr in cand.raw.items()}
        ids = {k: np.array(encode(v)[:512])
               for k, v in CAL_TEXTS.items()}
        snap = {"resumed_from_unsigned": True}
    else:
        reps, raw, ids = refit_affine8(a, encode, src, shrink)
        snap = snap_all(reps, 7, 6)
    v = variant(reps, raw, tag, cal_b, fp16, base_nll)
    v.update(center_shrinkage=shrink, snap_scales_keep=7,
             snap_codebooks_keep=6, snap=snap)
    delta = v["cal_b"]["delta_vs_base"]
    passed = bool(v["eligible"] and
                  (delta < ALLOC58_DELTA if strict
                   else delta <= ALLOC58_DELTA))
    return finish(cycle, dict(
        experiment=f"alloc{cycle} multi-dominio 8x512 shrink{shrink} "
                   "afim0.25 snap7/6 gate CAL_B, signed, not G0",
        g0_approved=False, cycle=cycle,
        thresholds=dict(min_linears_compression=MIN_COMP,
                        cal_b_max_delta_vs_alloc58=ALLOC58_DELTA,
                        strict=bool(strict)),
        inputs={k: input_fingerprint(CAL_TEXTS[k], ids[k])
                for k in ids},
        fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
        variants={tag: v},
        checks=dict(not_worse_than_alloc58=passed),
        verdict="PASSOU" if passed else "FALHOU"))


def cycle62(a):
    encode, cal_b, base_nll, src, fp16 = ctx(a)
    texts = {"eval_h_fishing": EVAL_H, "eval_i_building": EVAL_I}
    ids = {k: np.array(encode(v)[:512]) for k, v in texts.items()}
    assert all(len(v) == 512 for v in ids.values()), \
        {k: len(v) for k, v in ids.items()}
    all_texts = list(CAL_TEXTS.values()) + [CAL_B, F.EVAL, EVAL_B,
                 EVAL_C, EVAL_D, EVAL_E, EVAL_F, EVAL_G,
                 EVAL_H, EVAL_I]
    hashes = {hashlib.sha256(t.encode()).hexdigest()
              for t in all_texts}
    cands = []
    for cyc in (60, 61):
        d = json.load(open(Path(__file__).parent
                           / f"results/predictive_alloc{cyc}.json"))
        for tag, v in d["variants"].items():
            if v["eligible"]:
                cands.append((v["cal_b"]["delta_vs_base"], tag, v))
    if not cands:
        return finish(62, dict(
            experiment="alloc62 sem variante elegivel 60/61, not G0",
            g0_approved=False, cycle=62,
            checks=dict(has_eligible_candidate=False),
            verdict="FALHOU"))
    cands.sort(key=lambda x: x[0])
    _, tag, sel = cands[0]
    cand = load_encoded(sel["container_unsigned"])
    reps = dict(cand.reps)
    raw = {n: arr.astype(np.float16) for n, arr in cand.raw.items()}
    sel_info = dict(tag=tag, cal_b_delta=cands[0][0],
                    source="min CAL_B delta entre elegiveis 60/61")
    print("selected", sel_info, flush=True)
    model, info = signed_model(reps, raw, "alloc62")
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
    a58 = load_encoded(str(
        CK / "hpsi-predictive-alloc58-multical-shrink2.0.unsigned.hpsi"))
    diag = {k: a58.perplexity(tok)[0] / slices[k]["fp16_ppl"] - 1
            for k, tok in ids.items()}
    print("alloc58_diag_degradation", diag, flush=True)
    return finish(62, dict(
        experiment="alloc62 veredito candidato 8-dominios selecionado "
                   "por CAL_B em fatias novas intocadas EVAL_H/I "
                   "512+512, signed, not G0",
        g0_approved=False, cycle=62, selected=sel_info,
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
        alloc58_diagnostic_degradation=diag,
        dense_bytes_materialized=int(
            model.stats.dense_weight_bytes_materialized),
        allocation_probe=peak, checks=checks,
        verdict="PASSOU" if passed else "FALHOU"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycle", type=int, choices=(60, 61, 62),
                    required=True)
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    ap.add_argument("--from-unsigned", action="store_true")
    a = ap.parse_args()
    if a.cycle == 60:
        return run_cycle(a, 60, 2.0, strict=False)
    if a.cycle == 61:
        return run_cycle(a, 61, 4.0, strict=True)
    return cycle62(a)


if __name__ == "__main__":
    raise SystemExit(main())
