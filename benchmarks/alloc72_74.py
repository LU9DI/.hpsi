"""alloc72/73/74 damping {2.5,3.5} + 2a passagem damping3.0 (pre-reg).

Contexto: alloc69 damping3.0 CAL_B delta-0.0062487125396728516
comp3.5033x PASSOU; alloc70 2a passagem damping2.0 FALHOU
delta-0.001293; alloc71 PASSOU fatias intocadas N+2.941%
O+1.395% pooled+2.165% spread1.55pp. B-O QUEIMADAS: nao
selecionar/medir nelas (so hash p/ distincao). G0 NAO aprovado.
AGPL provavel nao aplicada. Selecao SOMENTE por CAL_B.
Base=alloc58/69: calibracao 4x512, shrink2.0, afim0.25, snap7/6.
72 damping Hessian {2.5;3.5} (cerca o otimo 3.0: 2.0->-0.005822,
   3.0->-0.006249, 4.0->-0.005193).
   PASSOU iff >=1 variante elegivel comp>=3.50x honesta incl
   provenance (overhead real no payload) E CAL_B delta
   <-0.0062487125396728516 (alloc69-damping3.0, estrito) E dense0
   E peak<fp16 E roundtrip E provenance E churn0.
73 segunda passagem (ativacoes quantizadas) COM damping3.0
   (alloc70 falhou com damping2.0; testa interacao no otimo
   atual). Mesmo gate estrito vs alloc69.
74 veredito: candidato=min CAL_B entre elegiveis 72/73; SOMENTE
   se delta<alloc69-damping3.0 mede fatias novas intocadas
   EVAL_P observatorio + EVAL_Q bicicleta 512+512 (senao FALHOU
   sem queimar P/Q). PASSOU iff cada<=5% E pooled<=5% E
   spread<=3pp E comp>=3.50x E checks comuns. Sem diagnostico
   em B-O. Negativos registrados nos JSONs, sem re-selecao.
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
from pipeline_stability import CAL_B, EVAL_B, EVAL_C

MIN_COMP, MAX_DEG, MAX_SPREAD = 3.50, 0.05, 0.03
ALLOC69_DELTA = -0.0062487125396728516
EVAL_P = ("A desert observatory opens its dome after sunset: "
"astronomers cool the camera, check the mount tracking, and "
"log thin cloud drifting over the ridge. A technician refills "
"the liquid nitrogen dewar, the night assistant brews tea in "
"the control room, and by midnight the telescope is collecting "
"light from a galaxy so distant that its photons left before "
"there were eyes on Earth to receive them. ") * 8
EVAL_Q = ("A bicycle repair shop smells of rubber and chain oil: "
"wheels hang from hooks, a mechanic trues a rim spoke by spoke, "
"and customers test bells at the counter. Punctured tubes are "
"patched in a basin of water, gears are indexed until the "
"shifting clicks cleanly, and every repaired bike leaves with "
"its tyres pumped hard and a small card noting the next "
"service date tucked under the saddle. ") * 8


def run_variants(a, cycle, specs, experiment):
    encode, cal_b, base_nll, src, fp16 = ctx(a)
    variants, ids = {}, None
    for tag, kw in specs:
        reps, raw, ids = build(a, encode, src, **kw)
        snap = snap_all(reps, 7, 6)
        v = variant(reps, raw, tag, cal_b, fp16, base_nll)
        v.update(snap_scales_keep=7, snap_codebooks_keep=6,
                 snap=snap, **kw)
        variants[tag] = v
    passed = any(v["eligible"]
                 and v["cal_b"]["delta_vs_base"] < ALLOC69_DELTA
                 for v in variants.values())
    return finish(cycle, dict(
        experiment=experiment, g0_approved=False, cycle=cycle,
        thresholds=dict(min_linears_compression=MIN_COMP,
                        cal_b_delta_strictly_below_alloc69=
                        ALLOC69_DELTA),
        inputs={k: input_fingerprint(CAL_TEXTS[k], ids[k])
                for k in ids},
        fixture=dict(size=F.EXPECTED_SIZE,
                     sha256=F.EXPECTED_SHA256),
        variants=variants,
        checks=dict(any_variant_better_than_alloc69=bool(passed)),
        verdict="PASSOU" if passed else "FALHOU"))


def cycle74(a):
    cands = []
    for cyc in (72, 73):
        d = json.load(open(Path(__file__).parent
                           / f"results/predictive_alloc{cyc}.json"))
        for tag, v in d["variants"].items():
            if v["eligible"]:
                cands.append((v["cal_b"]["delta_vs_base"], tag, v))
    cands.sort(key=lambda x: x[0])
    if not cands or cands[0][0] >= ALLOC69_DELTA:
        return finish(74, dict(
            experiment="alloc74 sem candidato 72/73 melhor que "
                       "alloc69 em CAL_B; P/Q nao medidas/"
                       "preservadas, not G0",
            g0_approved=False, cycle=74,
            thresholds=dict(cal_b_delta_strictly_below_alloc69=
                            ALLOC69_DELTA),
            best_cal_b_delta=cands[0][0] if cands else None,
            best_tag=cands[0][1] if cands else None,
            checks=dict(candidate_better_than_alloc69=False),
            verdict="FALHOU"))
    _, tag, sel = cands[0]
    encode, cal_b, base_nll, src, fp16 = ctx(a)
    texts = {"eval_p_observatory": EVAL_P, "eval_q_bicycle": EVAL_Q}
    ids = {k: np.array(encode(v)[:512]) for k, v in texts.items()}
    assert all(len(v) == 512 for v in ids.values())
    all_texts = list(CAL8.values()) + [CAL_B, F.EVAL, EVAL_B,
                 EVAL_C, EVAL_D, EVAL_E, EVAL_F, EVAL_G, EVAL_H,
                 EVAL_I, EVAL_J, EVAL_K, EVAL_L, EVAL_M,
                 EVAL_N, EVAL_O, EVAL_P, EVAL_Q]
    hashes = {hashlib.sha256(t.encode()).hexdigest()
              for t in all_texts}
    cand = load_encoded(sel["container_unsigned"])
    reps = dict(cand.reps)
    raw = {n: arr.astype(np.float16) for n, arr in cand.raw.items()}
    sel_info = dict(tag=tag, cal_b_delta=cands[0][0],
                    source="min CAL_B delta entre elegiveis 72/73")
    print("selected", sel_info, flush=True)
    model, info = signed_model(reps, raw, "alloc74")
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
    return finish(74, dict(
        experiment="alloc74 veredito candidato 72/73 selecionado "
                   "por CAL_B em fatias novas intocadas EVAL_P/Q "
                   "512+512, signed, not G0",
        g0_approved=False, cycle=74, selected=sel_info,
        thresholds=dict(max_each_slice_degradation=MAX_DEG,
                        max_pooled_degradation=MAX_DEG,
                        max_spread_pp=MAX_SPREAD,
                        min_linears_compression=MIN_COMP,
                        cal_b_delta_strictly_below_alloc69=
                        ALLOC69_DELTA),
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
    ap.add_argument("--cycle", type=int, choices=(72, 73, 74),
                    required=True)
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    a = ap.parse_args()
    if a.cycle == 72:
        return run_variants(
            a, 72, [(f"alloc72-damping{d}", dict(damping=d))
                    for d in (2.5, 3.5)],
            "alloc72 damping Hessian {2.5,3.5} 4x512 shrink2.0 "
            "afim0.25 snap7/6 gate CAL_B estrito vs alloc69, "
            "signed, not G0")
    if a.cycle == 73:
        return run_variants(
            a, 73, [("alloc73-secondpass-damping3.0",
                     dict(damping=3.0, second_pass=True))],
            "alloc73 2a passagem refit sobre ativacoes quantizadas "
            "com damping3.0, 4x512 shrink2.0 afim0.25 snap7/6 gate "
            "CAL_B estrito vs alloc69, signed, not G0")
    return cycle74(a)


if __name__ == "__main__":
    raise SystemExit(main())
