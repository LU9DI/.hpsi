"""alloc81/82/83 combinacao de vencedores + atenuacao (pre-registro).

Contexto: alloc78 MLP-only damping3.0 CAL_B delta
-0.015368223190307617 comp3.5033x PASSOU; alloc79 afim-so-atencao
sobre refit MLP2.5 delta -0.018337130546569824 PASSOU em CAL_B,
mas alloc80 FALHOU nas fatias novas T+1.738% U+6.018% pooled
+3.856% spread4.280pp (limites: cada<=5%, pooled<=5%,
spread<=3pp). B-U QUEIMADAS: nao selecionar/medir nelas (so hash
p/ distincao). G0 NAO aprovado, nao declarar. AGPL provavel NAO
aplicada. Selecao SOMENTE por CAL_B. Base=alloc58/72/76/79:
calibracao 4x512, shrink2.0, snap7/6, refit so MLP.
Gate comum 81/82: PASSOU iff >=1 variante elegivel comp>=3.50x
honesta incl provenance E CAL_B delta<-0.018337130546569824
(alloc79, estrito) E dense0 E peak<fp16 E roundtrip exato E
provenance E churn0. Limiar fixado ANTES de rodar; nao ajustar
depois de ver resultado.
81 combinacao/atenuacao do afim-so-atencao (hipotese: o ganho
CAL_B do 79 vem do afim na atencao, mas alpha0.25 gera variancia
entre fatias; combinar com damping3.0 ou atenuar alpha reduz
spread sem perder o ganho):
   (a) refit MLP damping3.0 + afim-atencao0.25;
   (b) refit MLP damping2.5 + afim-atencao0.15;
   (c) refit MLP damping2.5 + afim-atencao0.35.
82 variacao estrutural: shrink do refit sobre a receita 79
(afim-atencao0.25, damping2.5): (a) shrink1.5; (b) shrink2.5.
Shrink nunca variado com refit seletivo+afim seletivo.
83 veredito: candidato=min CAL_B entre elegiveis 81/82; SOMENTE
se delta<alloc79 mede fatias novas intocadas EVAL_V farol +
EVAL_W oficina 512+512 (senao FALHOU sem queimar V/W). PASSOU
iff cada<=5% E pooled<=5% E spread<=3pp E comp>=3.50x E checks
comuns. Negativos registrados nos JSONs, sem re-selecao.
Assinado efemero, overhead no payload honesto. Sem download:
fixture (modelo+tokenizer) e checkpoint alloc39 ficam fora do
Git; sem eles o script sai com erro claro e NAO grava veredito.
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
from alloc57_59 import CAL_TEXTS, EVAL_F, EVAL_G
from alloc60_62 import CAL_TEXTS as CAL8, EVAL_H, EVAL_I
from alloc63_65 import EVAL_J, EVAL_K
from alloc66_68 import EVAL_L, EVAL_M
from alloc69_71 import EVAL_N, EVAL_O
from alloc72_74 import EVAL_P, EVAL_Q
from alloc75_77 import EVAL_R, EVAL_S
from alloc78_80 import EVAL_T, EVAL_U, is_mlp
from pipeline_stability import CAL_B, EVAL_B, EVAL_C
from predictive_alloc42 import capture_inputs

MIN_COMP, MAX_DEG, MAX_SPREAD = 3.50, 0.05, 0.03
ALLOC79_DELTA = -0.018337130546569824
EVAL_V = ("The lighthouse keeper climbs the iron stairs at dusk, "
"trims the lamp, and writes the weather in a leather logbook. "
"Gulls settle on the gallery rail while fishing boats cross the "
"channel with their lights reflected in black water. He checks "
"the fog bell, winds the clockwork, and listens to waves "
"breaking over the rocks below until the first pale band of "
"morning shows above the headland and the harbour wakes. ") * 8
EVAL_W = ("In the bicycle workshop, mechanics true wheels on "
"stands, replace worn chains, and adjust brakes until the levers "
"bite evenly. Spare spokes hang in labelled bundles, tyres are "
"stacked by size, and a radio murmurs beside the bench. By "
"closing time the repaired bicycles stand in a row, tags tied to "
"their handlebars, ready for riders who will collect them on "
"their way home through the evening traffic. ") * 8


def select_candidate(cycles=(81, 82), results_dir=None):
    """Min CAL_B delta among eligible variants; None if none beats
    the pre-registered alloc79 threshold (strict)."""
    base = Path(results_dir) if results_dir else Path(__file__).parent / "results"
    cands = []
    for cyc in cycles:
        d = json.loads((base / f"predictive_alloc{cyc}.json").read_text())
        for tag, v in d["variants"].items():
            if v["eligible"]:
                cands.append((v["cal_b"]["delta_vs_base"], tag))
    cands.sort()
    if not cands or cands[0][0] >= ALLOC79_DELTA:
        return None, (cands[0] if cands else None)
    return cands[0], cands[0]


def slice_checks(degradations, pooled):
    degs = list(degradations)
    return dict(
        each_slice_ppl_ok=bool(all(d <= MAX_DEG for d in degs)),
        pooled_ppl_ok=bool(pooled <= MAX_DEG),
        spread_ok=bool(max(degs) - min(degs) <= MAX_SPREAD))


def build(a, encode, src, damping=2.5, alpha=0.25, shrink=2.0):
    ids = {k: np.array(encode(v)[:512]) for k, v in CAL_TEXTS.items()}
    assert all(len(v) == 512 for v in ids.values())
    W = F.load_weights(a.model_file)
    caps = []
    for tok in ids.values():
        cap = {}; F.forward(W, tok, capture=cap); caps.append(cap)
    cap_dense = {n: np.concatenate([c[n] for c in caps]) for n in caps[0]}
    reps = dict(src.reps)
    raw = {n: arr.astype(np.float16) for n, arr in src.raw.items()}
    t0 = time.perf_counter()
    for n in sorted(reps):
        if is_mlp(n):
            reps[n] = codec.refine_codebooks_hessian(
                W[n], reps[n], cap_dense[n], center_shrinkage=shrink,
                damping=damping)
    print("refit_s", damping, shrink, round(time.perf_counter() - t0),
          flush=True)
    mq = ExperimentalModel(
        reps=reps, raw={n: v.astype(np.float32) for n, v in raw.items()},
        layers=6, manifest={}, residual=())
    qcap = capture_inputs(mq, list(ids.values()))
    for n in sorted(reps):
        if not is_mlp(n):
            affine_one(n, reps, raw, W, cap_dense, qcap, alpha)
    print("affine_s", alpha, round(time.perf_counter() - t0), flush=True)
    return reps, raw, ids


def run_variants(a, cycle, specs, experiment):
    encode, cal_b, base_nll, src, fp16 = ctx(a)
    variants, ids = {}, None
    for tag, kw in specs:
        reps, raw, ids = build(a, encode, src, **kw)
        snap = snap_all(reps, 7, 6)
        v = variant(reps, raw, tag, cal_b, fp16, base_nll)
        v.update(snap_scales_keep=7, snap_codebooks_keep=6, snap=snap, **kw)
        variants[tag] = v
    passed = any(v["eligible"]
                 and v["cal_b"]["delta_vs_base"] < ALLOC79_DELTA
                 for v in variants.values())
    return finish(cycle, dict(
        experiment=experiment, g0_approved=False, cycle=cycle,
        thresholds=dict(min_linears_compression=MIN_COMP,
                        cal_b_delta_strictly_below_alloc79=ALLOC79_DELTA),
        inputs={k: input_fingerprint(CAL_TEXTS[k], ids[k]) for k in ids},
        fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
        variants=variants,
        checks=dict(any_variant_better_than_alloc79=bool(passed)),
        verdict="PASSOU" if passed else "FALHOU"))


def cycle83(a):
    sel, best = select_candidate()
    if sel is None:
        return finish(83, dict(
            experiment="alloc83 sem candidato 81/82 melhor que alloc79 "
                       "em CAL_B; V/W nao medidas/preservadas, not G0",
            g0_approved=False, cycle=83,
            thresholds=dict(cal_b_delta_strictly_below_alloc79=ALLOC79_DELTA),
            best_cal_b_delta=best[0] if best else None,
            best_tag=best[1] if best else None,
            checks=dict(candidate_better_than_alloc79=False),
            verdict="FALHOU"))
    delta, tag = sel
    src_json = None
    for cyc in (81, 82):
        d = json.loads((Path(__file__).parent
                        / f"results/predictive_alloc{cyc}.json").read_text())
        if tag in d["variants"]:
            src_json = d["variants"][tag]
    encode, cal_b, base_nll, src, fp16 = ctx(a)
    texts = {"eval_v_lighthouse": EVAL_V, "eval_w_workshop": EVAL_W}
    ids = {k: np.array(encode(v)[:512]) for k, v in texts.items()}
    assert all(len(v) == 512 for v in ids.values())
    all_texts = list(CAL8.values()) + [CAL_B, F.EVAL, EVAL_B, EVAL_C,
                 EVAL_D, EVAL_E, EVAL_F, EVAL_G, EVAL_H, EVAL_I, EVAL_J,
                 EVAL_K, EVAL_L, EVAL_M, EVAL_N, EVAL_O, EVAL_P, EVAL_Q,
                 EVAL_R, EVAL_S, EVAL_T, EVAL_U, EVAL_V, EVAL_W]
    hashes = {hashlib.sha256(t.encode()).hexdigest() for t in all_texts}
    cand = load_encoded(src_json["container_unsigned"])
    reps = dict(cand.reps)
    raw = {n: arr.astype(np.float16) for n, arr in cand.raw.items()}
    sel_info = dict(tag=tag, cal_b_delta=delta,
                    source="min CAL_B delta entre elegiveis 81/82")
    print("selected", sel_info, flush=True)
    model, info = signed_model(reps, raw, "alloc83")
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
    comp, peak, checks = common(model, fp16, info, churn_ok(reps))
    checks.update(slice_checks(degs, pooled))
    checks["cal_eval_distinct_ok"] = bool(len(hashes) == len(all_texts))
    return finish(83, dict(
        experiment="alloc83 veredito candidato 81/82 selecionado por "
                   "CAL_B em fatias novas intocadas EVAL_V/W 512+512, "
                   "signed, not G0",
        g0_approved=False, cycle=83, selected=sel_info,
        thresholds=dict(max_each_slice_degradation=MAX_DEG,
                        max_pooled_degradation=MAX_DEG,
                        max_spread_pp=MAX_SPREAD,
                        min_linears_compression=MIN_COMP,
                        cal_b_delta_strictly_below_alloc79=ALLOC79_DELTA),
        inputs={k: input_fingerprint(texts[k], ids[k]) for k in texts},
        fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
        slices=slices, pooled_degradation=pooled,
        spread=max(degs) - min(degs), compression=comp,
        margin_bytes=fp16 / MIN_COMP - model.linears_payload_bytes,
        provenance_overhead_bytes=info["provenance_overhead_bytes"],
        dense_bytes_materialized=int(
            model.stats.dense_weight_bytes_materialized),
        allocation_probe=peak, checks=checks,
        verdict="PASSOU" if all(checks.values()) else "FALHOU"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycle", type=int, choices=(81, 82, 83), required=True)
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    a = ap.parse_args()
    missing = [p for p in (a.model_file, a.tokenizer_file,
                           str(CK / "hpsi-predictive-alloc39.hpsi"))
               if not Path(p).exists()]
    if missing:
        print("missing inputs (outside Git, no download):", missing,
              file=sys.stderr)
        return 2
    if a.cycle == 81:
        return run_variants(a, 81, [
            ("alloc81-mlpdamping3.0-affineattn0.25",
             dict(damping=3.0, alpha=0.25)),
            ("alloc81-mlpdamping2.5-affineattn0.15",
             dict(damping=2.5, alpha=0.15)),
            ("alloc81-mlpdamping2.5-affineattn0.35",
             dict(damping=2.5, alpha=0.35))],
            "alloc81 combinacao damping3.0+afim-atencao0.25 e "
            "atenuacao alpha{0.15,0.35} 4x512 shrink2.0 snap7/6 "
            "gate CAL_B estrito vs alloc79, signed, not G0")
    if a.cycle == 82:
        return run_variants(a, 82, [
            ("alloc82-shrink1.5-affineattn0.25",
             dict(damping=2.5, alpha=0.25, shrink=1.5)),
            ("alloc82-shrink2.5-affineattn0.25",
             dict(damping=2.5, alpha=0.25, shrink=2.5))],
            "alloc82 shrink{1.5,2.5} sobre refit MLP2.5+afim-"
            "atencao0.25 4x512 snap7/6 gate CAL_B estrito vs "
            "alloc79, signed, not G0")
    return cycle83(a)


if __name__ == "__main__":
    raise SystemExit(main())
