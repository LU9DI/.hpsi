"""alloc69/70/71 damping {3,4} + interacao 2a passagem (pre-reg).

Contexto: alloc66 damping2,0 CAL_B delta-0,005821585655212402
comp3,5033x PASSOU; alloc67 2a passagem damping0,5 FALHOU
delta+0,000463; alloc68 PASSOU fatias intocadas L+3,602%
M+3,973% pooled+3,787% spread0,37pp. B-M QUEIMADAS: nao
selecionar/medir nelas (so hash p/ distincao). G0 NAO aprovado.
AGPL provavel nao aplicada. Selecao SOMENTE por CAL_B.
Base=alloc58/66: calibracao 4x512, shrink2,0, afim0,25, snap7/6.
69 damping Hessian {3,0;4,0} (curva ainda subia em 2,0:
   0,5->-0,005341, 1,0->-0,005254, 2,0->-0,005822).
   PASSOU iff >=1 variante elegivel comp>=3,50x honesta incl
   provenance (~5292B, overhead real no payload) E CAL_B delta
   <-0,005821585655212402 (alloc66-damping2,0, estrito) E dense0
   E peak<fp16 E roundtrip E provenance E churn0.
70 segunda passagem (ativacoes quantizadas) COM damping2,0
   (alloc67 falhou com damping0,5; testa interacao no otimo
   atual). Mesmo gate estrito vs alloc66.
71 veredito: candidato=min CAL_B entre elegiveis 69/70; SOMENTE
   se delta<alloc66-damping2,0 mede fatias novas intocadas
   EVAL_N fazenda + EVAL_O orquestra 512+512 (senao FALHOU sem
   queimar N/O). PASSOU iff cada<=5% E pooled<=5% E spread<=3pp
   E comp>=3,50x E checks comuns. Sem diagnostico em B-M.
   Negativos registrados nos JSONs, sem re-selecao.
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
from pipeline_stability import CAL_B, EVAL_B, EVAL_C

MIN_COMP, MAX_DEG, MAX_SPREAD = 3.50, 0.05, 0.03
ALLOC66_DELTA = -0.005821585655212402
EVAL_N = ("A small farm keeps its own calendar: fences are mended "
"before lambing, seed potatoes are chitted in trays by the "
"window, and the tractor is serviced while the fields are too "
"wet to plough. Hens scratch under the orchard trees, the "
"border collie rounds up stray sheep, and every evening the "
"farmer walks the hedgerows checking gates, troughs and the "
"level of the rain barrel by the barn. ") * 8
EVAL_O = ("An orchestra rehearses in a hall that smells of rosin "
"and old wood: violinists tune to the oboe, the conductor "
"marks a difficult entry in pencil, and brass players empty "
"their valves between movements. The librarian stamps parts, "
"a double bass leans against the wall, and when the full "
"ensemble finally plays together the quietest passage still "
"carries to the last row of empty seats. ") * 8


def run_variants(a, cycle, specs, experiment):
    encode, cal_b, base_nll, src, fp16 = ctx(a)
    variants, ids = {}, None
    for tag, kw in specs:
        if getattr(a, "from_unsigned", False):
            # retomada pos-restart runtime: refit/afim/snap do
            # alloc70 ja rodaram e gravaram unsigned+assinado;
            # interrupcao foi em variant() antes do JSON.
            # Mesmos reps/limiares; snap do log da rodada.
            from alloc51_53 import CK
            cand = load_encoded(str(
                CK / f"hpsi-predictive-{tag}.unsigned.hpsi"))
            reps = dict(cand.reps)
            raw = {n: arr.astype(np.float16)
                   for n, arr in cand.raw.items()}
            ids = {k: np.array(encode(v)[:512])
                   for k, v in CAL_TEXTS.items()}
            snap = {"resumed_from_unsigned": True,
                    "scales": {"keep_bits": 7,
                        "aux_bytes_before": 212624,
                        "aux_bytes_after": 157351,
                        "aux_saving_bytes": 55273,
                        "rel_rms": 0.00166533631272614,
                        "rel_max": 0.0038910505827516317,
                        "grid_exceptions_kept_original": 0,
                        "grid_violations": 0},
                    "codebooks": {"keep_bits": 6,
                        "aux_bytes_before": 404372,
                        "aux_bytes_after": 290789,
                        "aux_saving_bytes": 113583,
                        "rel_rms": 0.003378139575943351,
                        "rel_max": 0.1428571492433548,
                        "grid_exceptions_kept_original": 1,
                        "grid_violations": 0}}
        else:
            reps, raw, ids = build(a, encode, src, **kw)
            snap = snap_all(reps, 7, 6)
        v = variant(reps, raw, tag, cal_b, fp16, base_nll)
        v.update(snap_scales_keep=7, snap_codebooks_keep=6,
                 snap=snap, **kw)
        variants[tag] = v
    passed = any(v["eligible"]
                 and v["cal_b"]["delta_vs_base"] < ALLOC66_DELTA
                 for v in variants.values())
    return finish(cycle, dict(
        experiment=experiment, g0_approved=False, cycle=cycle,
        thresholds=dict(min_linears_compression=MIN_COMP,
                        cal_b_delta_strictly_below_alloc66=
                        ALLOC66_DELTA),
        inputs={k: input_fingerprint(CAL_TEXTS[k], ids[k])
                for k in ids},
        fixture=dict(size=F.EXPECTED_SIZE,
                     sha256=F.EXPECTED_SHA256),
        variants=variants,
        checks=dict(any_variant_better_than_alloc66=bool(passed)),
        verdict="PASSOU" if passed else "FALHOU"))


def cycle71(a):
    cands = []
    for cyc in (69, 70):
        d = json.load(open(Path(__file__).parent
                           / f"results/predictive_alloc{cyc}.json"))
        for tag, v in d["variants"].items():
            if v["eligible"]:
                cands.append((v["cal_b"]["delta_vs_base"], tag, v))
    cands.sort(key=lambda x: x[0])
    if not cands or cands[0][0] >= ALLOC66_DELTA:
        return finish(71, dict(
            experiment="alloc71 sem candidato 69/70 melhor que "
                       "alloc66 em CAL_B; N/O nao medidas/"
                       "preservadas, not G0",
            g0_approved=False, cycle=71,
            thresholds=dict(cal_b_delta_strictly_below_alloc66=
                            ALLOC66_DELTA),
            best_cal_b_delta=cands[0][0] if cands else None,
            best_tag=cands[0][1] if cands else None,
            checks=dict(candidate_better_than_alloc66=False),
            verdict="FALHOU"))
    _, tag, sel = cands[0]
    encode, cal_b, base_nll, src, fp16 = ctx(a)
    texts = {"eval_n_farm": EVAL_N, "eval_o_orchestra": EVAL_O}
    ids = {k: np.array(encode(v)[:512]) for k, v in texts.items()}
    assert all(len(v) == 512 for v in ids.values())
    all_texts = list(CAL8.values()) + [CAL_B, F.EVAL, EVAL_B,
                 EVAL_C, EVAL_D, EVAL_E, EVAL_F, EVAL_G, EVAL_H,
                 EVAL_I, EVAL_J, EVAL_K, EVAL_L, EVAL_M,
                 EVAL_N, EVAL_O]
    hashes = {hashlib.sha256(t.encode()).hexdigest()
              for t in all_texts}
    cand = load_encoded(sel["container_unsigned"])
    reps = dict(cand.reps)
    raw = {n: arr.astype(np.float16) for n, arr in cand.raw.items()}
    sel_info = dict(tag=tag, cal_b_delta=cands[0][0],
                    source="min CAL_B delta entre elegiveis 69/70")
    print("selected", sel_info, flush=True)
    model, info = signed_model(reps, raw, "alloc71")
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
    return finish(71, dict(
        experiment="alloc71 veredito candidato 69/70 selecionado "
                   "por CAL_B em fatias novas intocadas EVAL_N/O "
                   "512+512, signed, not G0",
        g0_approved=False, cycle=71, selected=sel_info,
        thresholds=dict(max_each_slice_degradation=MAX_DEG,
                        max_pooled_degradation=MAX_DEG,
                        max_spread_pp=MAX_SPREAD,
                        min_linears_compression=MIN_COMP,
                        cal_b_delta_strictly_below_alloc66=
                        ALLOC66_DELTA),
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
    ap.add_argument("--cycle", type=int, choices=(69, 70, 71),
                    required=True)
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    ap.add_argument("--from-unsigned", action="store_true")
    a = ap.parse_args()
    if a.cycle == 69:
        return run_variants(
            a, 69, [(f"alloc69-damping{d}", dict(damping=d))
                    for d in (3.0, 4.0)],
            "alloc69 damping Hessian {3.0,4.0} 4x512 shrink2.0 "
            "afim0.25 snap7/6 gate CAL_B estrito vs alloc66, "
            "signed, not G0")
    if a.cycle == 70:
        return run_variants(
            a, 70, [("alloc70-secondpass-damping2.0",
                     dict(damping=2.0, second_pass=True))],
            "alloc70 2a passagem refit sobre ativacoes quantizadas "
            "com damping2.0, 4x512 shrink2.0 afim0.25 snap7/6 gate "
            "CAL_B estrito vs alloc66, signed, not G0")
    return cycle71(a)


if __name__ == "__main__":
    raise SystemExit(main())
