"""alloc66/67/68 damping alto + interacao 2a passagem (pre-reg).

Contexto: alloc64 damping0,5 CAL_B delta-0,005341291427612305
comp3,5033x; alloc65 PASSOU fatias intocadas J+3,987% K+2,844%
pooled+3,414% spread1,14pp. B-K QUEIMADAS: nao selecionar/medir
nelas (so hash p/ distincao). G0 NAO aprovado. AGPL nao aplicada.
Selecao SOMENTE por CAL_B. Base=alloc58/64: calibracao 4x512,
shrink2,0, afim0,25, snap7/6.
66 damping Hessian {1,0;2,0} (curva ainda subia em 0,5).
   PASSOU iff >=1 variante elegivel comp>=3,50x E CAL_B delta
   <-0,005341291427612305 (alloc64-damping0,5, estrito) E dense0
   E peak<fp16 E roundtrip E provenance E churn0.
67 segunda passagem (ativacoes quantizadas) COM damping0,5
   (alloc63 falhou com damping0,05; testa interacao). Mesmo gate.
68 veredito: candidato=min CAL_B entre elegiveis 66/67; SOMENTE
   se delta<alloc64-damping0,5 mede fatias novas intocadas
   EVAL_L porto + EVAL_M biblioteca 512+512 (senao FALHOU sem
   queimar L/M). PASSOU iff cada<=5% E pooled<=5% E spread<=3pp
   E comp>=3,50x E checks comuns. Sem diagnostico em B-K.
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
from pipeline_stability import CAL_B, EVAL_B, EVAL_C

MIN_COMP, MAX_DEG, MAX_SPREAD = 3.50, 0.05, 0.03
ALLOC64_DELTA = -0.005341291427612305
EVAL_L = ("A working harbour wakes before dawn: fishing boats "
"unload crates of silver fish, gulls circle the masts, and "
"dockers coil ropes beside stacked nets. The tide gauge is "
"read, fuel is pumped, and the ferry sounds its horn before "
"crossing to the island. By noon the market hall smells of "
"salt and ice, while repair crews scrape hulls and paint "
"fresh names on weathered sterns. ") * 8
EVAL_M = ("A public library lends far more than books: reading "
"rooms host homework clubs, local history shelves hold maps "
"and photographs, and librarians help visitors fill forms, "
"search catalogues and find large-print editions. Story time "
"fills the children's corner on Saturdays, study desks stay "
"busy before exams, and returned novels are checked, "
"shelved and reserved for the next reader in line. ") * 8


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
                 and v["cal_b"]["delta_vs_base"] < ALLOC64_DELTA
                 for v in variants.values())
    return finish(cycle, dict(
        experiment=experiment, g0_approved=False, cycle=cycle,
        thresholds=dict(min_linears_compression=MIN_COMP,
                        cal_b_delta_strictly_below_alloc64=
                        ALLOC64_DELTA),
        inputs={k: input_fingerprint(CAL_TEXTS[k], ids[k])
                for k in ids},
        fixture=dict(size=F.EXPECTED_SIZE,
                     sha256=F.EXPECTED_SHA256),
        variants=variants,
        checks=dict(any_variant_better_than_alloc64=bool(passed)),
        verdict="PASSOU" if passed else "FALHOU"))


def cycle68(a):
    cands = []
    for cyc in (66, 67):
        d = json.load(open(Path(__file__).parent
                           / f"results/predictive_alloc{cyc}.json"))
        for tag, v in d["variants"].items():
            if v["eligible"]:
                cands.append((v["cal_b"]["delta_vs_base"], tag, v))
    cands.sort(key=lambda x: x[0])
    if not cands or cands[0][0] >= ALLOC64_DELTA:
        return finish(68, dict(
            experiment="alloc68 sem candidato 66/67 melhor que "
                       "alloc64 em CAL_B; L/M nao medidas/"
                       "preservadas, not G0",
            g0_approved=False, cycle=68,
            thresholds=dict(cal_b_delta_strictly_below_alloc64=
                            ALLOC64_DELTA),
            best_cal_b_delta=cands[0][0] if cands else None,
            best_tag=cands[0][1] if cands else None,
            checks=dict(candidate_better_than_alloc64=False),
            verdict="FALHOU"))
    _, tag, sel = cands[0]
    encode, cal_b, base_nll, src, fp16 = ctx(a)
    texts = {"eval_l_harbour": EVAL_L, "eval_m_library": EVAL_M}
    ids = {k: np.array(encode(v)[:512]) for k, v in texts.items()}
    assert all(len(v) == 512 for v in ids.values())
    all_texts = list(CAL8.values()) + [CAL_B, F.EVAL, EVAL_B,
                 EVAL_C, EVAL_D, EVAL_E, EVAL_F, EVAL_G, EVAL_H,
                 EVAL_I, EVAL_J, EVAL_K, EVAL_L, EVAL_M]
    hashes = {hashlib.sha256(t.encode()).hexdigest()
              for t in all_texts}
    cand = load_encoded(sel["container_unsigned"])
    reps = dict(cand.reps)
    raw = {n: arr.astype(np.float16) for n, arr in cand.raw.items()}
    sel_info = dict(tag=tag, cal_b_delta=cands[0][0],
                    source="min CAL_B delta entre elegiveis 66/67")
    print("selected", sel_info, flush=True)
    model, info = signed_model(reps, raw, "alloc68")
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
    return finish(68, dict(
        experiment="alloc68 veredito candidato 66/67 selecionado "
                   "por CAL_B em fatias novas intocadas EVAL_L/M "
                   "512+512, signed, not G0",
        g0_approved=False, cycle=68, selected=sel_info,
        thresholds=dict(max_each_slice_degradation=MAX_DEG,
                        max_pooled_degradation=MAX_DEG,
                        max_spread_pp=MAX_SPREAD,
                        min_linears_compression=MIN_COMP,
                        cal_b_delta_strictly_below_alloc64=
                        ALLOC64_DELTA),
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
    ap.add_argument("--cycle", type=int, choices=(66, 67, 68),
                    required=True)
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    a = ap.parse_args()
    if a.cycle == 66:
        return run_variants(
            a, 66, [(f"alloc66-damping{d}", dict(damping=d))
                    for d in (1.0, 2.0)],
            "alloc66 damping Hessian {1.0,2.0} 4x512 shrink2.0 "
            "afim0.25 snap7/6 gate CAL_B estrito vs alloc64, "
            "signed, not G0")
    if a.cycle == 67:
        return run_variants(
            a, 67, [("alloc67-secondpass-damping0.5",
                     dict(damping=0.5, second_pass=True))],
            "alloc67 2a passagem refit sobre ativacoes quantizadas "
            "com damping0.5, 4x512 shrink2.0 afim0.25 snap7/6 gate "
            "CAL_B estrito vs alloc64, signed, not G0")
    return cycle68(a)


if __name__ == "__main__":
    raise SystemExit(main())
