"""alloc63/64/65 robustez: 2a passagem quantizada + damping (pre-reg).

Contexto: alloc58 4 dominios shrink2.0 CAL_B delta-0,00390 comp
3,5032x; alloc59/62 FALHARAM fatias intocadas (G+5,506%, I+6,742%,
spread ate 6,19pp); alloc60/61 8 dominios pioraram CAL_B. B-I
QUEIMADAS: nao selecionar/medir nelas (so hash p/ distincao).
G0 NAO aprovado. AGPL nao aplicada. Selecao SOMENTE por CAL_B;
veredito em fatias novas intocadas EVAL_J/K (alloc65). Base comum:
calibracao 4x512 alloc57 (CAL_A+rail+body+market), shrink2.0,
afim0,25, snap7/6 (=receita alloc58).

63 segunda passagem: apos refit+afim, captura ativacoes do modelo
  QUANTIZADO e refaz refit Hessian (shrink2.0) sobre elas + afim
  0,25 de novo. Hipotese: Hessian denso ignora erro composto das
  camadas quantizadas anteriores. PASSOU iff comp honesta>=3,50x
  E CAL_B delta<-0,003895401954650879 (alloc58, estrito) E dense0
  E peak<fp16 E roundtrip exato E provenance E churn0.
64 damping Hessian maior (knob nunca variado; default 0,05):
  damping{0,2; 0,5}, resto = alloc58. Hipotese: Hessian menos
  afiado nos dominios de calibracao generaliza melhor. PASSOU iff
  >=1 variante comp>=3,50x E CAL_B delta<alloc58 (estrito) E
  checks comuns.
65 veredito fatia intocada: candidato = variante 63/64 elegivel
  (comp>=3,50x, CAL_B delta<=+0,006, checks ok) de MENOR delta
  CAL_B; sem elegivel=FALHOU (alloc58/61 ja falharam robustez,
  nao sao fallback). EVAL_J cozinha + EVAL_K escola, 512+512,
  nunca usadas. PASSOU iff cada<=5% E pooled<=5% E spread<=3pp
  E comp>=3,50x E checks comuns. alloc58 nas mesmas fatias e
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
from alloc57_59 import CAL_TEXTS, EVAL_F, EVAL_G
from alloc60_62 import CAL_TEXTS as CAL8, EVAL_H, EVAL_I
from pipeline_stability import CAL_B, EVAL_B, EVAL_C
from predictive_alloc42 import capture_inputs

MIN_COMP, MAX_DEG, MAX_SPREAD = 3.50, 0.05, 0.03
ALLOC58_DELTA = -0.003895401954650879
EVAL_J = ("A good kitchen runs on timing: onions soften slowly "
"while stock simmers, bread dough rises under a damp cloth, and "
"knives are sharpened before anyone starts chopping herbs. The "
"cook tastes, adds salt in pinches, and remembers that acid "
"brightens a heavy sauce. Leftovers become soup, stale bread "
"becomes crumbs, and nothing edible is wasted if the shelves "
"are labelled and the oldest jars stand at the front. ") * 8
EVAL_K = ("In a primary school classroom, mornings begin with "
"the register, a song, and yesterday's arithmetic corrected on "
"the board. Children read aloud in pairs, argue about maps, "
"and plant beans in jars on the windowsill to watch roots "
"grow. Teachers plan lessons around questions pupils actually "
"ask, mark exercise books at night, and meet parents to talk "
"about progress, worries and the books each child loves. ") * 8


def build(a, encode, src, damping=0.05, second_pass=False):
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

    def refit_affine(x_by_name):
        t0 = time.perf_counter()
        for n in sorted(reps):
            reps[n] = codec.refine_codebooks_hessian(
                W[n], reps[n], x_by_name[n], center_shrinkage=2.0,
                damping=damping)
        print("refit_s", round(time.perf_counter() - t0), flush=True)
        mq = ExperimentalModel(
            reps=reps, raw={n: v.astype(np.float32)
                            for n, v in raw.items()},
            layers=6, manifest={}, residual=())
        qcap = capture_inputs(mq, list(ids.values()))
        for n in sorted(reps):
            affine_one(n, reps, raw, W, cap_dense, qcap, 0.25)
        print("affine_s", round(time.perf_counter() - t0),
              flush=True)
        return qcap

    qcap = refit_affine(cap_dense)
    if second_pass:
        # Hessian da 2a passagem sobre ativacoes quantizadas
        # (capturadas pos refit+afim da 1a), nao densas.
        mq = ExperimentalModel(
            reps=reps, raw={n: v.astype(np.float32)
                            for n, v in raw.items()},
            layers=6, manifest={}, residual=())
        qcap = capture_inputs(mq, list(ids.values()))
        refit_affine(qcap)
    return reps, raw, ids


def run_variants(a, cycle, specs, experiment):
    encode, cal_b, base_nll, src, fp16 = ctx(a)
    variants, ids = {}, None
    for tag, kw in specs:
        reps, raw, ids = build(a, encode, src, **kw)
        snap = snap_all(reps, 7, 6)
        v = variant(reps, raw, tag, cal_b, fp16, base_nll)
        v.update(snap_scales_keep=7, snap_codebooks_keep=6,
                 snap=snap, **{k: kw[k] for k in kw})
        variants[tag] = v
    passed = any(v["eligible"]
                 and v["cal_b"]["delta_vs_base"] < ALLOC58_DELTA
                 for v in variants.values())
    return finish(cycle, dict(
        experiment=experiment, g0_approved=False, cycle=cycle,
        thresholds=dict(min_linears_compression=MIN_COMP,
                        cal_b_delta_strictly_below_alloc58=
                        ALLOC58_DELTA),
        inputs={k: input_fingerprint(CAL_TEXTS[k], ids[k])
                for k in ids},
        fixture=dict(size=F.EXPECTED_SIZE,
                     sha256=F.EXPECTED_SHA256),
        variants=variants,
        checks=dict(any_variant_better_than_alloc58=bool(passed)),
        verdict="PASSOU" if passed else "FALHOU"))


def cycle65(a):
    encode, cal_b, base_nll, src, fp16 = ctx(a)
    texts = {"eval_j_kitchen": EVAL_J, "eval_k_school": EVAL_K}
    ids = {k: np.array(encode(v)[:512]) for k, v in texts.items()}
    assert all(len(v) == 512 for v in ids.values()), \
        {k: len(v) for k, v in ids.items()}
    all_texts = list(CAL8.values()) + [CAL_B, F.EVAL, EVAL_B,
                 EVAL_C, EVAL_D, EVAL_E, EVAL_F, EVAL_G, EVAL_H,
                 EVAL_I, EVAL_J, EVAL_K]
    hashes = {hashlib.sha256(t.encode()).hexdigest()
              for t in all_texts}
    cands = []
    for cyc in (63, 64):
        d = json.load(open(Path(__file__).parent
                           / f"results/predictive_alloc{cyc}.json"))
        for tag, v in d["variants"].items():
            if v["eligible"]:
                cands.append((v["cal_b"]["delta_vs_base"], tag, v))
    if not cands:
        return finish(65, dict(
            experiment="alloc65 sem variante elegivel 63/64, not G0",
            g0_approved=False, cycle=65,
            checks=dict(has_eligible_candidate=False),
            verdict="FALHOU"))
    cands.sort(key=lambda x: x[0])
    _, tag, sel = cands[0]
    cand = load_encoded(sel["container_unsigned"])
    reps = dict(cand.reps)
    raw = {n: arr.astype(np.float16) for n, arr in cand.raw.items()}
    sel_info = dict(tag=tag, cal_b_delta=cands[0][0],
                    source="min CAL_B delta entre elegiveis 63/64")
    print("selected", sel_info, flush=True)
    model, info = signed_model(reps, raw, "alloc65")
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
    return finish(65, dict(
        experiment="alloc65 veredito candidato 63/64 selecionado "
                   "por CAL_B em fatias novas intocadas EVAL_J/K "
                   "512+512, signed, not G0",
        g0_approved=False, cycle=65, selected=sel_info,
        thresholds=dict(max_each_slice_degradation=MAX_DEG,
                        max_pooled_degradation=MAX_DEG,
                        max_spread_pp=MAX_SPREAD,
                        min_linears_compression=MIN_COMP),
        inputs={k: input_fingerprint(texts[k], ids[k])
                for k in texts},
        fixture=dict(size=F.EXPECTED_SIZE,
                     sha256=F.EXPECTED_SHA256),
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
    ap.add_argument("--cycle", type=int, choices=(63, 64, 65),
                    required=True)
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    a = ap.parse_args()
    if a.cycle == 63:
        return run_variants(
            a, 63, [("alloc63-secondpass", dict(second_pass=True))],
            "alloc63 2a passagem refit Hessian sobre ativacoes "
            "quantizadas + afim0.25, 4x512 shrink2.0 snap7/6 gate "
            "CAL_B estrito vs alloc58, signed, not G0")
    if a.cycle == 64:
        return run_variants(
            a, 64, [(f"alloc64-damping{d}", dict(damping=d))
                    for d in (0.2, 0.5)],
            "alloc64 damping Hessian {0.2,0.5} (default0.05) 4x512 "
            "shrink2.0 afim0.25 snap7/6 gate CAL_B estrito vs "
            "alloc58, signed, not G0")
    return cycle65(a)


if __name__ == "__main__":
    raise SystemExit(main())
