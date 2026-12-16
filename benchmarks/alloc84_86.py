"""alloc84/85/86 combinacao de vencedores 81/82 + calibracao 8x512 (pre-registro, antes de rodar).

Contexto: alloc81 PASSOU (melhor: MLP damping2.5+afim-atencao0.35
CAL_B delta-0.019530296325683594 comp3.5032x); alloc82 PASSOU
(shrink1.5 delta-0.018942, shrink2.5 delta-0.018608); alloc83
FALHOU nas fatias novas V+4.463% W+1.196% pooled+2.817%
spread3.268pp>3pp (cada/pooled/comp passaram). B-W QUEIMADAS:
nao selecionar/medir nelas (so hash p/ distincao). G0 NAO
aprovado (T17 reprovado), nao declarar. Selecao SOMENTE por
CAL_B. Diagnostico: degradacao media ~3-4.5% com variancia entre
fatias ~3-4pp reprova spread; precisa baixar a media, nao
re-selecionar em fatia queimada.
Gate comum 84/85: PASSOU iff >=1 variante elegivel comp>=3.50x
honesta incl provenance E CAL_B delta<-0.019530296325683594
(alloc81c, estrito) E dense0 E peak<fp16 E roundtrip exato E
provenance E churn0. Limiar fixado ANTES de rodar.
84 combinacao dos vencedores 81/82 (nunca combinados):
   (a) shrink1.5 + damping2.5 + afim-atencao0.35;
   (b) shrink1.5 + damping3.0 + afim-atencao0.35;
   (c) shrink2.0 + damping2.5 + afim-atencao0.45.
85 variacao estrutural: (a) calibracao 8x512 (CAL8) no
refit/afim sobre a receita 81c (mais dados de calibracao,
hipotese: menos variancia entre fatias); (b) afim-atencao0.35
+ afim-MLP0.25 sobre refit MLP2.5 shrink2.0 (afim MLP nunca
combinado com afim-atencao seletivo).
86 veredito: candidato=min CAL_B entre elegiveis 84/85; SOMENTE
se delta<alloc81c mede fatias novas intocadas EVAL_X mercado +
EVAL_Y ferrovia 512+512 (senao FALHOU sem queimar X/Y).
PASSOU iff cada<=5% E pooled<=5% E spread<=3pp E comp>=3.50x E
checks comuns. Negativos registrados, sem re-selecao.
Assinado efemero, overhead no payload honesto. Fixture e
checkpoint alloc39 fora do Git (baixados/verificados na emenda
2026-12-15); sem eles sai com erro claro e NAO grava veredito.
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
from alloc81_83 import EVAL_V as EVAL_V_OLD, EVAL_W as EVAL_W_OLD
from pipeline_stability import CAL_B, EVAL_B, EVAL_C
from predictive_alloc42 import capture_inputs

MIN_COMP, MAX_DEG, MAX_SPREAD = 3.50, 0.05, 0.03
ALLOC81C_DELTA = -0.019530296325683594
EVAL_V = ("At dawn the market square fills with crates of oranges, "
"bundles of herbs, and bakers carrying trays of warm bread. "
"Vendors chalk prices on slate boards while shoppers compare "
"melons, taste cheese, and haggle over flowers wrapped in "
"newspaper. By noon the stalls are shaded by striped awnings "
"and the square smells of coffee, dust, and ripe peaches. ") * 8
EVAL_W = ("The night train rolls through pine forests and small "
"stations where a single lamp burns above the platform. "
"Passengers sleep under woollen blankets while the conductor "
"checks tickets and notes each stop in a worn ledger. Beyond "
"the window, rivers flash silver under the moon and distant "
"farmhouses show one lit window before the dark returns. ") * 8


def select_candidate(cycles=(84, 85), results_dir=None):
    """Min CAL_B delta among eligible variants; None if none beats
    the pre-registered alloc81c threshold (strict)."""
    base = Path(results_dir) if results_dir else Path(__file__).parent / "results"
    cands = []
    for cyc in cycles:
        d = json.loads((base / f"predictive_alloc{cyc}.json").read_text())
        for tag, v in d["variants"].items():
            if v["eligible"]:
                cands.append((v["cal_b"]["delta_vs_base"], tag))
    cands.sort()
    if not cands or cands[0][0] >= ALLOC81C_DELTA:
        return None, (cands[0] if cands else None)
    return cands[0], cands[0]


def slice_checks(degradations, pooled):
    degs = list(degradations)
    return dict(
        each_slice_ppl_ok=bool(all(d <= MAX_DEG for d in degs)),
        pooled_ppl_ok=bool(pooled <= MAX_DEG),
        spread_ok=bool(max(degs) - min(degs) <= MAX_SPREAD))


def build(a, encode, src, damping=2.5, alpha=0.25, shrink=2.0,
          cal_texts=None, alpha_mlp=0.0):
    cal_texts = cal_texts or CAL_TEXTS
    ids = {k: np.array(encode(v)[:512]) for k, v in cal_texts.items()}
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
        elif alpha_mlp:
            affine_one(n, reps, raw, W, cap_dense, qcap, alpha_mlp)
    print("affine_s", alpha, round(time.perf_counter() - t0), flush=True)
    return reps, raw, ids


def run_variants(a, cycle, specs, experiment):
    encode, cal_b, base_nll, src, fp16 = ctx(a)
    variants, ids = {}, None
    for tag, kw in specs:
        reps, raw, ids = build(a, encode, src, **kw)
        snap = snap_all(reps, 7, 6)
        v = variant(reps, raw, tag, cal_b, fp16, base_nll)
        v.update(snap_scales_keep=7, snap_codebooks_keep=6, snap=snap,
                 **{k: (sorted(val) if k == "cal_texts" else val)
                    for k, val in kw.items()})
        variants[tag] = v
    passed = any(v["eligible"]
                 and v["cal_b"]["delta_vs_base"] < ALLOC81C_DELTA
                 for v in variants.values())
    return finish(cycle, dict(
        experiment=experiment, g0_approved=False, cycle=cycle,
        thresholds=dict(min_linears_compression=MIN_COMP,
                        cal_b_delta_strictly_below_alloc81c=ALLOC81C_DELTA),
        inputs={k: input_fingerprint((CAL8 if k in CAL8 else CAL_TEXTS)[k], ids[k]) for k in ids},
        fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
        variants=variants,
        checks=dict(any_variant_better_than_alloc81c=bool(passed)),
        verdict="PASSOU" if passed else "FALHOU"))


def cycle86(a):
    sel, best = select_candidate()
    if sel is None:
        return finish(86, dict(
            experiment="alloc86 sem candidato 84/85 melhor que alloc81c "
                       "em CAL_B; X/Y nao medidas/preservadas, not G0",
            g0_approved=False, cycle=86,
            thresholds=dict(cal_b_delta_strictly_below_alloc81c=ALLOC81C_DELTA),
            best_cal_b_delta=best[0] if best else None,
            best_tag=best[1] if best else None,
            checks=dict(candidate_better_than_alloc81c=False),
            verdict="FALHOU"))
    delta, tag = sel
    src_json = None
    for cyc in (84, 85):
        d = json.loads((Path(__file__).parent
                        / f"results/predictive_alloc{cyc}.json").read_text())
        if tag in d["variants"]:
            src_json = d["variants"][tag]
    encode, cal_b, base_nll, src, fp16 = ctx(a)
    texts = {"eval_x_market": EVAL_V, "eval_y_railway": EVAL_W}
    ids = {k: np.array(encode(v)[:512]) for k, v in texts.items()}
    assert all(len(v) == 512 for v in ids.values())
    all_texts = list(CAL8.values()) + [CAL_B, F.EVAL, EVAL_B, EVAL_C,
                 EVAL_D, EVAL_E, EVAL_F, EVAL_G, EVAL_H, EVAL_I, EVAL_J,
                 EVAL_K, EVAL_L, EVAL_M, EVAL_N, EVAL_O, EVAL_P, EVAL_Q,
                 EVAL_R, EVAL_S, EVAL_T, EVAL_U, EVAL_V_OLD, EVAL_W_OLD,
                 EVAL_V, EVAL_W]
    hashes = {hashlib.sha256(t.encode()).hexdigest() for t in all_texts}
    cand = load_encoded(src_json["container_unsigned"])
    reps = dict(cand.reps)
    raw = {n: arr.astype(np.float16) for n, arr in cand.raw.items()}
    sel_info = dict(tag=tag, cal_b_delta=delta,
                    source="min CAL_B delta entre elegiveis 84/85")
    print("selected", sel_info, flush=True)
    model, info = signed_model(reps, raw, "alloc86")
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
    return finish(86, dict(
        experiment="alloc86 veredito candidato 84/85 selecionado por "
                   "CAL_B em fatias novas intocadas EVAL_X/Y 512+512, "
                   "signed, not G0",
        g0_approved=False, cycle=86, selected=sel_info,
        thresholds=dict(max_each_slice_degradation=MAX_DEG,
                        max_pooled_degradation=MAX_DEG,
                        max_spread_pp=MAX_SPREAD,
                        min_linears_compression=MIN_COMP,
                        cal_b_delta_strictly_below_alloc81c=ALLOC81C_DELTA),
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
    ap.add_argument("--cycle", type=int, choices=(84, 85, 86), required=True)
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
    if a.cycle == 84:
        return run_variants(a, 84, [
            ("alloc84-shrink1.5-damping2.5-affineattn0.35",
             dict(damping=2.5, alpha=0.35, shrink=1.5)),
            ("alloc84-shrink1.5-damping3.0-affineattn0.35",
             dict(damping=3.0, alpha=0.35, shrink=1.5)),
            ("alloc84-shrink2.0-damping2.5-affineattn0.45",
             dict(damping=2.5, alpha=0.45, shrink=2.0))],
            "alloc84 combinacao vencedores 81/82 shrink/damping/"
            "afim-atencao 4x512 snap7/6 gate CAL_B estrito vs "
            "alloc81c, signed, not G0")
    if a.cycle == 85:
        return run_variants(a, 85, [
            ("alloc85-cal8-damping2.5-affineattn0.35",
             dict(damping=2.5, alpha=0.35, shrink=2.0,
                  cal_texts=CAL8)),
            ("alloc85-affineattn0.35-affinemlp0.25",
             dict(damping=2.5, alpha=0.35, shrink=2.0,
                  alpha_mlp=0.25))],
            "alloc85 calibracao 8x512 e afim MLP+atencao sobre "
            "receita 81c snap7/6 gate CAL_B estrito vs alloc81c, "
            "signed, not G0")
    return cycle86(a)


if __name__ == "__main__":
    raise SystemExit(main())
