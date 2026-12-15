"""alloc78/79/80 seletivo + afim seletivo (pre-registro, antes de rodar).

Contexto: alloc76 refit Hessian seletivo SO MLP damping2.5 CAL_B
delta-0.015315055847167969 comp3.5033x PASSOU; alloc77 PASSOU
fatias novas R+4.286% S+2.033% pooled+3.151% spread2.25pp.
B-S QUEIMADAS: nao selecionar/medir nelas (so hash p/ distincao).
G0 NAO aprovado, nao declarar. AGPL provavel NAO aplicada.
Selecao SOMENTE por CAL_B. Base=alloc58/72/76: calibracao 4x512,
shrink2.0, afim0.25, snap7/6. Embeddings sao raw fp16 fora das
linears (sem reps/codebooks): refit seletivo MLP+embeddings nao
se aplica a esta representacao, nao testado.
Gate comum 78/79: PASSOU iff >=1 variante elegivel comp>=3.50x
honesta incl provenance E CAL_B delta<-0.015315055847167969
(alloc76, estrito) E dense0 E peak<fp16 E roundtrip exato E
provenance E churn0.
78 variacoes seletivas do refit (afim0.25 em todas):
   (a) so atencao damping2.5 (inverso do 76; MLP sem refit);
   (b) so MLP damping2.0; (c) so MLP damping3.0.
   Hipotese: isolar se o ganho do 76 e do MLP ou de poupar a
   atencao, e se damping otimo seletivo difere do global 2.5.
79 variacao estrutural inedita: afim seletivo sobre a receita 76
   (refit so MLP damping2.5): (a) afim0.25 so MLP, atencao sem
   correcao afim; (b) afim0.25 so atencao, MLP refit sem afim.
   Afim sempre cobriu todas as linears; nunca isolado por tipo.
80 veredito: candidato=min CAL_B entre elegiveis 78/79; SOMENTE
   se delta<alloc76 mede fatias novas intocadas EVAL_T
   observatorio + EVAL_U ceramica 512+512 (senao FALHOU sem
   queimar T/U). PASSOU iff cada<=5% E pooled<=5% E spread<=3pp
   E comp>=3.50x E checks comuns. Negativos registrados nos
   JSONs, sem re-selecao, mesmo destaque que positivos.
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
from alloc51_53 import common, finish, signed_model
from alloc54_56 import EVAL_D, EVAL_E, churn_ok, ctx, variant
from alloc57_59 import CAL_TEXTS, EVAL_F, EVAL_G
from alloc60_62 import CAL_TEXTS as CAL8, EVAL_H, EVAL_I
from alloc63_65 import EVAL_J, EVAL_K
from alloc66_68 import EVAL_L, EVAL_M
from alloc69_71 import EVAL_N, EVAL_O
from alloc72_74 import EVAL_P, EVAL_Q
from alloc75_77 import EVAL_R, EVAL_S
from pipeline_stability import CAL_B, EVAL_B, EVAL_C
from predictive_alloc42 import capture_inputs

MIN_COMP, MAX_DEG, MAX_SPREAD = 3.50, 0.05, 0.03
ALLOC76_DELTA = -0.015315055847167969
EVAL_T = ("At the observatory on the ridge, astronomers open the "
"dome before sunset and let the telescope cool to the night air. "
"They calibrate the spectrograph with arc lamps, log seeing "
"conditions every hour, and track a faint comet as it drifts "
"against the star field. Coffee goes cold beside the monitors, "
"wind rattles the shutters, and by dawn the disks hold a night "
"of spectra waiting for reduction and careful measurement. ") * 8
EVAL_U = ("In the ceramics studio, potters wedge clay on canvas "
"boards, centre lumps on spinning wheels, and pull walls thin "
"with wet fingertips. Shelves fill with bowls drying under "
"plastic, glazes are mixed from ash and iron oxide, and the "
"kiln is loaded shelf by shelf with cones to witness the "
"firing. When the door opens two days later, crackled surfaces "
"and deep tenmoku browns reward the long, patient wait. ") * 8


def is_mlp(n):
    return ".mlp." in n


def build_selective(a, encode, src, refit="mlp", damping=2.5,
                    affine="all"):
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
        if (refit == "all" or (refit == "mlp") == is_mlp(n)):
            reps[n] = codec.refine_codebooks_hessian(
                W[n], reps[n], cap_dense[n], center_shrinkage=2.0,
                damping=damping)
    print("refit_s", refit, damping, round(time.perf_counter() - t0),
          flush=True)
    mq = ExperimentalModel(
        reps=reps, raw={n: v.astype(np.float32)
                        for n, v in raw.items()},
        layers=6, manifest={}, residual=())
    qcap = capture_inputs(mq, list(ids.values()))
    for n in sorted(reps):
        if (affine == "all" or (affine == "mlp") == is_mlp(n)):
            affine_one(n, reps, raw, W, cap_dense, qcap, 0.25)
    print("affine_s", affine, round(time.perf_counter() - t0),
          flush=True)
    return reps, raw, ids


def run_variants(a, cycle, specs, experiment):
    encode, cal_b, base_nll, src, fp16 = ctx(a)
    variants, ids = {}, None
    for tag, kw in specs:
        reps, raw, ids = build_selective(a, encode, src, **kw)
        snap = snap_all(reps, 7, 6)
        v = variant(reps, raw, tag, cal_b, fp16, base_nll)
        v.update(snap_scales_keep=7, snap_codebooks_keep=6,
                 snap=snap, **kw)
        variants[tag] = v
    passed = any(v["eligible"]
                 and v["cal_b"]["delta_vs_base"] < ALLOC76_DELTA
                 for v in variants.values())
    return finish(cycle, dict(
        experiment=experiment, g0_approved=False, cycle=cycle,
        thresholds=dict(min_linears_compression=MIN_COMP,
                        cal_b_delta_strictly_below_alloc76=
                        ALLOC76_DELTA),
        inputs={k: input_fingerprint(CAL_TEXTS[k], ids[k])
                for k in ids},
        fixture=dict(size=F.EXPECTED_SIZE,
                     sha256=F.EXPECTED_SHA256),
        variants=variants,
        checks=dict(any_variant_better_than_alloc76=bool(passed)),
        verdict="PASSOU" if passed else "FALHOU"))


def cycle80(a):
    cands = []
    for cyc in (78, 79):
        d = json.load(open(Path(__file__).parent
                           / f"results/predictive_alloc{cyc}.json"))
        for tag, v in d["variants"].items():
            if v["eligible"]:
                cands.append((v["cal_b"]["delta_vs_base"], tag, v))
    cands.sort(key=lambda x: x[0])
    if not cands or cands[0][0] >= ALLOC76_DELTA:
        return finish(80, dict(
            experiment="alloc80 sem candidato 78/79 melhor que "
                       "alloc76 em CAL_B; T/U nao medidas/"
                       "preservadas, not G0",
            g0_approved=False, cycle=80,
            thresholds=dict(cal_b_delta_strictly_below_alloc76=
                            ALLOC76_DELTA),
            best_cal_b_delta=cands[0][0] if cands else None,
            best_tag=cands[0][1] if cands else None,
            checks=dict(candidate_better_than_alloc76=False),
            verdict="FALHOU"))
    _, tag, sel = cands[0]
    encode, cal_b, base_nll, src, fp16 = ctx(a)
    texts = {"eval_t_observatory": EVAL_T, "eval_u_ceramics": EVAL_U}
    ids = {k: np.array(encode(v)[:512]) for k, v in texts.items()}
    assert all(len(v) == 512 for v in ids.values())
    all_texts = list(CAL8.values()) + [CAL_B, F.EVAL, EVAL_B,
                 EVAL_C, EVAL_D, EVAL_E, EVAL_F, EVAL_G, EVAL_H,
                 EVAL_I, EVAL_J, EVAL_K, EVAL_L, EVAL_M,
                 EVAL_N, EVAL_O, EVAL_P, EVAL_Q, EVAL_R, EVAL_S,
                 EVAL_T, EVAL_U]
    hashes = {hashlib.sha256(t.encode()).hexdigest()
              for t in all_texts}
    cand = load_encoded(sel["container_unsigned"])
    reps = dict(cand.reps)
    raw = {n: arr.astype(np.float16) for n, arr in cand.raw.items()}
    sel_info = dict(tag=tag, cal_b_delta=cands[0][0],
                    source="min CAL_B delta entre elegiveis 78/79")
    print("selected", sel_info, flush=True)
    model, info = signed_model(reps, raw, "alloc80")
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
    return finish(80, dict(
        experiment="alloc80 veredito candidato 78/79 selecionado "
                   "por CAL_B em fatias novas intocadas EVAL_T/U "
                   "512+512, signed, not G0",
        g0_approved=False, cycle=80, selected=sel_info,
        thresholds=dict(max_each_slice_degradation=MAX_DEG,
                        max_pooled_degradation=MAX_DEG,
                        max_spread_pp=MAX_SPREAD,
                        min_linears_compression=MIN_COMP,
                        cal_b_delta_strictly_below_alloc76=
                        ALLOC76_DELTA),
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
    ap.add_argument("--cycle", type=int, choices=(78, 79, 80),
                    required=True)
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    a = ap.parse_args()
    if a.cycle == 78:
        return run_variants(a, 78, [
            ("alloc78-attnonly-damping2.5",
             dict(refit="attn", damping=2.5)),
            ("alloc78-mlponly-damping2.0",
             dict(refit="mlp", damping=2.0)),
            ("alloc78-mlponly-damping3.0",
             dict(refit="mlp", damping=3.0))],
            "alloc78 refit seletivo attn-only2.5 + MLP-only "
            "damping{2.0,3.0} 4x512 shrink2.0 afim0.25 snap7/6 "
            "gate CAL_B estrito vs alloc76, signed, not G0")
    if a.cycle == 79:
        return run_variants(a, 79, [
            ("alloc79-mlprefit-affinemlp",
             dict(refit="mlp", damping=2.5, affine="mlp")),
            ("alloc79-mlprefit-affineattn",
             dict(refit="mlp", damping=2.5, affine="attn"))],
            "alloc79 afim seletivo {so MLP, so atencao} sobre "
            "refit MLP damping2.5 4x512 shrink2.0 snap7/6 gate "
            "CAL_B estrito vs alloc76, signed, not G0")
    return cycle80(a)


if __name__ == "__main__":
    raise SystemExit(main())
