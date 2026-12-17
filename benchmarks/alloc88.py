"""alloc88 head Hessian refit at same bytes (pre-registered).

alloc87 FALHOU: whole 3.923x, fresh degradations 12.31%/7.55%.
Ablation on CAL_B (fp16 NLL 1.30590): linears-only 1.32481,
+embed_in INT4 1.32599, +head coded 1.35436, both 1.36030. The
coded head is the damage; low-rank correction gained only
-0.00083 NLL at rank16 (+1.63 MB) and affine logit correction
hurt CAL_B. New mechanism for the head: Hessian codebook refit
(refine_codebooks_hessian, proven on MLP linears alloc81-86,
never applied to the head), byte count unchanged, rank0.

Pre-registered BEFORE running: variants {base, refine CAL
shrink1.5/damping3.0, refine CAL8 shrink1.5/damping3.0, refine
CAL8 shrink2.5/damping2.5} selected ONLY by CAL_B NLL; verdict
on fresh untouched EVAL_Z3/Z4 512+512. PASSOU iff whole >= 4.0x
AND each/pooled degradation <= 5% AND spread <= 3pp AND dense=0.
Negatives recorded. Not G0, no GO.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi import codec
from hpsi.experimental_pipeline import (
    EMBED_NAMES, EncodedModel, ExperimentalModel, input_fingerprint,
    load_encoded, write_encoded)
from alloc51_53 import CK
from alloc60_62 import CAL_TEXTS as CAL8
from alloc87 import verdict
from pipeline_stability import CAL_B

EVAL_Z3 = ("Fishing boats return to the harbour before dawn, their "
"decks stacked with crates of silver fish and tangled nets. Gulls "
"circle the masts while merchants weigh the catch, argue over "
"prices, and load ice into trucks bound for inland towns. The "
"lighthouse keeper logs the weather and brews tea. ") * 12
EVAL_Z4 = ("The desert road runs straight between red mesas, past "
"dry wells and the ruins of a stagecoach station. Travellers stop "
"at noon under a single cottonwood tree, share water from canvas "
"bags, and watch dust devils spin across the salt flats toward "
"distant blue mountains that never seem closer. ") * 12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    a = ap.parse_args()
    src_path = CK / "hpsi-predictive-alloc87.unsigned.hpsi"
    if not src_path.exists():
        print("missing checkpoint", src_path, file=sys.stderr)
        return 2
    W = F.load_weights(a.model_file)
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    cal_b = np.array(encode(CAL_B)[:512])
    src = load_encoded(str(src_path))
    head = src.embed_reps[EMBED_NAMES[1]]

    def capture(texts):
        hs = []
        for text in texts:
            cap = {}
            F.forward(W, np.array(encode(text)[:512]), capture=cap)
            hs.append(cap["embed_out.weight"])
        return np.concatenate(hs)

    cal_h = capture([F.CAL])
    cal8_h = capture(list(CAL8.values()))
    variants = {"base": head}
    for tag, h, shrink, damping in (
            ("refine_cal_s1.5_d3.0", cal_h, 1.5, 3.0),
            ("refine_cal8_s1.5_d3.0", cal8_h, 1.5, 3.0),
            ("refine_cal8_s2.5_d2.5", cal8_h, 2.5, 2.5)):
        t = time.perf_counter()
        variants[tag] = codec.refine_codebooks_hessian(
            W[EMBED_NAMES[1]], head, h, center_shrinkage=shrink,
            damping=damping)
        print(tag, "refine_s", round(time.perf_counter() - t), flush=True)
    scores = {}
    for tag, rep in variants.items():
        model = ExperimentalModel(
            reps=src.reps, raw=src.raw, layers=src.layers, manifest={},
            embed_reps={EMBED_NAMES[0]: src.embed_reps[EMBED_NAMES[0]],
                        EMBED_NAMES[1]: rep},
            residual=src.residual)
        ppl, nll = model.perplexity(cal_b)
        scores[tag] = dict(cal_b_ppl=ppl, cal_b_nll=nll)
        print(tag, scores[tag], flush=True)
    selected = min(scores, key=lambda t: scores[t]["cal_b_nll"])
    encoded = EncodedModel(
        reps=src.reps, layers=src.layers,
        stages=src.manifest["stages"], group=src.manifest["group"],
        residual=src.residual, entropy_codes=True, entropy_aux=True,
        embed_reps={EMBED_NAMES[0]: src.embed_reps[EMBED_NAMES[0]],
                    EMBED_NAMES[1]: variants[selected]},
        raw={n: arr.astype(np.float16) for n, arr in src.raw.items()})
    out_path = CK / "hpsi-predictive-alloc88.unsigned.hpsi"
    write_encoded(str(out_path), encoded)
    model = load_encoded(str(out_path))
    texts = {"eval_z3_harbour": EVAL_Z3, "eval_z4_desert": EVAL_Z4}
    ids = {k: np.array(encode(v)[:512]) for k, v in texts.items()}
    assert all(len(v) == 512 for v in ids.values())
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
    whole = F.EXPECTED_SIZE / model.container_bytes
    dense = int(model.stats.dense_weight_bytes_materialized)
    checks, passed = verdict(whole, degs, pooled, dense, True)
    result = dict(
        experiment="alloc88 head Hessian refit same bytes, selected "
                   "by CAL_B, fresh EVAL_Z3/Z4, not G0, no GO",
        g0_approved=False, cycle=88, selected=selected, variants=scores,
        thresholds=dict(min_whole_compression=4.0,
                        max_each_slice_degradation=0.05,
                        max_pooled_degradation=0.05, max_spread_pp=0.03),
        inputs={k: input_fingerprint(texts[k], ids[k]) for k in texts},
        fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
        slices=slices, pooled_degradation=pooled,
        spread=max(degs) - min(degs),
        container_bytes=model.container_bytes,
        whole_model_compression=whole,
        linears_payload_bytes=model.linears_payload_bytes,
        embeddings_payload_bytes=model.embeddings_payload_bytes,
        dense_bytes_materialized=dense, manifest_kind=model.manifest["kind"],
        checks=checks, verdict="PASSOU" if passed else "FALHOU")
    out = Path(__file__).parent / "results/predictive_alloc88.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in
                      ("verdict", "checks", "selected",
                       "whole_model_compression", "container_bytes")},
                     indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
