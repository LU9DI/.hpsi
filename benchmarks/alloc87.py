"""alloc87 whole-model compression beyond 3.5x linears (pre-registered).

Context: alloc86 linears 3.5032x PASSOU, but embeddings stay fp16 raw
(103.0 MB of the 113.9 MB container), so whole-model compression vs
the 166.0 MB fixture is only ~1.46x. Embeddings coded alone measured
whole 3.40x with PPL +5.0009% (head_moments_sqrt, FALHOU by 0.0009pp;
head is the damage, embed_in INT4 alone was not).

New mechanism (never tried in this repo): weighted low-rank residual
correction of the coded head, R = W - decode(head) approximated by
A B (rank r, fp16 factors, SVD weighted by sqrt CAL moments).
Inference adds (h B^T) A^T; no dense head/residual materialised.
Combined with alloc86 linears (entropy v4 preserved through
quantize_model_embeddings) + embed_in INT4 + head scaled additive
moments_power=0.5, container manifest v5.

Pre-registered BEFORE running: ranks {0,4,8,16} selected ONLY by
CAL_B NLL (selection slice, disclosed burned for selection);
verdict on fresh untouched slices EVAL_Z1/Z2 512+512. PASSOU iff
whole-container compression >= 4.0x vs fixture AND each slice PPL
degradation <= 5% AND pooled <= 5% AND spread <= 3pp AND dense=0
AND exact correction roundtrip. Negatives recorded, no re-selection
on Z1/Z2. Not G0, no GO. Fixture/checkpoint outside Git.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi import codec
from hpsi.experimental_pipeline import (
    EMBED_NAMES, ExperimentalModel, head_lowrank_correction,
    input_fingerprint, load_encoded, quantize_model_embeddings,
    write_encoded)
from alloc51_53 import CK
from pipeline_stability import CAL_B

RANKS = (0, 4, 8, 16)
MIN_WHOLE, MAX_DEG, MAX_SPREAD = 4.0, 0.05, 0.03
EVAL_Z1 = ("The observatory dome opens after sunset and the telescope "
"turns slowly toward the winter constellations. Astronomers log the "
"seeing, swap filters, and argue about a faint smudge near the edge "
"of the frame while the kettle boils in the warm room below. By "
"midnight the charts are covered in pencil marks and cold coffee. ") * 8
EVAL_Z2 = ("Rows of vines climb the dry hillside above the river, and "
"workers move between them with baskets and pruning shears. The "
"cellar below the farmhouse smells of oak and crushed grapes, and "
"every barrel is chalked with the year, the slope, and the name of "
"the family that tended that corner of the vineyard. ") * 8


def verdict(whole, degs, pooled, dense, exact):
    checks = dict(
        whole_compression_ok=bool(whole >= MIN_WHOLE),
        each_slice_ppl_ok=bool(all(d <= MAX_DEG for d in degs)),
        pooled_ppl_ok=bool(pooled <= MAX_DEG),
        spread_ok=bool(max(degs) - min(degs) <= MAX_SPREAD),
        no_dense_ok=bool(dense == 0),
        exact_roundtrip_ok=bool(exact))
    return checks, all(checks.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    a = ap.parse_args()
    src_path = CK / "hpsi-predictive-alloc86.unsigned.hpsi"
    if not src_path.exists():
        print("missing checkpoint", src_path, file=sys.stderr)
        return 2
    W = F.load_weights(a.model_file)
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    cal = np.array(encode(F.CAL)[:512])
    cal_b = np.array(encode(CAL_B)[:512])
    capture = {}
    F.forward(W, cal, capture=capture)
    moments = codec.diagonal_moments(capture["embed_out.weight"])
    src = load_encoded(str(src_path))
    t = time.perf_counter()
    encoded = quantize_model_embeddings(src, moments)
    quantize_s = time.perf_counter() - t
    print("quantize_s", round(quantize_s), "entropy",
          encoded.entropy_codes, encoded.entropy_aux, flush=True)
    head_rep = encoded.embed_reps[EMBED_NAMES[1]]
    raw32 = {n: arr.astype(np.float32) for n, arr in encoded.raw.items()}
    variants = {}
    for rank in RANKS:
        correction = None
        if rank:
            A, B = head_lowrank_correction(
                W[EMBED_NAMES[1]], head_rep, moments, rank)
            correction = (A.astype(np.float32), B.astype(np.float32))
        model = ExperimentalModel(
            reps=encoded.reps, raw=raw32, layers=encoded.layers,
            manifest={}, embed_reps=encoded.embed_reps,
            residual=encoded.residual, head_correction=correction)
        ppl, nll = model.perplexity(cal_b)
        variants[rank] = dict(cal_b_ppl=ppl, cal_b_nll=nll,
                              correction_bytes=int(sum(
                                  x.size * 2 for x in correction))
                              if correction else 0)
        print("rank", rank, variants[rank], flush=True)
    rank = min(RANKS, key=lambda r: variants[r]["cal_b_nll"])
    if rank:
        encoded.head_correction = head_lowrank_correction(
            W[EMBED_NAMES[1]], head_rep, moments, rank)
    out_path = CK / "hpsi-predictive-alloc87.unsigned.hpsi"
    write_encoded(str(out_path), encoded)
    model = load_encoded(str(out_path))
    exact = bool(rank == 0 or all(
        np.array_equal(model.head_correction[i],
                       encoded.head_correction[i].astype(np.float32))
        for i in range(2)))
    texts = {"eval_z1_observatory": EVAL_Z1, "eval_z2_vineyard": EVAL_Z2}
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
    checks, passed = verdict(whole, degs, pooled, dense, exact)
    result = dict(
        experiment="alloc87 alloc86 linears + coded embeddings + "
                   "weighted low-rank head correction, rank selected "
                   "by CAL_B, fresh EVAL_Z1/Z2, not G0, no GO",
        g0_approved=False, cycle=87,
        thresholds=dict(min_whole_compression=MIN_WHOLE,
                        max_each_slice_degradation=MAX_DEG,
                        max_pooled_degradation=MAX_DEG,
                        max_spread_pp=MAX_SPREAD),
        selected_rank=rank, variants={str(k): v for k, v in variants.items()},
        inputs={k: input_fingerprint(texts[k], ids[k]) for k in texts},
        fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
        slices=slices, pooled_degradation=pooled,
        spread=max(degs) - min(degs),
        container_bytes=model.container_bytes,
        whole_model_compression=whole,
        linears_payload_bytes=model.linears_payload_bytes,
        embeddings_payload_bytes=model.embeddings_payload_bytes,
        dense_bytes_materialized=dense, quantize_s=quantize_s,
        manifest_kind=model.manifest["kind"],
        checks=checks, verdict="PASSOU" if passed else "FALHOU")
    out = Path(__file__).parent / "results/predictive_alloc87.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in
                      ("verdict", "checks", "selected_rank",
                       "whole_model_compression", "container_bytes")},
                     indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
