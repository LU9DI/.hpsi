"""Head smoothed CAL moments (power 0.5) in v2 experimental pipeline.

Bottleneck after PR #101: embed_in INT4 + embed_out scaled+calib5 with
moments_power=1.0 FALHOU (PPL +16.55%, whole 3.40x, dense=0); embed_in
INT4 alone measured PPL 4.93 vs fp16 5.05, so the head is the damage.
Single change vs PR #101: head training/scale-fitting uses smoothed
diagonal CAL moments, moments**0.5 renormalised (Feature 028 measured
power 0.5 better than raw moments on real tensors; raw final-hidden
moments span orders of magnitude and capture training). Same rate,
same container v2, linears/QKV/embed_in untouched from PR #100/#101
containers. Calibration = CAL 512 tokens (head moments only), disjoint
from EVAL 512 tokens; calibration != evaluation. Thresholds fixed
BEFORE running, identical to PR #101: PASSOU iff eval PPL degradation
vs fp16 <=5% AND whole-container compression vs fixture >=3.0x AND
embeddings payload <=30% of fp16 embeddings AND dense=0. 70M only;
PASS does not approve G0 / declare maturity. Fixture outside Git,
size+SHA verified by load_weights; no download.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi import codec
from hpsi.experimental_pipeline import (
    EMBED_BITS, EMBED_NAMES, HEAD_MOMENTS_POWER, load_encoded,
    quantize_model_embeddings, write_encoded)

MAX_PPL_DEGRADATION, MIN_WHOLE_COMPRESSION, MAX_EMBED_FRACTION = 0.05, 3.0, 0.30


def verdict(fp16_ppl, ppl, whole_compression, embed_fraction, dense_bytes):
    deg = ppl / fp16_ppl - 1
    checks = dict(ppl_ok=deg <= MAX_PPL_DEGRADATION,
                  whole_compression_ok=whole_compression >= MIN_WHOLE_COMPRESSION,
                  embeddings_ok=embed_fraction <= MAX_EMBED_FRACTION,
                  no_dense_ok=dense_bytes == 0)
    return deg, checks, all(checks.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    ap.add_argument("--container-in", default="/tmp/hpsi-experimental.hpsi")
    ap.add_argument("--container-out", default="/tmp/hpsi-experimental-v2-sqrt.hpsi")
    a = ap.parse_args()
    W = F.load_weights(a.model_file)
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    ids = np.array(encode(F.EVAL)[:512])
    cal = np.array(encode(F.CAL)[:512])
    assert not set(cal.tolist()) == set(ids.tolist()) and F.CAL != F.EVAL
    fp16_ppl, _ = F.ppl(W, ids)
    capture = {}
    F.forward(W, cal, capture=capture)  # CAL only: head moments
    head_moments = codec.diagonal_moments(capture["embed_out.weight"])
    v1 = load_encoded(a.container_in)
    assert not v1.embed_reps, "container-in must be v1 (fp16 embeddings)"
    t = time.perf_counter()
    encoded = quantize_model_embeddings(v1, head_moments, bits=EMBED_BITS)
    quantize_s = time.perf_counter() - t
    write_encoded(a.container_out, encoded)
    model = load_encoded(a.container_out)
    t = time.perf_counter()
    ppl, nll = model.perplexity(ids)
    inference_s = time.perf_counter() - t
    fp16_embed = sum(W[n].size for n in EMBED_NAMES) * 2
    embed_fraction = model.embeddings_payload_bytes / fp16_embed
    whole = F.EXPECTED_SIZE / model.container_bytes
    dense = int(model.stats.dense_weight_bytes_materialized)
    deg, checks, passed = verdict(fp16_ppl, ppl, whole, embed_fraction, dense)
    r = dict(
        experiment="embed_in INT4 + embed_out scaled+calib5 head moments_power=0.5 "
                   "in v2 experimental pipeline, pythia-70m, not G0, no maturity claim",
        head_moments_power=HEAD_MOMENTS_POWER, pr101_ppl_degradation=0.1654855679626992,
        thresholds=dict(max_ppl_degradation=MAX_PPL_DEGRADATION,
                        min_whole_container_compression=MIN_WHOLE_COMPRESSION,
                        max_embeddings_fraction=MAX_EMBED_FRACTION,
                        no_dense="dense_bytes==0"),
        calibration="CAL 512 tokens (head moments only), disjoint from EVAL",
        fp16_ppl=fp16_ppl, ppl=ppl, nll=nll, ppl_degradation=deg,
        v1_container_bytes=v1.container_bytes,
        container_bytes=model.container_bytes,
        fixture_bytes=F.EXPECTED_SIZE, whole_model_compression=whole,
        embeddings_payload_bytes=model.embeddings_payload_bytes,
        fp16_embeddings_bytes=fp16_embed, embeddings_fraction=embed_fraction,
        linears_payload_bytes=model.linears_payload_bytes,
        dense_bytes_materialized=dense, quantize_s=quantize_s,
        inference_s_512_tokens=inference_s,
        checks=checks, verdict="PASSOU" if passed else "FALHOU")
    out = Path(__file__).parent / "results/head_moments_sqrt.json"
    out.write_text(json.dumps(r, indent=2) + "\n")
    print(json.dumps(r, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
