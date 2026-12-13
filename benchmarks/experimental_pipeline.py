"""End-to-end experimental pipeline on pythia-70m: encode (approved
PR #98 config: QKV6 fp16 residual + scaled+calib5 rest) -> .hpsi
container on disk -> load/verify/decode -> kernel inference PPL.
Thresholds fixed BEFORE running: PASSOU iff eval PPL degradation
<=5% vs fp16 AND linears compression >=1.9x (fp16 linears bytes /
container linears payload incl. fp16 residual, codes, codebooks,
scales) AND no dense coded weight materialised in inference.
Whole-container bytes vs fixture size reported separately (embeddings
stay fp16, so whole-model compression is far below linears). 70M
only; PASS does not approve G0 / declare maturity. Fixture outside
Git, size+SHA verified by load_weights; no download.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi.experimental_pipeline import (
    encode_model, linear_names, load_encoded, write_encoded)

MAX_PPL_DEGRADATION, MIN_COMPRESSION = 0.05, 1.9


def verdict(fp16_ppl, ppl, compression, dense_bytes):
    deg = ppl / fp16_ppl - 1
    checks = dict(ppl_ok=deg <= MAX_PPL_DEGRADATION,
                  compression_ok=compression >= MIN_COMPRESSION,
                  no_dense_ok=dense_bytes == 0)
    return deg, checks, all(checks.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    ap.add_argument("--container", default="/tmp/hpsi-experimental.hpsi")
    a = ap.parse_args()
    W = F.load_weights(a.model_file)
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    ids = np.array(encode(F.EVAL)[:512])
    cal = np.array(encode(F.CAL)[:512])
    fp16_ppl, _ = F.ppl(W, ids)
    t = time.perf_counter()
    encoded = encode_model(W, cal)
    encode_s = time.perf_counter() - t
    t = time.perf_counter()
    write_encoded(a.container, encoded)
    write_s = time.perf_counter() - t
    t = time.perf_counter()
    model = load_encoded(a.container)
    load_s = time.perf_counter() - t
    t = time.perf_counter()
    ppl, nll = model.perplexity(ids)
    inference_s = time.perf_counter() - t
    fp16_linears = sum(W[n].size for n in linear_names(6)) * 2
    compression = fp16_linears / model.linears_payload_bytes
    dense = int(model.stats.dense_weight_bytes_materialized)
    deg, checks, passed = verdict(fp16_ppl, ppl, compression, dense)
    r = dict(
        experiment="experimental pipeline encode->container->decode->"
                   "kernel inference, QKV6 residual+calib5, pythia-70m, "
                   "not G0, no maturity claim",
        thresholds=dict(max_ppl_degradation=MAX_PPL_DEGRADATION,
                        min_linears_compression=MIN_COMPRESSION,
                        no_dense="dense_bytes==0"),
        fp16_ppl=fp16_ppl, ppl=ppl, nll=nll, ppl_degradation=deg,
        linears_compression=compression,
        linears_payload_bytes=model.linears_payload_bytes,
        container_bytes=model.container_bytes,
        fixture_bytes=F.EXPECTED_SIZE,
        whole_model_compression=F.EXPECTED_SIZE / model.container_bytes,
        dense_bytes_materialized=dense,
        encode_s=encode_s, write_s=write_s, load_s=load_s,
        inference_s_512_tokens=inference_s,
        checks=checks, verdict="PASSOU" if passed else "FALHOU")
    out = Path(__file__).parent / "results/experimental_pipeline.json"
    out.write_text(json.dumps(r, indent=2) + "\n")
    print(json.dumps(r, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
