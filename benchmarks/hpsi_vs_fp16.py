"""End-to-end experiment: fp16 vs HPSI (scaled+calib4, linears) pythia-70m.

Thresholds fixed BEFORE running (Claude brief): FAIL if perplexity
degrades >5% vs fp16, OR compression <1.9x (fp16 bytes / artifact
bytes over the compressed linears), OR the batch-1 kernel allocates a
whole fp16 tensor (dense_weight_bytes_materialized>0 or tracemalloc
peak >= largest linear fp16 bytes). Fixed prompts: feature027 EVAL/CAL,
SHA-256 recorded. Fixture outside Git, size+SHA verified by load_weights.
70M scale only; PASS here still does not approve G0.
Usage: python3 benchmarks/hpsi_vs_fp16.py --model-file P --tokenizer-file P
"""
from __future__ import annotations
import argparse, hashlib, json, sys, tracemalloc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import feature027 as F
from hpsi import codec

MAX_PPL_DEGRADATION, MIN_COMPRESSION = 0.05, 1.9


def verdict(fp16_ppl, hpsi_ppl, compression, dense_bytes, peak, whole):
    checks = dict(
        ppl_ok=hpsi_ppl <= fp16_ppl * (1 + MAX_PPL_DEGRADATION),
        compression_ok=compression >= MIN_COMPRESSION,
        allocation_ok=dense_bytes == 0 and peak < whole)
    return dict(**checks, passed=all(checks.values()),
                ppl_degradation=hpsi_ppl / fp16_ppl - 1,
                compression=compression)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    ap.add_argument("--out-dir",
                    default=str(Path(__file__).parent / "results"))
    a = ap.parse_args()
    W = F.load_weights(a.model_file)
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    ids = np.array(encode(F.EVAL)[:512])
    cal = np.array(encode(F.CAL)[:512])
    cap = {}; F.forward(W, cal, capture=cap)
    moments = {k: codec.diagonal_moments(v) for k, v in cap.items()}
    fp16_ppl, fp16_nll = F.ppl(W, ids)
    row = F.run_variant(W, ids, moments, "scaled+calib4",
                        "scaled+calib", 4, "linears")
    linear_elems = sum(W[n].size for n in F.LINEARS)
    compression = linear_elems * 2 / (row["artifact_mb"] * 1e6)
    # Allocation probe on the largest linear, batch 1, real rep.
    name = max(F.LINEARS, key=lambda n: W[n].size)
    rep = codec.train_scaled_additive(
        W[name], 4, group=128, moments=moments.get(name),
        sample_size=F.SAMPLE_SIZE, iterations=F.ITERATIONS,
        init="kmeans++")
    stats = codec.KernelStats()
    tracemalloc.start()
    codec.scaled_additive_kernel(
        np.zeros((1, W[name].shape[1]), dtype=np.float32), rep, stats)
    peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    whole = W[name].size * 2
    v = verdict(fp16_ppl, row["ppl"], compression,
                int(stats.dense_weight_bytes_materialized), int(peak),
                int(whole))
    result = dict(
        experiment="fp16 vs HPSI scaled+calib4 linears, pythia-70m only, "
                   "not G0",
        thresholds=dict(max_ppl_degradation=MAX_PPL_DEGRADATION,
                        min_compression=MIN_COMPRESSION,
                        allocation="dense_bytes==0 and peak<whole fp16"),
        prompts=dict(eval_sha256=hashlib.sha256(F.EVAL.encode()).hexdigest(),
                     cal_sha256=hashlib.sha256(F.CAL.encode()).hexdigest(),
                     eval_tokens=int(len(ids))),
        fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
        fp16=dict(ppl=fp16_ppl, nll=fp16_nll), hpsi=row,
        allocation=dict(tensor=name, dense_bytes=int(
            stats.dense_weight_bytes_materialized),
            kernel_peak_bytes=int(peak), whole_fp16_bytes=int(whole)),
        verdict=v)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "hpsi_vs_fp16.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("PASSOU" if v["passed"] else "FALHOU", v)
    return 0 if v["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
