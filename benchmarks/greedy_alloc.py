"""Brief8: greedy residual/stage allocation at compression >=2.2x.

From PR#98 (QKV6 fp16 residual + calib5 rest: +1.43% PPL, 2.00x).
Sensitivity per linear tensor is measured ONLY on calibration text
(F.CAL): single-tensor delta-NLL (first 128 cal tokens) vs fp16 for scaled+calib stages
4/5/6/7 and fp16 residual (delta 0). Greedy upgrades from all-4 by
calibration delta-NLL reduction per added artifact byte, spending up
to the byte budget for 2.2x and never exceeding it; single-tensor
deltas are near noise, so spending continues at the best (possibly
<=0) ratio until no upgrade fits, rather than underspending. Evaluation text
(F.EVAL, disjoint, hashes recorded) is touched once, for the final
allocated model. Thresholds fixed BEFORE running: FALHOU if eval PPL
degradation >5%, OR compression <2.2x, OR the batch-1 kernel
allocates a whole fp16 tensor (dense_bytes>0 or tracemalloc peak >=
largest linear fp16 bytes). 70M only; PASS does not approve G0.
Fixture outside Git, size+SHA verified by load_weights; no download.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time, tracemalloc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi import codec

MAX_PPL_DEGRADATION, MIN_COMPRESSION = 0.05, 2.2
OPTIONS = [4, 5, 6, 7, None]  # None = fp16 residual


def artifact_bytes(shape, stages):
    m, n = shape
    if stages is None:
        return m * n * 2
    return stages * m * (n // 8) + stages * 256 * 8 * 2 + m * (n // 128) * 2


def greedy(names, shapes, deltas, budget):
    """deltas[name][i] = calib delta-NLL at OPTIONS[i]. Returns
    (choice_index per name, total_bytes). Best benefit/byte first,
    spending until no upgrade fits the budget."""
    idx = {n: 0 for n in names}
    total = sum(artifact_bytes(shapes[n], OPTIONS[0]) for n in names)
    while True:
        best = None
        for n in names:
            i = idx[n]
            if i + 1 >= len(OPTIONS):
                continue
            gain = deltas[n][i] - deltas[n][i + 1]
            cost = (artifact_bytes(shapes[n], OPTIONS[i + 1])
                    - artifact_bytes(shapes[n], OPTIONS[i]))
            if total + cost > budget:
                continue
            if best is None or gain / cost > best[0]:
                best = (gain / cost, n, cost)
        if best is None:
            return idx, total
        idx[best[1]] += 1
        total += best[2]


def verdict(fp16_ppl, ppl, compression, dense_bytes, peak, whole):
    deg = ppl / fp16_ppl - 1
    checks = dict(ppl_ok=deg <= MAX_PPL_DEGRADATION,
                  compression_ok=compression >= MIN_COMPRESSION,
                  allocation_ok=dense_bytes == 0 and peak < whole)
    return deg, checks, all(checks.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    a = ap.parse_args()
    t0 = time.perf_counter()
    W = F.load_weights(a.model_file)
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    cal = np.array(encode(F.CAL)[:512]); ids = np.array(encode(F.EVAL)[:512])
    cap = {}; F.forward(W, cal, capture=cap)
    moments = {k: codec.diagonal_moments(v) for k, v in cap.items()}
    cal_sens = cal[:128]
    _, cal_nll = F.ppl(W, cal_sens)
    reps, deltas = {}, {}
    for name in F.LINEARS:
        reps[name], deltas[name] = {}, []
        for stages in OPTIONS[:-1]:
            rep = codec.train_scaled_additive(
                W[name], stages, group=128, moments=moments.get(name),
                sample_size=F.SAMPLE_SIZE, iterations=F.ITERATIONS,
                init="kmeans++")
            assert rep.artifact_bytes == artifact_bytes(W[name].shape, stages)
            reps[name][stages] = rep
            w1 = dict(W); w1[name] = codec.decode_scaled_additive_reference(rep)
            deltas[name].append(F.ppl(w1, cal_sens)[1] - cal_nll)
        deltas[name].append(0.0)
        print(name, [round(d, 5) for d in deltas[name]], flush=True)
    shapes = {n: W[n].shape for n in F.LINEARS}
    fp16_bytes = sum(W[n].size for n in F.LINEARS) * 2
    budget = int(fp16_bytes / MIN_COMPRESSION)
    idx, art = greedy(F.LINEARS, shapes, deltas, budget)
    alloc = {n: OPTIONS[idx[n]] for n in F.LINEARS}
    w2 = dict(W)
    for n in F.LINEARS:
        if alloc[n] is not None:
            w2[n] = codec.decode_scaled_additive_reference(reps[n][alloc[n]])
    fp16_ppl, _ = F.ppl(W, ids)
    ppl, nll = F.ppl(w2, ids)
    compression = fp16_bytes / art
    # Allocation probe: largest non-fp16 allocated rep, batch 1.
    probe = max((n for n in F.LINEARS if alloc[n] is not None),
                key=lambda n: W[n].size)
    stats = codec.KernelStats()
    tracemalloc.start()
    codec.scaled_additive_kernel(
        np.zeros((1, W[probe].shape[1]), dtype=np.float32),
        reps[probe][alloc[probe]], stats)
    peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    whole = max(W[n].size for n in F.LINEARS) * 2
    deg, checks, passed = verdict(fp16_ppl, ppl, compression,
                                  int(stats.dense_weight_bytes_materialized),
                                  int(peak), int(whole))
    r = dict(
        experiment="greedy calib-sensitivity stage/fp16 allocation, "
                   "pythia-70m, not G0",
        thresholds=dict(max_ppl_degradation=MAX_PPL_DEGRADATION,
                        min_compression=MIN_COMPRESSION,
                        allocation="dense_bytes==0 and peak<whole fp16"),
        prompts=dict(cal_sha256=hashlib.sha256(F.CAL.encode()).hexdigest(),
                     eval_sha256=hashlib.sha256(F.EVAL.encode()).hexdigest(),
                     cal_tokens=int(len(cal)), cal_sensitivity_tokens=int(len(cal_sens)), eval_tokens=int(len(ids))),
        fixture=dict(size=F.EXPECTED_SIZE, sha256=F.EXPECTED_SHA256),
        sensitivity_cal_delta_nll={n: deltas[n] for n in F.LINEARS},
        options=OPTIONS, allocation=alloc, artifact_bytes=art,
        budget_bytes=budget, fp16_ppl=fp16_ppl, ppl=ppl, nll=nll,
        ppl_degradation=deg, compression=compression,
        allocation_probe=dict(tensor=probe, stages=alloc[probe],
            dense_bytes=int(stats.dense_weight_bytes_materialized),
            kernel_peak_bytes=int(peak), whole_fp16_bytes=int(whole)),
        checks=checks, encode_s=time.perf_counter() - t0,
        verdict="PASSOU" if passed else "FALHOU")
    out = Path(__file__).parent / "results/greedy_alloc.json"
    out.write_text(json.dumps(r, indent=2) + "\n")
    print("alloc", alloc); print(r["verdict"], deg, compression, checks)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
