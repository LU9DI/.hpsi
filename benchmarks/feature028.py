"""Feature 028 benchmark: closing the 4-bit gap (dim 2, moments^0.5).

Whole-model Pythia-70m perplexity (canonical fixture, size+SHA-256
verified, model/tokenizer outside Git; forward/BPE reused from
feature027) for scaled additive at dim 8/4/2 with raw vs square-root
calibration moments, against INT4/FP16 at the same nominal rate.
bpw counts codes+codebooks+scales (packed+scales for INT). Kernel
latency is timed WITHOUT tracemalloc (the 027 benchmark timed under
tracing, inflating the allocation-heavy lookup loop); peak memory is
measured in a separate traced run. This does not approve D-15 G0.

Usage: python3 benchmarks/feature028.py --model-file PATH
       --tokenizer-file PATH [--variants a,b] [--out-dir DIR]
       python3 benchmarks/feature028.py --smoke [--out-dir DIR]
"""
from __future__ import annotations
import argparse, json, sys, time, tracemalloc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import feature027 as F
from hpsi import codec

SAMPLE_SIZE, ITERATIONS = 32768, 10
# label, dim, stages, moments_power (None = no moments), scope
PLAN = [('dim8-mom', 8, 4, 1.0, 'linears'),
        ('dim4-sqrt', 4, 2, 0.5, 'linears'),
        ('dim2-mom', 2, 1, 1.0, 'linears'),
        ('dim2-sqrt', 2, 1, 0.5, 'linears'),
        ('dim2-sqrt+emb', 2, 1, 0.5, 'linears+emb')]

def run_variant(W, ids, moments, label, dim, stages, power, scope):
    names = F.LINEARS + (F.EMB if scope == 'linears+emb' else [])
    w2 = dict(W); t = time.perf_counter(); art = mse = cnt = 0
    for name in names:
        w = W[name]
        rep = codec.train_scaled_additive(
            w, stages, dim=dim, group=128, moments=moments.get(name),
            moments_power=power if name in moments else 1.0, sample_size=SAMPLE_SIZE,
            iterations=ITERATIONS, init='kmeans++')
        dec = codec.decode_scaled_additive_reference(rep)
        w2[name] = dec; art += rep.artifact_bytes
        mse += float(((dec - w) ** 2).sum()); cnt += w.size
    enc = time.perf_counter() - t; p, nll = F.ppl(w2, ids)
    row = dict(variant=label, ppl=p, nll=nll, encode_s=enc,
               artifact_mb=art / 1e6, bpw=art * 8 / cnt,
               weight_mse=mse / cnt, scope=scope)
    print(label, {k: (round(v, 4) if isinstance(v, float) else v)
                  for k, v in row.items()}, flush=True)
    return row

def kernel_bench(shapes=((512, 2048), (2048, 512), (1536, 512), (512, 512)),
                 trials=9):
    rng = np.random.default_rng(28); rows = []
    for shape in shapes:
        w = (rng.standard_normal(shape) * 0.02).astype(np.float32)
        reps = {'dim2-sqrt-hybrid': codec.train_scaled_additive(
                    w, 1, dim=2, sample_size=8192, iterations=3,
                    init='kmeans++'),
                'int4': codec.quantize_int(w, 4)}
        fns = {'dim2-sqrt-hybrid': codec.scaled_additive_kernel,
               'int4': codec.int_kernel}
        for batch in (1, 64):
            x = rng.standard_normal((batch, shape[1])).astype(np.float32)
            for name, rep in reps.items():
                times = []
                for _ in range(trials):
                    t = time.perf_counter(); fns[name](x, rep)
                    times.append(time.perf_counter() - t)
                tracemalloc.start(); fns[name](x, rep)
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
                rows.append(dict(shape=list(shape), batch=batch, kernel=name,
                                 median_ms=float(np.median(times) * 1000),
                                 peak_mb=peak / 1e6))
            times = []
            for _ in range(trials):
                t = time.perf_counter(); x @ w.T
                times.append(time.perf_counter() - t)
            rows.append(dict(shape=list(shape), batch=batch,
                             kernel='fp32_dense',
                             median_ms=float(np.median(times) * 1000),
                             peak_mb=None))
    for r in rows: print('kernel', r, flush=True)
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-file'); ap.add_argument('--tokenizer-file')
    ap.add_argument('--variants', default='all')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--out-dir', default=str(Path(__file__).parent / 'results'))
    a = ap.parse_args(); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        rng = np.random.default_rng(0)
        w = (rng.standard_normal((128, 512))
             * np.linspace(0.01, 1, 128)[:, None]).astype(np.float32)
        mom = codec.diagonal_moments(rng.standard_normal((64, 512)).astype(np.float32))
        rep = codec.train_scaled_additive(
            w, 1, dim=2, moments=mom, moments_power=0.5,
            sample_size=8192, iterations=5, init='kmeans++')
        result = dict(smoke=True, artifact_bytes=rep.artifact_bytes,
                      mse=float(((codec.decode_scaled_additive_reference(rep) - w) ** 2).mean()),
                      kernels=kernel_bench(shapes=((128, 512),), trials=3))
    else:
        if not a.model_file or not a.tokenizer_file:
            ap.error('--model-file and --tokenizer-file required (outside Git)')
        W = F.load_weights(a.model_file)
        encode_text, decode_ids = F.make_tokenizer(json.load(open(a.tokenizer_file)))
        ids = np.array(encode_text(F.EVAL)[:512])
        cal_ids = np.array(encode_text(F.CAL)[:512])
        assert decode_ids(list(ids)) == F.EVAL[:len(decode_ids(list(ids)))]
        cap = {}; F.forward(W, cal_ids, capture=cap)
        moments = {k: codec.diagonal_moments(v) for k, v in cap.items()}; del cap
        p, nll = F.ppl(W, ids); print('FP16 ppl', p, 'nll', nll, flush=True)
        rows = [dict(variant='fp16', ppl=p, nll=nll),
                F.run_variant(W, ids, moments, 'int4', 'int', 4, 'linears')]
        want = None if a.variants == 'all' else set(a.variants.split(','))
        for label, dim, stages, power, scope in PLAN:
            if want is None or label in want:
                rows.append(run_variant(W, ids, moments, label, dim,
                                        stages, power, scope))
        result = dict(smoke=False, eval_tokens=int(len(ids)),
                      cal_tokens=int(len(cal_ids)), variants=rows,
                      kernels=kernel_bench())
    (out / 'feature028.json').write_text(json.dumps(result, indent=2))
    lines = ['# Feature 028 results', '']
    for r in result.get('variants', []):
        lines.append(f"- {r['variant']}: PPL {r['ppl']:.3f} NLL {r['nll']:.4f}"
                     + (f" bpw {r['bpw']:.3f} artifact {r['artifact_mb']:.2f} MB "
                        f"encode {r['encode_s']:.1f} s mse {r['weight_mse']:.3e}"
                        if 'bpw' in r else ''))
    for r in result.get('kernels', []):
        lines.append(f"- kernel {r['kernel']} {r['shape']} batch {r['batch']}: "
                     f"{r['median_ms']:.2f} ms median, peak {r['peak_mb']} MB")
    (out / 'feature028.md').write_text("\n".join(lines) + "\n")
    print('wrote', out / 'feature028.json', out / 'feature028.md')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
