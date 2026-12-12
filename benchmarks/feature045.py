"""Feature 045: native (036) vs dense-chunk (041) crossover, batch 1-8.

044 left batch 2-7 unmeasured. The 410m artifact is not in Git, so this
uses deterministic synthetic dim2 reps in the 410m linear shapes;
ratios are the signal, G0 NOT approved, real-artifact remeasure owed.
"""
import json, statistics, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hpsi.codec import ScaledAdditiveRepresentation, scaled_additive_lookup_kernel
from feature036 import Native
from feature041 import NativeDense

SHAPES = [(1024, 1024), (4096, 1024), (1024, 4096)]

def make_rep(shape, rng, dim=2, group=128, stages=2, k=256):
    m, n = shape
    return ScaledAdditiveRepresentation(
        codes=rng.integers(0, k, (stages, m, n // dim), dtype=np.uint8),
        codebooks=(rng.standard_normal((stages, k, dim)) * 0.05).astype(np.float16),
        scales=np.ones((m, n // group), np.float16),
        shape=shape, dim=dim, group=group)

def main(trials=7):
    rng = np.random.default_rng(45); rows = []
    for shape in SHAPES:
        rep = make_rep(shape, rng)
        fns = {'native': Native(rep), 'dense': NativeDense(rep)}
        for batch in range(1, 9):
            x = rng.standard_normal((batch, shape[1]), dtype=np.float32)
            ref = scaled_additive_lookup_kernel(x, rep)
            rel = {k: float(np.linalg.norm(f(x) - ref) / np.linalg.norm(ref))
                   for k, f in fns.items()}
            ts = {k: [] for k in fns}
            for _ in range(trials):
                for k, f in fns.items():
                    t = time.perf_counter(); f(x)
                    ts[k].append((time.perf_counter() - t) * 1e3)
            med = {k: statistics.median(v) for k, v in ts.items()}
            rows.append(dict(shape=list(shape), batch=batch, rel=rel,
                             native_ms=med['native'], dense_ms=med['dense'],
                             winner=min(med, key=med.get)))
            print(rows[-1], flush=True)
    out = Path(__file__).parent / 'results' / 'feature045.json'
    out.write_text(json.dumps(rows, indent=1))
    md = ['# Feature 045 results (crossover batch 1-8, synthetic dim2)', '',
          'Deterministic synthetic reps in 410m linear shapes (artifact '
          'absent); interleaved median of 7, shared VM, ratios are the '
          'signal; G0 NOT approved.', '',
          '| shape | batch | native ms | dense ms | winner |',
          '|---|---:|---:|---:|---|']
    md += [f"| {r['shape'][0]}x{r['shape'][1]} | {r['batch']} | "
           f"{r['native_ms']:.2f} | {r['dense_ms']:.2f} | {r['winner']} |"
           for r in rows]
    out.with_suffix('.md').write_text('\n'.join(md) + '\n')

if __name__ == '__main__':
    main()
