"""Feature 040: batch-tiled native kernel for prefill (batch>=8).

036: per-row native loses to numpy at batch>=8 (0.19-1.12x), so
prefill/prompt processing stays on the slow numpy path. Tiled variant
loads each code byte once per 8 rows; table layout [s][g][k][tile]
makes the per-code gather contiguous. Interleaved timing (VM drift).
"""
import ctypes, json, statistics, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hpsi.codec import ScaledAdditiveRepresentation, scaled_additive_lookup_kernel
from feature036 import Native

SRC = Path(__file__).resolve().parents[1] / 'native' / 'scaled_additive.c'
_lib = None
def lib():
    global _lib
    if _lib is None:
        out = Path(tempfile.mkdtemp()) / 'sa.so'
        subprocess.run(['gcc', '-O3', '-march=native', '-fopenmp', '-shared',
                        '-fPIC', str(SRC), '-o', str(out)], check=True)
        _lib = ctypes.CDLL(str(out))
        f = _lib.sa_kernel_tiled
        f.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 7
        f.restype = None
    return _lib

class NativeTiled(Native):
    def __call__(self, x):
        rep = self.rep; m, n = rep.shape; batch = x.shape[0]
        x = np.ascontiguousarray(x, dtype=np.float32)
        y = np.empty((batch, m), np.float32)
        G, K = n // rep.dim, rep.codebooks.shape[1]
        table = np.empty(8 * rep.stages * G * K, np.float32)
        lib().sa_kernel_tiled(x.ctypes.data, self.codes.ctypes.data,
            self.cb.ctypes.data, self.scales.ctypes.data, y.ctypes.data,
            table.ctypes.data, batch, m, n, rep.dim, rep.group,
            rep.stages, K)
        return y

def main(artifact):
    z = np.load(Path(artifact) / 'dim2.npz')
    man = json.loads((Path(artifact) / 'manifest.json').read_text())
    rng = np.random.default_rng(40); rows = []; seen = set()
    for idx, lin in enumerate(man['linears']):
        shape = tuple(lin['shape'])
        if shape in seen: continue
        seen.add(shape)
        rep = ScaledAdditiveRepresentation(
            codes=z[f'{idx}.codes'], codebooks=z[f'{idx}.codebooks'],
            scales=z[f'{idx}.scales'], shape=shape, dim=2, group=128)
        fns = {'numpy': lambda v: scaled_additive_lookup_kernel(v, rep),
               'native': Native(rep), 'tiled': NativeTiled(rep)}
        for batch in (8, 64):  # prefill only; batch1 stays per-row (036)
            x = rng.standard_normal((batch, shape[1]), dtype=np.float32)
            ref = scaled_additive_lookup_kernel(x, rep)
            rel = float(np.linalg.norm(fns['tiled'](x) - ref)
                        / np.linalg.norm(ref))
            ts = {k: [] for k in fns}
            for _ in range(5):
                for k, f in fns.items():
                    t = time.perf_counter(); f(x)
                    ts[k].append((time.perf_counter() - t) * 1e3)
            med = {k: statistics.median(v) for k, v in ts.items()}
            rows.append(dict(shape=list(shape), batch=batch, rel=rel,
                             numpy_ms=med['numpy'], native_ms=med['native'],
                             tiled_ms=med['tiled'],
                             speedup_vs_numpy=med['numpy'] / med['tiled'],
                             speedup_vs_native=med['native'] / med['tiled']))
            print(rows[-1], flush=True)
    out = Path(__file__).parent / 'results' / 'feature040.json'
    out.write_text(json.dumps(rows, indent=1))
    md = ['# Feature 040 results (batch-tiled native kernel, real 410m artifact 033)',
          '', 'gcc -O3 -march=native -fopenmp, OMP_NUM_THREADS=2, interleaved '
          'median of 5, shared VM (ratios are the signal); G0 NOT approved.', '',
          '| shape | batch | rel err | numpy ms | native ms | tiled ms | vs numpy | vs native |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    md += [f"| {r['shape'][0]}x{r['shape'][1]} | {r['batch']} | "
           f"{r['rel']:.2e} | {r['numpy_ms']:.3f} | {r['native_ms']:.3f} | "
           f"{r['tiled_ms']:.3f} | {r['speedup_vs_numpy']:.2f}x | "
           f"{r['speedup_vs_native']:.2f}x |" for r in rows]
    (out.with_suffix('.md')).write_text('\n'.join(md) + '\n')

if __name__ == '__main__':
    main(sys.argv[1])
