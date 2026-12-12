"""Feature 041: chunked-dense prefill kernel vs tiled (040) vs numpy.
040 tiled loses to numpy at batch 64 (random table gathers). Dense
reconstructs W in 256-row chunks (transient 1-4 MB) and FMA-matmul.
Interleaved timing (VM drift)."""
import ctypes, json, statistics, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hpsi.codec import ScaledAdditiveRepresentation, scaled_additive_lookup_kernel
from feature040 import NativeTiled

SRC = Path(__file__).resolve().parents[1] / 'native' / 'scaled_additive.c'
_lib = None
def lib():
    global _lib
    if _lib is None:
        out = Path(tempfile.mkdtemp()) / 'sa.so'
        subprocess.run(['gcc', '-O3', '-march=native', '-ffast-math',
                        '-fopenmp', '-shared', '-fPIC', str(SRC),
                        '-o', str(out)], check=True)
        _lib = ctypes.CDLL(str(out))
        f = _lib.sa_dense_chunk
        f.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 8
        f.restype = None
    return _lib

class NativeDense(NativeTiled):
    def __init__(self, rep, chunk=256):
        super().__init__(rep); self.chunk = chunk
    def __call__(self, x):
        rep = self.rep; m, n = rep.shape; batch = x.shape[0]
        x = np.ascontiguousarray(x, dtype=np.float32)
        y = np.empty((batch, m), np.float32)
        K = rep.codebooks.shape[1]
        wbuf = np.empty(self.chunk * n, np.float32)
        lib().sa_dense_chunk(x.ctypes.data, self.codes.ctypes.data,
            self.cb.ctypes.data, self.scales.ctypes.data, y.ctypes.data,
            wbuf.ctypes.data, batch, m, n, rep.dim, rep.group,
            rep.stages, K, self.chunk)
        return y

def main(artifact):
    z = np.load(Path(artifact) / 'dim2.npz')
    man = json.loads((Path(artifact) / 'manifest.json').read_text())
    rng = np.random.default_rng(41); rows = []; seen = set()
    for idx, lin in enumerate(man['linears']):
        shape = tuple(lin['shape'])
        if shape in seen: continue
        seen.add(shape)
        rep = ScaledAdditiveRepresentation(
            codes=z[f'{idx}.codes'], codebooks=z[f'{idx}.codebooks'],
            scales=z[f'{idx}.scales'], shape=shape, dim=2, group=128)
        fns = {'numpy': lambda v: scaled_additive_lookup_kernel(v, rep),
               'tiled': NativeTiled(rep), 'dense': NativeDense(rep)}
        for batch in (8, 64):
            x = rng.standard_normal((batch, shape[1]), dtype=np.float32)
            ref = scaled_additive_lookup_kernel(x, rep)
            rel = float(np.linalg.norm(fns['dense'](x) - ref)
                        / np.linalg.norm(ref))
            ts = {k: [] for k in fns}
            for _ in range(5):
                for k, f in fns.items():
                    t = time.perf_counter(); f(x)
                    ts[k].append((time.perf_counter() - t) * 1e3)
            med = {k: statistics.median(v) for k, v in ts.items()}
            rows.append(dict(shape=list(shape), batch=batch, rel=rel,
                             numpy_ms=med['numpy'], tiled_ms=med['tiled'],
                             dense_ms=med['dense'],
                             wbuf_mb=256 * shape[1] * 4 / 1e6,
                             speedup_vs_numpy=med['numpy'] / med['dense'],
                             speedup_vs_tiled=med['tiled'] / med['dense']))
            print(rows[-1], flush=True)
    out = Path(__file__).parent / 'results' / 'feature041.json'
    out.write_text(json.dumps(rows, indent=1))
    md = ['# Feature 041 results (chunked-dense prefill, real 410m artifact 033)',
          '', 'gcc -O3 -march=native -ffast-math -fopenmp, OMP_NUM_THREADS=2, '
          'interleaved median of 5, shared/contended VM (ratios are the '
          'signal); chunk=256 rows, transient W 1-4 MB; G0 NOT approved.', '',
          '| shape | batch | rel err | numpy ms | tiled ms | dense ms | vs numpy | vs tiled |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    md += [f"| {r['shape'][0]}x{r['shape'][1]} | {r['batch']} | "
           f"{r['rel']:.2e} | {r['numpy_ms']:.2f} | {r['tiled_ms']:.2f} | "
           f"{r['dense_ms']:.2f} | {r['speedup_vs_numpy']:.2f}x | "
           f"{r['speedup_vs_tiled']:.2f}x |" for r in rows]
    (out.with_suffix('.md')).write_text('\n'.join(md) + '\n')

if __name__ == '__main__':
    main(sys.argv[1])
