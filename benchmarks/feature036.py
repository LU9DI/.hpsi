"""Feature 036: native C scaled-additive kernel vs numpy lookup."""
import ctypes, json, statistics, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hpsi.codec import ScaledAdditiveRepresentation, scaled_additive_lookup_kernel

SRC = Path(__file__).resolve().parents[1] / 'native' / 'scaled_additive.c'
_lib = None
def lib():
    global _lib
    if _lib is None:
        out = Path(tempfile.mkdtemp()) / 'sa.so'
        subprocess.run(['gcc','-O3','-march=native','-fopenmp','-shared',
                        '-fPIC',str(SRC),'-o',str(out)], check=True)
        _lib = ctypes.CDLL(str(out))
        f = _lib.sa_kernel
        f.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int]*7
        f.restype = None
    return _lib

class Native:
    def __init__(self, rep):
        self.rep = rep
        self.codes = np.ascontiguousarray(rep.codes)
        self.cb = np.ascontiguousarray(rep.codebooks, dtype=np.float32)
        self.scales = np.ascontiguousarray(rep.scales, dtype=np.float32)
    def __call__(self, x):
        rep = self.rep; m, n = rep.shape; batch = x.shape[0]
        x = np.ascontiguousarray(x, dtype=np.float32)
        y = np.empty((batch, m), np.float32)
        G, K = n // rep.dim, rep.codebooks.shape[1]
        table = np.empty(batch * rep.stages * G * K, np.float32)
        lib().sa_kernel(x.ctypes.data, self.codes.ctypes.data,
            self.cb.ctypes.data, self.scales.ctypes.data, y.ctypes.data,
            table.ctypes.data, batch, m, n, rep.dim, rep.group,
            rep.stages, K)
        return y

def bench(fn, x, trials=15):
    fn(x); ts = []
    for _ in range(trials):
        t = time.perf_counter(); fn(x); ts.append(time.perf_counter()-t)
    return statistics.median(ts)

def main(artifact):
    z = np.load(Path(artifact) / 'dim2.npz')
    man = json.loads((Path(artifact)/'manifest.json').read_text())
    rng = np.random.default_rng(35); rows = []; seen = set()
    for idx, lin in enumerate(man['linears']):
        shape = tuple(lin['shape'])
        if shape in seen: continue
        seen.add(shape)
        rep = ScaledAdditiveRepresentation(
            codes=z[f'{idx}.codes'], codebooks=z[f'{idx}.codebooks'],
            scales=z[f'{idx}.scales'], shape=shape, dim=2, group=128)
        nat = Native(rep)
        for batch in (1, 8, 64):
            x = rng.standard_normal((batch, shape[1]), dtype=np.float32)
            ref = scaled_additive_lookup_kernel(x, rep); got = nat(x)
            rel = float(np.linalg.norm(got-ref)/np.linalg.norm(ref))
            tn = bench(lambda v: scaled_additive_lookup_kernel(v, rep), x,
                       trials=9 if batch == 64 else 15)
            tc = bench(nat, x, trials=9 if batch == 64 else 15)
            rows.append(dict(shape=list(shape), batch=batch, rel=rel,
                             numpy_ms=tn*1e3, native_ms=tc*1e3,
                             speedup=tn/tc))
            print(rows[-1], flush=True)
    out = Path(__file__).parent / 'results' / 'feature036.json'
    out.write_text(json.dumps(rows, indent=1))
    md = ['# Feature 036 results (native C kernel, real 410m artifact 033)',
          '', 'gcc -O3 -march=native -fopenmp via ctypes; median ms, '
          'shared VM (same-run ratios are the signal); G0 NOT approved.', '',
          '| shape | batch | rel err | numpy ms | native ms | speedup |',
          '|---|---:|---:|---:|---:|---:|']
    md += [f"| {r['shape'][0]}x{r['shape'][1]} | {r['batch']} | "
           f"{r['rel']:.2e} | {r['numpy_ms']:.3f} | {r['native_ms']:.3f} "
           f"| {r['speedup']:.2f}x |" for r in rows]
    (out.with_suffix('.md')).write_text('\n'.join(md) + '\n')

if __name__ == '__main__':
    main(sys.argv[1])
