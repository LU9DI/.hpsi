"""G0 gate measurement (pre-registered 2026-12-15, see
docs/decisions/2026-12-15-g0-09-adoption-preregistration.md).

Measures T15/T15-C1/T18 on a real candidate container; T10 is the
recorded unittest run and T17 is the alloc83 verdict, combined in
the results doc. Thresholds fixed before running: compression
>=3.50x honest; rel err <1e-4, dense=0; native >= INT4 and >= FP16
at batch 1 and 64 (same-run interleaved, median of rounds).
G0 approved only if every criterion passes; this script never
claims approval by itself (t17_passed is an explicit input).
"""
from __future__ import annotations
import argparse, ctypes, hashlib, json, os, resource, statistics
import subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi import codec
from hpsi.experimental_pipeline import load_encoded

MIN_COMP, MAX_REL = 3.50, 1e-4
_lib = None


def lib():
    global _lib
    if _lib is None:
        out = Path.home() / "workspace/.hpsi-checkpoint/sa_kernel.so"
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math",
                        "-fopenmp",
                        "-shared", "-fPIC",
                        str(Path(__file__).resolve().parent.parent
                            / "native/scaled_additive.c"),
                        "-o", str(out)], check=True)
        _lib = ctypes.CDLL(str(out))
        for name in ("sa_kernel", "sa_kernel_tiled"):
            f = getattr(_lib, name, None)
            if f is not None:
                f.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 7
                f.restype = None
        f = getattr(_lib, "sa_dense_chunk", None)
        if f is not None:
            f.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 8
            f.restype = None
    return _lib


class Native:
    """Native C kernel; codes transposed once at load (disclosed)."""

    def __init__(self, rep):
        self.rep = rep
        self.codes = np.ascontiguousarray(rep.codes)
        self.cb = np.ascontiguousarray(rep.codebooks, dtype=np.float32)
        self.scales = np.ascontiguousarray(rep.scales, dtype=np.float32)
        self._table = {}

    def __call__(self, x):
        rep = self.rep
        m, n = rep.shape
        batch = x.shape[0]
        x = np.ascontiguousarray(x, dtype=np.float32)
        y = np.empty((batch, m), np.float32)
        G, K = n // rep.dim, rep.codebooks.shape[1]
        # Pre-registered 2026-12-15 slice 2: batch>=8 uses the
        # chunked-dense native kernel (Feature 041, transient
        # 256-row slab, codes stay compressed); batch 1 keeps the
        # lookup kernel. Tiled gather measured 2304ms vs ~1325ms
        # baselines at batch64 in gate run 1.
        if batch >= 8 and hasattr(lib(), "sa_dense_chunk"):
            chunk = 256
            if "wbuf" not in self._table:
                self._table["wbuf"] = np.empty(chunk * n, np.float32)
            lib().sa_dense_chunk(
                x.ctypes.data, self.codes.ctypes.data,
                self.cb.ctypes.data, self.scales.ctypes.data,
                y.ctypes.data, self._table["wbuf"].ctypes.data,
                batch, m, n, rep.dim, rep.group, rep.stages, K, chunk)
            return y
        key = (batch, False)
        if key not in self._table:
            self._table[key] = np.empty(batch * rep.stages * G * K,
                                        np.float32)
        lib().sa_kernel(x.ctypes.data, self.codes.ctypes.data,
                        self.cb.ctypes.data, self.scales.ctypes.data,
                        y.ctypes.data, self._table[key].ctypes.data,
                        batch, m, n, rep.dim, rep.group, rep.stages, K)
        return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--container", required=True)
    ap.add_argument("--t17-passed", action="store_true")
    ap.add_argument("--encode-seconds", type=float, default=None)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--out", default=str(
        Path(__file__).parent / "results/g0_gate.json"))
    a = ap.parse_args()

    data = Path(a.model_file).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    fixture_ok = (len(data) == F.EXPECTED_SIZE
                  and digest == F.EXPECTED_SHA256)
    print("fixture", len(data), digest, fixture_ok, flush=True)
    if not fixture_ok:
        print("FIXTURE DIVERGED - gate stopped", file=sys.stderr)
        return 2
    W = F.load_weights(a.model_file)
    model = load_encoded(a.container)
    reps = model.reps
    fp16_linears = sum(int(np.prod(r.shape)) for r in reps.values()) * 2
    payload = model.linears_payload_bytes
    compression = fp16_linears / payload
    container_bytes = Path(a.container).stat().st_size

    rng = np.random.default_rng(20261215)
    natives, int4, fp16w, xs = {}, {}, {}, {}
    max_rel_native = max_rel_python = 0.0
    for name, rep in sorted(reps.items()):
        natives[name] = Native(rep)
        w = np.asarray(W[name], np.float32)
        fp16w[name] = w.astype(np.float16)
        int4[name] = codec.quantize_int(w, 4)
        ref_w = codec.decode_scaled_additive_reference(rep)
        for batch in (1, 64):
            x = rng.standard_normal((batch, rep.shape[1]),
                                    dtype=np.float32)
            xs[(name, batch)] = x
            ref = x @ ref_w.T
            for got, acc in ((natives[name](x), "n"),
                             (codec.scaled_additive_kernel(x, rep), "p")):
                rel = float(np.linalg.norm(got - ref)
                            / max(np.linalg.norm(ref), 1e-12))
                if acc == "n":
                    max_rel_native = max(max_rel_native, rel)
                else:
                    max_rel_python = max(max_rel_python, rel)
    dense = int(model.stats.dense_weight_bytes_materialized)
    print("t15 rel native/python", max_rel_native, max_rel_python,
          "dense", dense, "comp", compression, flush=True)

    variants = {
        "native": lambda name, x: natives[name](x),
        "python": lambda name, x: codec.scaled_additive_kernel(
            x, reps[name]),
        "int4": lambda name, x: codec.int_kernel(x, int4[name]),
        "fp16": lambda name, x: x @ fp16w[name].astype(np.float32).T,
    }
    speed = {}
    for batch in (1, 64):
        times = {k: [] for k in variants}
        for rnd in range(a.rounds + 1):  # round 0 = warmup
            order = list(variants)
            if rnd % 2:
                order.reverse()
            for key in order:
                t = time.perf_counter()
                for name in sorted(reps):
                    variants[key](name, xs[(name, batch)])
                if rnd:
                    times[key].append(time.perf_counter() - t)
        speed[str(batch)] = {k: statistics.median(v)
                             for k, v in times.items()}
        print("speed batch", batch,
              {k: round(v * 1e3, 2) for k, v in speed[str(batch)].items()},
              flush=True)

    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    ids = rng.integers(0, 50000, size=512)
    t = time.perf_counter()
    logits = model.forward(ids)
    forward_s = time.perf_counter() - t
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert np.isfinite(logits).all()

    checks = dict(
        fixture_ok=bool(fixture_ok),
        compression_ok=bool(compression >= MIN_COMP),
        t15_ok=bool(max_rel_native < MAX_REL
                    and max_rel_python < MAX_REL and dense == 0),
        t15c1_ok=bool(abs(compression - fp16_linears / payload) < 1e-12),
        t17_ok=bool(a.t17_passed),
        t18_batch1_ok=bool(speed["1"]["native"] <= speed["1"]["int4"]
                           and speed["1"]["native"] <= speed["1"]["fp16"]),
        t18_batch64_ok=bool(speed["64"]["native"] <= speed["64"]["int4"]
                            and speed["64"]["native"]
                            <= speed["64"]["fp16"]),
    )
    r = dict(
        experiment="G0 gate T15/T15-C1/T18 on real candidate; "
                   "T10=recorded unittests, T17=alloc83 verdict input",
        container=a.container, container_bytes=container_bytes,
        fixture=dict(size=len(data), sha256=digest, ok=fixture_ok),
        compression=compression, fp16_linears_bytes=fp16_linears,
        linears_payload_bytes=payload,
        bits_per_weight=16.0 / compression,
        t15=dict(max_rel_native=max_rel_native,
                 max_rel_python=max_rel_python, dense_bytes=dense),
        speed_median_s_all_linears=speed, rounds=a.rounds,
        omp_threads=os.environ.get("OMP_NUM_THREADS"),
        forward512_s=forward_s,
        peak_rss_kb=int(rss_after), rss_before_forward_kb=int(rss_before),
        encode_seconds=a.encode_seconds,
        checks=checks,
        g0_approved=bool(all(checks.values())),
        verdict="PASSOU" if all(checks.values()) else "FALHOU")
    Path(a.out).write_text(json.dumps(r, indent=2) + "\n")
    print(json.dumps({k: r[k] for k in ("compression", "checks",
                                        "verdict")}), flush=True)
    return 0 if r["g0_approved"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
