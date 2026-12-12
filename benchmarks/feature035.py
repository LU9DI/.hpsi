"""Feature 035 benchmark: native (C) batch=1 additive lookup kernel.

Research only (benchmarks/): the production kernel stays
hpsi.codec.additive_lookup_kernel. This compiles
benchmarks/native_batch1_kernel.c with the system cc into a temp
dir and measures it, via ctypes, against the NumPy lookup kernel
and FP16/INT baselines at batch=1 (token-by-token decode shape),
same representation/rate, synthetic random codes/centers (kernel
timing only -- no quality claim; error is vs the NumPy reference
on the identical representation). D-15 G0 stays NOT approved:
this is one tensor shape family on a shared VM, no model quality,
no full inference.

Usage: python3 benchmarks/feature035.py [--trials 15]
       [--out-dir DIR] [--force-overwrite]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from feature002 import prepare_out_dir, write_report_file
from hpsi import codec

ROOT = Path(__file__).resolve().parent.parent
C_SOURCE = ROOT / "benchmarks" / "native_batch1_kernel.c"
SHAPES = [(512, 2048, 2), (512, 2048, 4), (2048, 512, 4),
          (4096, 4096, 4)]


def build_native(build_dir: Path) -> tuple[ctypes.CDLL, list[str]]:
    """Compile the C kernel; -march=native disclosed, -O3 fallback."""
    cc = shutil.which("cc")
    if cc is None:
        raise RuntimeError("no C compiler (cc) available")
    out = build_dir / "native_batch1_kernel.so"
    for flags in (["-O3", "-march=native"], ["-O3"]):
        cmd = [cc, *flags, "-shared", "-fPIC", "-o", str(out),
               str(C_SOURCE)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            lib = ctypes.CDLL(str(out))
            fn = lib.hpsi_additive_lookup_batch1
            fn.restype = ctypes.c_int
            fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5
            return lib, flags
    raise RuntimeError(f"cc failed: {proc.stderr.strip()}")


def native_batch1(lib: ctypes.CDLL, rep: codec.AdditiveRepresentation,
                  x: np.ndarray) -> np.ndarray:
    """Batch=1 additive lookup via the C kernel; validates inputs."""
    m, n = rep.shape
    if x.shape != (1, n) or x.dtype != np.float32:
        raise ValueError(f"x must be float32 (1, {n}), got {x.shape} {x.dtype}")
    if not np.isfinite(x).all():
        raise ValueError("x must be finite")
    k = int(rep.codebooks.shape[1])
    if k > 256 or rep.dim > 32:
        raise ValueError(f"native kernel limits: K<=256, dim<=32 (K={k}, dim={rep.dim})")
    codes_t = np.ascontiguousarray(rep.codes.transpose(0, 2, 1))
    centers = np.ascontiguousarray(rep.codebooks)
    x_c = np.ascontiguousarray(x)
    y = np.empty(m, dtype=np.float32)
    rc = lib.hpsi_additive_lookup_batch1(
        codes_t.ctypes.data, centers.ctypes.data, x_c.ctypes.data,
        y.ctypes.data, m, n // rep.dim, rep.stages, k, rep.dim)
    if rc != 0:
        raise RuntimeError(f"native kernel returned {rc}")
    return y


def _median_ms(fn, trials: int):
    fn()
    times = []
    result = None
    for _ in range(trials):
        start = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - start) * 1e3)
    return float(np.median(times)), result


def run(trials: int) -> dict:
    rng = np.random.default_rng(7)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        lib, flags = build_native(Path(tmp))
        for m, n, stages in SHAPES:
            codes = rng.integers(0, 256, (stages, m, n // 8),
                                 dtype=np.uint8)
            codebooks = (rng.standard_normal((stages, 256, 8))
                         * 0.05).astype(np.float16)
            rep = codec.AdditiveRepresentation(
                codes=codes, codebooks=codebooks, shape=(m, n), dim=8)
            x = (rng.standard_normal((1, n)) * 0.1).astype(np.float32)
            numpy_ms, ref = _median_ms(
                lambda: codec.additive_lookup_kernel(x, rep), trials)
            native_ms, got = _median_ms(
                lambda: native_batch1(lib, rep, x), trials)
            dense16 = codec.decode_additive_reference(rep).astype(np.float16)
            fp16_ms, _ = _median_ms(
                lambda: codec.fp16_kernel(x, dense16), trials)
            int_rep = codec.quantize_int(
                codec.decode_additive_reference(rep), bits=stages)
            int_ms, _ = _median_ms(
                lambda: codec.int_kernel(x, int_rep), trials)
            rows.append({
                "shape": [m, n], "stages": stages,
                "bits_per_weight": float(stages),
                "numpy_lookup_ms": numpy_ms,
                "native_ms": native_ms,
                "speedup_vs_numpy": numpy_ms / native_ms,
                "fp16_dense_ms": fp16_ms,
                "int_ms": int_ms,
                "max_abs_err_vs_numpy": float(np.abs(got - ref[0]).max()),
                "native_extra_bytes": 256 * 4 + 256 * 8 * 4 + m * 4,
                "dense_f16_bytes": m * n * 2,
            })
    return {"feature": "035-native-batch1-lookup",
            "compiler_flags": flags, "platform": platform.platform(),
            "machine": platform.machine(), "trials": trials,
            "batch": 1, "rows": rows,
            "note": "synthetic codes/centers; kernel timing only; "
                    "shared VM; D-15 G0 not approved"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--out-dir", type=Path,
                        default=ROOT / "benchmarks" / "results")
    parser.add_argument("--force-overwrite", action="store_true")
    args = parser.parse_args()
    report = run(args.trials)
    prepare_out_dir(args, ("feature035.json", "feature035.md"))
    write_report_file(args.out_dir, "feature035.json",
                      json.dumps(report, indent=2) + "\n")
    lines = ["# Feature 035 — native batch=1 additive lookup (research)",
             "",
             f"Flags: `{' '.join(report['compiler_flags'])}`; "
             f"trials={report['trials']} (median); batch=1; synthetic "
             "codes/centers, kernel timing only, shared VM. "
             "D-15 G0 segue NÃO aprovado.",
             "",
             "| Shape | Stages | NumPy lookup | Native C | Speedup | "
             "FP16 denso | INT | max err vs NumPy |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in report["rows"]:
        lines.append(
            f"| {r['shape'][0]}x{r['shape'][1]} | {r['stages']} | "
            f"{r['numpy_lookup_ms']:.3f} ms | {r['native_ms']:.3f} ms | "
            f"{r['speedup_vs_numpy']:.2f}x | {r['fp16_dense_ms']:.3f} ms | "
            f"{r['int_ms']:.3f} ms | {r['max_abs_err_vs_numpy']:.2e} |")
    lines += ["",
              "Baselines FP16/INT são os kernels de produção como estão (FP16 converte o denso p/ fp32 a cada chamada; INT desquantiza em blocos) — comparação principal é Native vs NumPy lookup na mesma representação. Memória extra nativa além de entradas/saída: tabela "
              "K floats + 1 estágio de centros fp32 (independente de "
              "m*n; denso nunca materializado). OpenMP medido mais "
              "lento nesta VM e descartado. Sem claim de qualidade "
              "de modelo nem de inferência completa."]
    write_report_file(args.out_dir, "feature035.md",
                      "\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
