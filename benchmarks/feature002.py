"""Feature 002 benchmark: FP16 vs INT4 vs INT2 vs codebook direct compute.

Writes benchmarks/results/feature002.json and .md with measured numbers only.
Usage: python3 benchmarks/feature002.py [--size 4096] [--batch 64] [--trials 7] [--out-dir DIR] [--force-overwrite]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from hpsi import codec
from hpsi.reader import HpsiReader
from hpsi.writer import TensorInput, write_container


# --- shared benchmark CLI guards (audit B-08) ---------------------------
# Benchmark reports under benchmarks/results/ are recorded evidence.
# Every feature benchmark therefore: validates --size/--batch/--trials
# against sane bounds before allocating anything, refuses to overwrite
# an existing report (or follow a symlinked --out-dir/report) unless
# --force-overwrite is given explicitly, and writes reports atomically
# (temp file + rename, which also replaces a symlink instead of
# following it). Re-running an official benchmark into the default
# results dir is thus an explicit, deliberate overwrite.
MAX_SIZE = 8192
MAX_BATCH = 1024
MAX_TRIALS = 100


def _bounded_int(name: str, lo: int, hi: int):
    def parse(text: str) -> int:
        # Strict ASCII decimal (mirrors hpsi.cli._positive_int): int()
        # would also accept "+5", " 5 ", "5_0", "05" and non-ASCII digits.
        if not text.isascii() or not text.isdigit() or (len(text) > 1 and text[0] == "0"):
            raise argparse.ArgumentTypeError(
                f"--{name} must be a plain decimal integer, got {text!r}")
        value = int(text)
        if not lo <= value <= hi:
            raise argparse.ArgumentTypeError(
                f"--{name} must be between {lo} and {hi}, got {value}")
        return value
    return parse


def parse_benchmark_args(size_multiple: int):
    """Parse the CLI shared by all feature benchmarks (B-08)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=_bounded_int("size", size_multiple, MAX_SIZE),
                        default=4096,
                        help=f"matrix size, multiple of {size_multiple} "
                             f"(default 4096, max {MAX_SIZE})")
    parser.add_argument("--batch", type=_bounded_int("batch", 1, MAX_BATCH),
                        default=64, help=f"batch (default 64, max {MAX_BATCH})")
    parser.add_argument("--trials", type=_bounded_int("trials", 1, MAX_TRIALS),
                        default=7, help=f"timed trials (default 7, max {MAX_TRIALS})")
    parser.add_argument("--out-dir",
                        default=str(Path(__file__).parent / "results"))
    parser.add_argument("--force-overwrite", action="store_true",
                        help="allow replacing existing report files in "
                             "--out-dir (recorded evidence) and using a "
                             "symlinked --out-dir")
    args = parser.parse_args()
    if args.size % size_multiple:
        parser.error(f"--size must be a multiple of {size_multiple} "
                     f"for this benchmark, got {args.size}")
    return args


def prepare_out_dir(args, filenames: tuple[str, ...]) -> Path:
    """Validate/create --out-dir before any benchmark work runs."""
    out = Path(args.out_dir)
    if out.is_symlink() and not args.force_overwrite:
        raise SystemExit(
            f"error: --out-dir {out} is a symlink; refusing to write "
            "benchmark evidence through it (pass --force-overwrite "
            "if this is deliberate)")
    if out.exists() and not out.is_dir():
        raise SystemExit(f"error: --out-dir {out} exists and is not a directory")
    existing = [name for name in filenames
                if (out / name).exists() or (out / name).is_symlink()]
    if existing and not args.force_overwrite:
        raise SystemExit(
            f"error: {', '.join(existing)} already exist(s) in {out}; "
            "benchmark reports are recorded evidence and are not "
            "overwritten implicitly -- choose another --out-dir or "
            "pass --force-overwrite to replace them deliberately")
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_report_file(out: Path, name: str, text: str) -> None:
    """Atomically write one report file (temp + rename in same dir)."""
    fd, tmp_name = tempfile.mkstemp(dir=out, prefix=name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
        os.replace(tmp_name, out / name)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def timed(fn, trials: int) -> tuple[object, dict]:
    fn()  # warmup
    samples = []
    result = None
    for _ in range(trials):
        t0 = time.perf_counter()
        result = fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return result, {
        "median_ms": statistics.median(samples),
        "p95_ms": samples[min(len(samples) - 1, int(0.95 * len(samples)))],
        "min_ms": samples[0],
        "trials": trials,
    }


def store_and_reload(tmp: Path, name: str, tensors: list[TensorInput]) -> tuple[int, dict[str, bytes]]:
    path = tmp / f"{name}.hpsi"
    write_container(path, tensors)
    size = path.stat().st_size
    payloads: dict[str, bytes] = {}
    with HpsiReader.open(path) as reader:
        for tensor in reader.tensors:
            payloads[tensor.name] = b"".join(
                reader.read_tensor_block(tensor.name, i)
                for i in range(tensor.block_count)
            )
    return size, payloads


def main() -> int:
    args = parse_benchmark_args(size_multiple=128)
    out = prepare_out_dir(args, ("feature002.json", "feature002.md"))
    m = n = args.size

    w = codec.generate_matrix(m, n)
    splits = codec.input_splits(args.batch, n)
    x = splits["held_out"]
    results: dict[str, dict] = {}

    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)

        # FP16 reference
        t0 = time.perf_counter()
        w16 = w.astype(np.float16)
        encode_s = time.perf_counter() - t0
        size, payload = store_and_reload(tmp, "fp16", [
            TensorInput("weights", (m, n), "f16", w16.tobytes())])
        w16 = np.frombuffer(payload["weights"], dtype=np.float16).reshape(m, n)
        y_ref, lat = timed(lambda: codec.fp16_kernel(x, w16), args.trials)
        results["fp16"] = {"artifact_bytes": size, "encode_s": encode_s,
                           "latency": lat, "error_held_out": codec.error_metrics(y_ref, y_ref)}
        del w16

        # INT baselines
        for bits in (4, 2):
            t0 = time.perf_counter()
            rep = codec.quantize_int(w, bits)
            encode_s = time.perf_counter() - t0
            size, payload = store_and_reload(tmp, f"int{bits}", [
                TensorInput("packed", rep.packed.shape, "u8", rep.packed.tobytes()),
                TensorInput("scales", rep.scales.shape, "f16", rep.scales.tobytes()),
            ])
            rep = codec.IntRepresentation(
                bits,
                np.frombuffer(payload["packed"], dtype=np.uint8).reshape(rep.packed.shape),
                np.frombuffer(payload["scales"], dtype=np.float16).reshape(rep.scales.shape),
                (m, n))
            y, lat = timed(lambda: codec.int_kernel(x, rep), args.trials)
            results[f"int{bits}"] = {"artifact_bytes": size, "encode_s": encode_s,
                                     "latency": lat,
                                     "error_held_out": codec.error_metrics(y, y_ref)}
            del rep, y

        # Codebook direct compute
        t0 = time.perf_counter()
        codebook = codec.train_codebook(w)
        rep = codec.encode_codebook(w, codebook)
        encode_s = time.perf_counter() - t0
        del w  # kernel path must not need dense W
        size, payload = store_and_reload(tmp, "codebook", [
            TensorInput("codes", rep.codes.shape, "u8", rep.codes.tobytes()),
            TensorInput("codebook", rep.codebook.shape, "f16", rep.codebook.tobytes()),
        ])
        rep = codec.CodebookRepresentation(
            np.frombuffer(payload["codes"], dtype=np.uint8).reshape(rep.codes.shape),
            np.frombuffer(payload["codebook"], dtype=np.float16).reshape(rep.codebook.shape),
            (m, n))
        stats = codec.KernelStats()
        tracemalloc.start()
        y = codec.codebook_kernel(x, rep, stats)
        tracemalloc.stop()
        y, lat = timed(lambda: codec.codebook_kernel(x, rep), args.trials)
        results["codebook"] = {
            "artifact_bytes": size, "encode_s": encode_s, "latency": lat,
            "error_held_out": codec.error_metrics(y, y_ref),
            "dense_weight_bytes_materialized": stats.dense_weight_bytes_materialized,
            "max_decoded_slab_bytes": stats.max_decoded_slab_bytes,
            "peak_incremental_bytes": stats.peak_incremental_bytes,
            "groups_processed": stats.groups_processed,
        }

    for entry in results.values():
        entry["bits_per_weight"] = entry["artifact_bytes"] * 8 / (m * n)
        entry["size_ratio_vs_fp16"] = results["fp16"]["artifact_bytes"] / entry["artifact_bytes"]

    report = {
        "feature": "002-encoded-matrix-operator",
        "matrix": {"shape": [m, n], "distribution": "gaussian/sqrt(n)",
                   "seed": codec.SEED_MATRIX},
        "splits": {"batch": args.batch,
                   "seeds": {"calibration": codec.SEED_CALIBRATION,
                             "validation": codec.SEED_VALIDATION,
                             "held_out": codec.SEED_HELD_OUT}},
        "codec_params": {"int_group": codec.INT_GROUP,
                         "codebook_dim": codec.CODEBOOK_DIM,
                         "codebook_k": codec.CODEBOOK_K,
                         "codebook_seed": codec.SEED_CODEBOOK},
        "environment": {"python": platform.python_version(),
                        "numpy": np.__version__,
                        "platform": platform.platform(),
                        "cpu_count": os.cpu_count()},
        "results": results,
        "notes": [
            "Synthetic Gaussian weights; no real-model quality claim.",
            "Artifact bytes are actual .hpsi container file sizes.",
            "Latency warm-cache, same process; compare within this run only.",
            "Codebook kernel decodes one m x 8 slab per group; no dense W.",
        ],
    }
    write_report_file(out, "feature002.json",
                      json.dumps(report, indent=2) + "\n")

    lines = [
        "# Feature 002 benchmark results", "",
        f"Matrix {m}x{n} Gaussian/sqrt(n), seed {codec.SEED_MATRIX}; "
        f"batch {args.batch}; held-out seed {codec.SEED_HELD_OUT}; "
        f"Python {report['environment']['python']}, NumPy {np.__version__}, "
        f"{report['environment']['platform']}, CPUs {os.cpu_count()}.", "",
        "| Representation | Artifact bytes | Bits/weight | vs FP16 size | "
        "Median ms | p95 ms | Held-out rel L2 | Cosine | Encode s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, e in results.items():
        lines.append(
            f"| {name} | {e['artifact_bytes']} | {e['bits_per_weight']:.3f} | "
            f"{e['size_ratio_vs_fp16']:.2f}x | {e['latency']['median_ms']:.2f} | "
            f"{e['latency']['p95_ms']:.2f} | {e['error_held_out']['relative_l2']:.4f} | "
            f"{e['error_held_out']['cosine']:.5f} | {e['encode_s']:.2f} |")
    cb = results["codebook"]
    lines += ["",
              f"Codebook kernel: dense W materialized "
              f"{cb['dense_weight_bytes_materialized']} bytes; max decoded slab "
              f"{cb['max_decoded_slab_bytes']} bytes; peak incremental allocation "
              f"{cb['peak_incremental_bytes']} bytes (tracemalloc).",
              "", "Synthetic weights only; no speedup/compression claim beyond "
              "these measured numbers."]
    write_report_file(out, "feature002.md", "\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
