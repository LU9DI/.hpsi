"""Feature 024 benchmark: real-tensor evaluation on the canonical
D-15 G0 fixture.

The canonical fixture was identified from the repository's own
historical records (D-15BE on branch feat/hpsi-v0.2-p0-4-smollm2-t0,
and the pinned workflow on audit/d15av-mobile-g0-cloud): the
``model.safetensors`` of EleutherAI/pythia-70m-deduped at a pinned
revision, 166,029,852 bytes, SHA-256 3da38833... (Apache-2.0).
This script downloads it (or takes --model-file), verifies size and
SHA-256 before any use, extracts one real weight tensor
(gpt_neox.layers.3.mlp.dense_4h_to_h.weight, F16 512x2048) and
measures the main-branch codec at the same rate as the INT
baselines: additive 2 stages = 2 bits/weight vs INT2, additive
4 stages = 4 bits/weight vs INT4, artifact bytes included.

Honest scope: weights are real, held-out activations are synthetic
Gaussian (no real-activation calibration), one tensor of a small
model, shared-VM latency is order-of-magnitude. The encoder holds a
dense fp32 copy offline; the HPSI lookup kernel must not
materialize the dense tensor (KernelStats + tracemalloc, asserted).
This does not approve D-15 G0 and measures no model quality
(no perplexity/logits).

Usage: python3 benchmarks/feature024.py [--model-file PATH]
       [--batch 64] [--trials 7] [--out-dir DIR] [--force-overwrite]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import struct
import sys
import tempfile
import time
import tracemalloc
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from feature002 import prepare_out_dir, store_and_reload, timed, write_report_file
from hpsi import codec
from hpsi.writer import TensorInput

MODEL_REPO = "EleutherAI/pythia-70m-deduped"
MODEL_REVISION = "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"
MODEL_URL = (f"https://huggingface.co/{MODEL_REPO}/resolve/"
             f"{MODEL_REVISION}/model.safetensors")
MODEL_LICENSE = "apache-2.0"
EXPECTED_SIZE = 166_029_852
EXPECTED_SHA256 = ("3da388330e4549156d76b58d6d268c63cd005e"
                   "9336b4f4d2d378421e7b7a33fd")
TENSOR_NAME = "gpt_neox.layers.3.mlp.dense_4h_to_h.weight"
TENSOR_SHAPE = (512, 2048)
MAX_HEADER_BYTES = 16 * 1024 * 1024
SAMPLE_SIZE = 32768
ITERATIONS = 10
BEAM_WIDTH = 8


class FixtureError(ValueError):
    """Fixture identity or safetensors structure is not as pinned."""


def verify_fixture_bytes(data: bytes) -> None:
    if len(data) != EXPECTED_SIZE:
        raise FixtureError(
            f"fixture size {len(data)} != expected {EXPECTED_SIZE}")
    digest = hashlib.sha256(data).hexdigest()
    if digest != EXPECTED_SHA256:
        raise FixtureError(
            f"fixture sha256 {digest} != expected {EXPECTED_SHA256}")


def parse_safetensors_header(data: bytes) -> tuple[dict, int]:
    """Bounded header parse; returns (header, payload_start)."""
    if len(data) < 8:
        raise FixtureError("file shorter than safetensors header length")
    (header_len,) = struct.unpack("<Q", data[:8])
    if header_len < 2 or header_len > MAX_HEADER_BYTES:
        raise FixtureError(f"header length {header_len} out of bounds")
    if 8 + header_len > len(data):
        raise FixtureError("header extends past end of file")
    try:
        header = json.loads(data[8:8 + header_len])
    except (ValueError, UnicodeDecodeError) as exc:
        raise FixtureError(f"header is not valid JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise FixtureError("header must be a JSON object")
    return header, 8 + header_len


def extract_tensor(data: bytes, name: str = TENSOR_NAME,
                   shape: tuple[int, int] = TENSOR_SHAPE) -> np.ndarray:
    """Extract one F16 tensor with exact dtype/shape/offset checks."""
    header, payload_start = parse_safetensors_header(data)
    entry = header.get(name)
    if not isinstance(entry, dict):
        raise FixtureError(f"tensor {name!r} not in header")
    if entry.get("dtype") != "F16":
        raise FixtureError(f"tensor dtype {entry.get('dtype')!r} != 'F16'")
    if list(entry.get("shape", [])) != list(shape):
        raise FixtureError(
            f"tensor shape {entry.get('shape')} != {list(shape)}")
    offsets = entry.get("data_offsets")
    if (not isinstance(offsets, list) or len(offsets) != 2
            or not all(isinstance(o, int) for o in offsets)):
        raise FixtureError("tensor data_offsets malformed")
    start, end = offsets
    expected = shape[0] * shape[1] * 2
    if start < 0 or end - start != expected:
        raise FixtureError(
            f"tensor byte range {end - start} != expected {expected}")
    if payload_start + end > len(data):
        raise FixtureError("tensor extends past end of file")
    raw = data[payload_start + start:payload_start + end]
    return np.frombuffer(raw, dtype="<f2").reshape(shape).copy()


def additive_weight_mse(w: np.ndarray,
                        rep: codec.AdditiveRepresentation) -> float:
    """Weight MSE decoded in row blocks (never a full dense decode)."""
    m, n = rep.shape
    total = 0.0
    for s in range(0, m, 128):
        rows = min(128, m - s)
        dec = np.zeros((rows, n // rep.dim, rep.dim), dtype=np.float32)
        for stage in range(rep.stages):
            dec += rep.codebooks[stage].astype(np.float32)[
                rep.codes[stage, s:s + rows]]
        total += float(((dec.reshape(rows, n) - w[s:s + rows]) ** 2).sum())
    return total / w.size


def int_weight_mse(w: np.ndarray, rep: codec.IntRepresentation) -> float:
    """Weight MSE by chunked dequantization of the packed INT rep."""
    m, n = rep.shape
    qmax = 2 ** (rep.bits - 1)
    per_byte = 8 // rep.bits
    total = 0.0
    for s in range(0, m, 128):
        rows = min(128, m - s)
        packed = rep.packed[s:s + rows]
        u = np.empty((rows, n), dtype=np.uint8)
        for i in range(per_byte):
            u[:, i::per_byte] = (packed >> (i * rep.bits)) & (
                (1 << rep.bits) - 1)
        q = u.astype(np.float32) - qmax
        scales = np.repeat(
            rep.scales[s:s + rows].astype(np.float32), rep.group, axis=1)
        total += float(((q * scales - w[s:s + rows]) ** 2).sum())
    return total / w.size


def _variant(tmp: Path, name: str, tensors: list[TensorInput],
             w: np.ndarray, encode_s: float, weight_mse: float,
             kernel, x: np.ndarray, y_ref: np.ndarray,
             trials: int) -> dict:
    size, _ = store_and_reload(tmp, name, tensors)
    stats = codec.KernelStats()
    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        y = kernel(x, stats)
        _, peak = tracemalloc.get_traced_memory()
        peak_incremental = max(0, peak - baseline)
    finally:
        tracemalloc.stop()
    if stats.dense_weight_bytes_materialized:
        raise FixtureError(f"{name}: dense tensor materialized on kernel path")
    _, latency = timed(lambda: kernel(x, None), trials)
    return {
        "encode_s": encode_s,
        "artifact_bytes": size,
        "bits_per_weight": size * 8 / w.size,
        "compression_vs_f16": (w.size * 2) / size,
        "weight_mse": weight_mse,
        "error_held_out": codec.error_metrics(y, y_ref),
        "latency": latency,
        "kernel_stats": {
            "dense_weight_bytes_materialized":
                stats.dense_weight_bytes_materialized,
            "max_lookup_table_bytes": stats.max_lookup_table_bytes,
            "max_decoded_slab_bytes": stats.max_decoded_slab_bytes,
            # Measured here for every variant (the additive kernel
            # also fills stats.peak_incremental_bytes itself).
            "peak_incremental_bytes": peak_incremental,
            "groups_processed": stats.groups_processed,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-file", default=None,
                        help="local canonical fixture (verified before use); "
                             "default: download the pinned file")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--out-dir",
                        default=str(Path(__file__).parent / "results"))
    parser.add_argument("--force-overwrite", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.batch <= 1024 or not 1 <= args.trials <= 100:
        parser.error("--batch must be 1..1024 and --trials 1..100")
    out = prepare_out_dir(args, ("feature024.json", "feature024.md"))

    if args.model_file:
        data = Path(args.model_file).read_bytes()
        source = f"local file {args.model_file}"
    else:
        with urllib.request.urlopen(MODEL_URL) as resp:
            data = resp.read()
        source = MODEL_URL
    verify_fixture_bytes(data)
    header, _ = parse_safetensors_header(data)
    tensor_count = len([k for k in header if k != "__metadata__"])
    w16 = extract_tensor(data)
    tensor_sha = hashlib.sha256(w16.tobytes()).hexdigest()
    del data
    w = w16.astype(np.float32)
    x = codec.input_splits(args.batch, w.shape[1])["held_out"]
    y_ref = x @ w.T

    variants: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        variants["fp16"] = _variant(
            tmp, "fp16",
            [TensorInput("w", w16.shape, "f16", w16.tobytes())],
            w, 0.0, 0.0,
            lambda xx, st: codec.fp16_kernel(xx, w16),
            x, y_ref, args.trials)
        for bits in (2, 4):
            t0 = time.perf_counter()
            rep = codec.quantize_int(w, bits)
            encode_s = time.perf_counter() - t0
            variants[f"int{bits}"] = _variant(
                tmp, f"int{bits}",
                [TensorInput("packed", rep.packed.shape, "u8",
                             rep.packed.tobytes()),
                 TensorInput("scales", rep.scales.shape, "f16",
                             rep.scales.tobytes())],
                w, encode_s, int_weight_mse(w, rep),
                lambda xx, st, r=rep: codec.int_kernel(xx, r),
                x, y_ref, args.trials)
        for stages in (2, 4):
            t0 = time.perf_counter()
            codebooks = codec.train_additive_codebooks(
                w, stages=stages, sample_size=SAMPLE_SIZE,
                iterations=ITERATIONS, init="kmeans++")
            rep = codec.encode_additive_beam(
                w, codebooks, beam_width=BEAM_WIDTH)
            encode_s = time.perf_counter() - t0
            entry = _variant(
                tmp, f"additive{stages}",
                [TensorInput("codes", rep.codes.shape, "u8",
                             rep.codes.tobytes()),
                 TensorInput("codebooks", rep.codebooks.shape, "f16",
                              rep.codebooks.tobytes())],
                w, encode_s, additive_weight_mse(w, rep),
                lambda xx, st, r=rep: codec.additive_lookup_kernel(
                    xx, r, stats=st),
                x, y_ref, args.trials)
            entry["code_usage"] = codec.code_usage_stats(rep)
            variants[f"additive{stages}"] = entry

    report = {
        "feature": "024 real-tensor evaluation on canonical D-15 G0 fixture",
        "fixture": {
            "repo": MODEL_REPO, "revision": MODEL_REVISION,
            "url": MODEL_URL, "license": MODEL_LICENSE,
            "source": source, "size_bytes": EXPECTED_SIZE,
            "sha256": EXPECTED_SHA256, "identity_verified": True,
            "tensor_count": tensor_count,
            "tensor": TENSOR_NAME, "tensor_shape": list(TENSOR_SHAPE),
            "tensor_dtype": "F16", "tensor_sha256": tensor_sha,
        },
        "batch": args.batch, "trials": args.trials,
        "config": {
            "train_sample_size": SAMPLE_SIZE, "train_iterations": ITERATIONS,
            "beam_width": BEAM_WIDTH, "init": "kmeans++",
            "pipeline": "greedy train + beam encode (no pair refinement, "
                        "no multi-restart)",
            "dim": codec.ADDITIVE_DIM, "k": codec.CODEBOOK_K,
            "int_group": codec.INT_GROUP,
        },
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "disclosure": (
            "Real weights from the canonical D-15 G0 fixture "
            "(identity verified by size + SHA-256 before use); "
            "held-out activations are synthetic Gaussian, not real "
            "activations, and nothing was fitted on them. One tensor "
            "of a small model: no model-quality (perplexity/logits) "
            "claim and no inference-speedup claim; latency is a "
            "shared-VM order of magnitude. The encoder holds a dense "
            "fp32 copy offline; the additive lookup kernel "
            "materializes no dense tensor (stats recorded, asserted). "
            "Codes transpose is paid at representation construction, "
            "outside kernel timing. This does not approve D-15 G0."
        ),
        "variants": variants,
    }
    write_report_file(out, "feature024.json",
                      json.dumps(report, indent=2, sort_keys=True) + "\n")
    lines = [
        "# Feature 024 — real-tensor evaluation (canonical D-15 G0 fixture)",
        "",
        f"Fixture: `{MODEL_REPO}` @ `{MODEL_REVISION}`, "
        f"{EXPECTED_SIZE} bytes, SHA-256 `{EXPECTED_SHA256}` "
        f"(verified before use; {tensor_count} tensors). "
        f"Tensor: `{TENSOR_NAME}` F16 {TENSOR_SHAPE[0]}x{TENSOR_SHAPE[1]}, "
        f"batch {args.batch}, beam {BEAM_WIDTH}, greedy train + beam encode, "
        f"train sample {SAMPLE_SIZE} x {ITERATIONS} iterations, k-means++ init.",
        "",
        report["disclosure"],
        "",
        "| Variant | Encode s | Artifact B | Bits/weight | vs F16 | "
        "Weight MSE | Held-out rel. L2 | Cosine | Latency median ms | "
        "Kernel peak incr. B | Dense materialized B |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, v in variants.items():
        lines.append(
            f"| {name} | {v['encode_s']:.2f} | {v['artifact_bytes']} | "
            f"{v['bits_per_weight']:.3f} | {v['compression_vs_f16']:.2f}x | "
            f"{v['weight_mse']:.4e} | "
            f"{v['error_held_out']['relative_l2']:.5f} | "
            f"{v['error_held_out']['cosine']:.5f} | "
            f"{v['latency']['median_ms']:.2f} | "
            f"{v['kernel_stats']['peak_incremental_bytes']} | "
            f"{v['kernel_stats']['dense_weight_bytes_materialized']} |")
    write_report_file(out, "feature024.md", "\n".join(lines) + "\n")
    print(f"wrote {out / 'feature024.json'} and {out / 'feature024.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
