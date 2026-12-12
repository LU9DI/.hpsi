"""Feature 039 benchmark: joint code entropy on the real tensor.

Closes the item Feature 026 left open ("valor em tensor real segue
nao medido"): adjacent-stage joint entropy (026) was synthetic-only
(1024x1024 Gaussian). Here the same diagnostic runs on the codes of
the canonical D-15 G0 fixture tensor encoded with the exact Feature
024 protocol (train sample 32768 x 10 iterations, k-means++ init,
beam-8 encode), 2 and 4 stages, so marginals are comparable with
the Feature 024 report. Plug-in MI bias is checked with the
Miller-Madow correction (codec) and a deterministic shuffle
baseline (permuted next-stage codes: same marginals, no pairing),
as in 026. The credible joint gain is plug-in MI minus shuffle MI.

Diagnostic only: no format, rate or kernel change; entropy coding
would still need its own spec (context model, random access,
overhead). One tensor of a small model; D-15 G0 remains not
approved and no model-quality claim is made.

Usage: python3 benchmarks/feature039.py [--model-file PATH]
       [--out-dir DIR] [--force-overwrite]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from feature002 import prepare_out_dir, write_report_file
from feature024 import (
    BEAM_WIDTH,
    EXPECTED_SHA256,
    EXPECTED_SIZE,
    ITERATIONS,
    MODEL_LICENSE,
    MODEL_REPO,
    MODEL_REVISION,
    MODEL_URL,
    SAMPLE_SIZE,
    TENSOR_NAME,
    TENSOR_SHAPE,
    additive_weight_mse,
    extract_tensor,
    parse_safetensors_header,
    verify_fixture_bytes,
)
from feature026 import _plugin_mi
from hpsi import codec

SEED = 7


def joint_entry(rep) -> dict:
    """Joint stats + shuffle baseline + credible (excess) gain."""
    joint = codec.joint_code_usage_stats(rep)
    k = int(rep.codebooks.shape[1])
    rng = np.random.default_rng(SEED)
    excess = 0.0
    for pair in joint["pairs"]:
        s = pair["stages"][0]
        a = rep.codes[s].ravel().astype(np.int64)
        b = rep.codes[s + 1].ravel().astype(np.int64)
        shuffle = _plugin_mi(a, rng.permutation(b), k)
        pair["shuffle_mi_bits_per_code"] = shuffle
        pair["excess_mi_bits_per_code"] = (
            pair["mutual_information_bits_per_code"] - shuffle)
        excess += pair["excess_mi_bits_per_code"]
    joint["excess_joint_gain_bits_per_weight"] = excess / rep.dim
    return joint


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-file", default=None,
                        help="local canonical fixture (verified before "
                             "use); default: download the pinned file")
    parser.add_argument("--out-dir",
                        default=str(Path(__file__).parent / "results"))
    parser.add_argument("--force-overwrite", action="store_true")
    args = parser.parse_args()
    out = prepare_out_dir(args, ("feature039.json", "feature039.md"))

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

    variants: dict[str, dict] = {}
    for stages in (2, 4):
        t0 = time.perf_counter()
        codebooks = codec.train_additive_codebooks(
            w, stages=stages, sample_size=SAMPLE_SIZE,
            iterations=ITERATIONS, init="kmeans++")
        rep = codec.encode_additive_beam(
            w, codebooks, beam_width=BEAM_WIDTH)
        variants[f"additive{stages}"] = {
            "encode_s": time.perf_counter() - t0,
            "weight_mse": additive_weight_mse(w, rep),
            "codes_per_stage": int(rep.codes[0].size),
            "code_usage": codec.code_usage_stats(rep),
            "joint_code_usage": joint_entry(rep),
        }

    report = {
        "feature": "039 joint code entropy on canonical fixture tensor",
        "fixture": {
            "repo": MODEL_REPO, "revision": MODEL_REVISION,
            "url": MODEL_URL, "license": MODEL_LICENSE,
            "source": source, "size_bytes": EXPECTED_SIZE,
            "sha256": EXPECTED_SHA256, "identity_verified": True,
            "tensor_count": tensor_count,
            "tensor": TENSOR_NAME, "tensor_shape": list(TENSOR_SHAPE),
            "tensor_dtype": "F16", "tensor_sha256": tensor_sha,
        },
        "protocol": {
            "train_sample": SAMPLE_SIZE, "iterations": ITERATIONS,
            "init": "kmeans++", "beam_width": BEAM_WIDTH,
            "shuffle_seed": SEED,
            "note": "same encode protocol as Feature 024",
        },
        "platform": platform.platform(),
        "variants": variants,
        "g0_approved": False,
    }
    lines = [
        "# Feature 039 — joint code entropy on the real tensor",
        "",
        f"Fixture: `{MODEL_REPO}` @ `{MODEL_REVISION}`, "
        f"{EXPECTED_SIZE} bytes, SHA-256 `{EXPECTED_SHA256}` "
        f"(verified before use; {tensor_count} tensors). Tensor: "
        f"`{TENSOR_NAME}` F16 {TENSOR_SHAPE[0]}x{TENSOR_SHAPE[1]}, "
        f"encode protocol identical to Feature 024 (sample "
        f"{SAMPLE_SIZE} x {ITERATIONS} iterations, k-means++, "
        f"beam {BEAM_WIDTH}).",
        "",
        "Adjacent-stage joint entropy (Feature 026, synthetic-only) "
        "measured on real-tensor codes. Plug-in MI is biased upward "
        "in the sparse K^2 regime; the shuffle baseline (same "
        "marginals, no pairing) estimates that bias, and the "
        "credible joint gain is the excess over shuffle. Diagnostic "
        "only: no format/rate/kernel change, entropy-model and "
        "random-access overhead ignored, one tensor of a small "
        "model, no model-quality claim. D-15 G0 remains not "
        "approved.",
        "",
        "| Variant | Encode s | Weight MSE | Fixed bpw | Marginal "
        "floor bpw | Chain floor bpw | Plug-in gain bpw | Excess "
        "(vs shuffle) gain bpw |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, v in variants.items():
        cu, j = v["code_usage"], v["joint_code_usage"]
        lines.append(
            f"| {name} | {v['encode_s']:.2f} | {v['weight_mse']:.4e} "
            f"| {cu['fixed_bits_per_weight']:.4f} "
            f"| {j['independent_floor_bits_per_weight']:.4f} "
            f"| {j['chain_floor_bits_per_weight']:.4f} "
            f"| {j['joint_gain_bits_per_weight']:.4f} "
            f"| {j['excess_joint_gain_bits_per_weight']:.4f} |")
    lines += ["", "Per-pair MI (bits/code): plug-in / Miller-Madow "
              "/ shuffle / excess.", ""]
    for name, v in variants.items():
        for p in v["joint_code_usage"]["pairs"]:
            lines.append(
                f"- {name} stages {p['stages']}: "
                f"{p['mutual_information_bits_per_code']:.4f} / "
                f"{p['mutual_information_mm_bits_per_code']:.4f} / "
                f"{p['shuffle_mi_bits_per_code']:.4f} / "
                f"{p['excess_mi_bits_per_code']:.4f} "
                f"(joint bins used {p['joint_bins_used']}/"
                f"{p['joint_bins_total']}, n={p['samples']})")
    lines.append("")
    write_report_file(out, "feature039.json",
                      json.dumps(report, indent=2) + "\n")
    write_report_file(out, "feature039.md", "\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
