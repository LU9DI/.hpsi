"""Whole-model paired objective test for G9 evidence (CI, no cost).

Pre-registered 2026-12-17 (docs/decisions/
2026-12-17-whole-model-g9-ci-preregistration.md) BEFORE measurement.
Baseline (canonical Pythia-70m-deduped fixture, size+SHA-256 verified
by feature027.load_weights) vs compressed (experimental_pipeline
encode -> .hpsi container -> load_encoded -> kernel inference), same
512 eval tokens, fixed seed, pinned thread env, each side in its own
subprocess so RSS/CPU/latency are not contaminated by the other side
or by encoding. Emits one JSON with metrics + SHA-256 hashes
(fixture, container, eval ids, sampled logits, canonical metrics).

Gates reuse the already-published experimental_pipeline thresholds
(PPL degradation <=5%, linears compression >=1.9x, dense=0); RSS,
latency, CPU and numeric diffs are reported, not gated, except a
2 GiB peak-RSS window per subprocess (CI RAM window). Passing is
evidence for a Lucas decision only: G9 stays NOT_APPROVED and
FINAL_GO BLOCKED; this script never approves GO.
"""
from __future__ import annotations
import argparse, hashlib, json, os, resource, statistics, subprocess
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi import experimental_pipeline as _pipe
from hpsi.experimental_pipeline import (
    encode_model, linear_names, load_encoded, write_encoded)

SEED = 20261217
MAX_PPL_DEGRADATION, MIN_COMPRESSION = 0.05, 1.9
MAX_PEAK_RSS_BYTES = 2 * 1024**3
SAMPLE_ROWS = (0, 127, 255, 383, 511)
REPEATS = 3

# Stage timing (Gemini request 2026-12-17): where does compressed time
# go -- rANS decode (load) vs kernel lookup/matmul (forward) vs other?
# Wrappers only accumulate perf_counter deltas; numerics untouched.
# Sub-timers inside other (2026-12-17, other was 1331 ms vs kernel
# 979 ms): gelu/ln/rotary/embed/cast accumulated by the pipeline's
# optional profile dict; other_unattributed is the residual of other
# after those. attn (attention core) + raw_matmul (residual fp16
# QKV dense matmul, invisible to the kernel timer) added
# 2026-12-17 after the post-GELU rerun left 463 of 546 ms of other
# unattributed; residual after them is biases/residual adds/setup.
_STAGE = dict(rans_decode_s=0.0, kernel_s=0.0,
              rans_decode_calls=0, kernel_calls=0)
SUB_BUCKETS = ("gelu", "ln", "rotary", "embed", "cast",
               "attn", "raw_matmul")
_PROFILE = {}


def _timed(bucket, fn):
    def wrap(*args, **kwargs):
        t = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            _STAGE[bucket + "_s"] += time.perf_counter() - t
            _STAGE[bucket + "_calls"] += 1
    return wrap


def install_stage_timers():
    """Wrap rANS decode + kernel entry points (idempotent)."""
    if getattr(install_stage_timers, "_done", False):
        return
    install_stage_timers._done = True
    _pipe.entropy.decode_codes = _timed(
        "rans_decode", _pipe.entropy.decode_codes)
    _pipe.entropy.decode_fp16_split = _timed(
        "rans_decode", _pipe.entropy.decode_fp16_split)
    _pipe.codec.scaled_additive_kernel = _timed(
        "kernel", _pipe.codec.scaled_additive_kernel)
    _pipe.codec.int_kernel = _timed("kernel", _pipe.codec.int_kernel)


def stage_summary(latency_s_runs, kernel_s_runs, sub_s_runs=None):
    """Pure: median forward split kernel vs other (ms). Other is the
    residual (attention, norms, residual fp16 matmuls, head/embed
    passthrough), clamped >= 0 against timer noise. With
    ``sub_s_runs`` (bucket -> per-run seconds), other is further
    split into gelu/ln/rotary/embed/cast medians plus
    other_unattributed (residual of other, clamped >= 0)."""
    lat = float(statistics.median(latency_s_runs)) * 1e3
    kern = float(statistics.median(kernel_s_runs)) * 1e3
    out = dict(kernel_lookup_matmul_ms_median=kern,
               other_ms_median=max(0.0, lat - kern),
               forward_ms_median=lat)
    if sub_s_runs is not None:
        sub_total = 0.0
        for bucket in SUB_BUCKETS:
            ms = float(statistics.median(sub_s_runs[bucket])) * 1e3
            out[bucket + "_ms_median"] = ms
            sub_total += ms
        out["other_unattributed_ms_median"] = max(
            0.0, out["other_ms_median"] - sub_total)
    return out


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rss():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    vm = None
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                vm = int(line.split()[1]) * 1024
    except OSError:
        pass
    return int(peak), vm


def _cpu():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def _nll_per_token(logits, ids):
    lp = logits[:-1] - logits[:-1].max(-1, keepdims=True)
    lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
    return -lp[np.arange(len(ids) - 1), ids[1:]]


def _measure(forward, ids, work, tag, profile=None):
    """Median latency/CPU over REPEATS forwards; save diff artifacts.
    ``profile`` (compressed only) is the pipeline sub-timer dict;
    per-run deltas feed the stage_ms sub-medians."""
    np.random.seed(SEED)
    lat, cpu, kern = [], [], []
    sub = {bucket: [] for bucket in SUB_BUCKETS} if profile is not None else None
    logits = None
    for _ in range(REPEATS):
        c0, t0 = _cpu(), time.perf_counter()
        k0 = _STAGE["kernel_s"]
        s0 = ({b: profile.get(b + "_s", 0.0) for b in SUB_BUCKETS}
              if profile is not None else None)
        logits = forward(ids)
        lat.append(time.perf_counter() - t0)
        cpu.append(_cpu() - c0)
        kern.append(_STAGE["kernel_s"] - k0)
        if profile is not None:
            for bucket in SUB_BUCKETS:
                sub[bucket].append(profile.get(bucket + "_s", 0.0) - s0[bucket])
    if not np.isfinite(logits).all():
        raise ValueError("non-finite logits")
    nll_tok = _nll_per_token(logits, ids)
    nll = float(nll_tok.mean())
    sample = np.ascontiguousarray(logits[list(SAMPLE_ROWS)], np.float32)
    np.save(work / f"{tag}_sample_logits.npy", sample)
    np.save(work / f"{tag}_top1.npy", logits.argmax(-1).astype(np.int64))
    np.save(work / f"{tag}_nll_tok.npy", nll_tok.astype(np.float64))
    peak, vm = _rss()
    return dict(ppl=float(np.exp(nll)), nll=nll,
                latency_s_median=float(statistics.median(lat)),
                latency_s_runs=lat, cpu_s_median=float(statistics.median(cpu)),
                stage_ms=stage_summary(lat, kern, sub),
                peak_rss_bytes=peak, vmrss_bytes=vm,
                sample_logits_sha256=hashlib.sha256(sample.tobytes()).hexdigest(),
                top1_sha256=hashlib.sha256(
                    logits.argmax(-1).astype(np.int64).tobytes()).hexdigest())


def mode_encode(a):
    work = Path(a.workdir); work.mkdir(parents=True, exist_ok=True)
    W = F.load_weights(a.model_file)  # size+SHA-256 verified, fail-closed
    encode, _ = F.make_tokenizer(json.loads(Path(a.tokenizer_file).read_text()))
    ids = np.array(encode(F.EVAL)[:512]); cal = np.array(encode(F.CAL)[:512])
    (work / "ids.json").write_text(json.dumps(
        dict(eval=ids.tolist(), cal=cal.tolist())))
    np.random.seed(SEED)
    t = time.perf_counter(); encoded = encode_model(W, cal)
    encode_s = time.perf_counter() - t
    container = work / "container.hpsi"
    t = time.perf_counter(); write_encoded(container, encoded)
    out = dict(encode_s=encode_s, write_s=time.perf_counter() - t,
               container_bytes=container.stat().st_size,
               container_sha256=_sha256_file(container),
               fixture_bytes=F.EXPECTED_SIZE, fixture_sha256=F.EXPECTED_SHA256,
               tokenizer_sha256=_sha256_file(a.tokenizer_file),
               eval_ids_sha256=hashlib.sha256(
                   ids.astype(np.int64).tobytes()).hexdigest(),
               eval_tokens=int(len(ids)), seed=SEED,
               fp16_linears_bytes=int(sum(W[n].size for n in linear_names(6)) * 2))
    (work / "encode.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out)); return 0


def _ids(work):
    return np.array(json.loads((work / "ids.json").read_text())["eval"])


def mode_baseline(a):
    work = Path(a.workdir); ids = _ids(work)
    t = time.perf_counter(); W = F.load_weights(a.model_file)
    load_s = time.perf_counter() - t
    out = _measure(lambda i: F.forward(W, i), ids, work, "baseline")
    out["load_s"] = load_s
    (work / "baseline.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out)); return 0


def mode_compressed(a):
    work = Path(a.workdir); ids = _ids(work)
    install_stage_timers()
    t = time.perf_counter(); model = load_encoded(work / "container.hpsi")
    load_s = time.perf_counter() - t
    out = _measure(lambda i: model.forward(i, profile=_PROFILE),
                   ids, work, "compressed", profile=_PROFILE)
    out["stage_ms"].update(
        rans_decode_ms=_STAGE["rans_decode_s"] * 1e3,
        rans_decode_calls=_STAGE["rans_decode_calls"],
        kernel_calls=_STAGE["kernel_calls"],
        **{bucket + "_calls": _PROFILE.get(bucket + "_calls", 0)
           for bucket in SUB_BUCKETS},
        load_ms=load_s * 1e3,
        load_other_ms=max(0.0, load_s - _STAGE["rans_decode_s"]) * 1e3)
    out.update(load_s=load_s,
               linears_payload_bytes=int(model.linears_payload_bytes),
               container_bytes=int(model.container_bytes),
               dense_bytes_materialized=int(
                   model.stats.dense_weight_bytes_materialized))
    base_sample = np.load(work / "baseline_sample_logits.npy")
    comp_sample = np.load(work / "compressed_sample_logits.npy")
    diff = np.abs(base_sample.astype(np.float64) - comp_sample)
    base_top1 = np.load(work / "baseline_top1.npy")
    comp_top1 = np.load(work / "compressed_top1.npy")
    nll_diff = (np.load(work / "compressed_nll_tok.npy")
                - np.load(work / "baseline_nll_tok.npy"))
    out["numeric_diff"] = dict(
        sample_rows=list(SAMPLE_ROWS),
        logits_max_abs_diff=float(diff.max()),
        logits_mean_abs_diff=float(diff.mean()),
        top1_agreement=float((base_top1 == comp_top1).mean()),
        nll_per_token_mean_diff=float(nll_diff.mean()),
        nll_per_token_max_abs_diff=float(np.abs(nll_diff).max()))
    (work / "compressed.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out)); return 0


def verdict(enc, base, comp):
    """Pre-registered gates; pure function, unit-tested without fixture."""
    deg = comp["ppl"] / base["ppl"] - 1
    compression = enc["fp16_linears_bytes"] / comp["linears_payload_bytes"]
    checks = dict(
        ppl_degradation_ok=deg <= MAX_PPL_DEGRADATION,
        linears_compression_ok=compression >= MIN_COMPRESSION,
        no_dense_ok=comp["dense_bytes_materialized"] == 0,
        container_smaller_than_fixture=enc["container_bytes"] < enc["fixture_bytes"],
        baseline_peak_rss_in_window=base["peak_rss_bytes"] <= MAX_PEAK_RSS_BYTES,
        compressed_peak_rss_in_window=comp["peak_rss_bytes"] <= MAX_PEAK_RSS_BYTES)
    return deg, compression, checks, all(checks.values())


def mode_all(a):
    work = Path(a.workdir); work.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED=str(SEED),
               OMP_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS=str(a.threads),
               MKL_NUM_THREADS=str(a.threads), NUMEXPR_NUM_THREADS=str(a.threads))
    me = [sys.executable, str(Path(__file__).resolve())]
    steps = [["--mode", "encode", "--model-file", a.model_file,
              "--tokenizer-file", a.tokenizer_file, "--workdir", str(work)],
             ["--mode", "baseline", "--model-file", a.model_file,
              "--workdir", str(work)],
             ["--mode", "compressed", "--workdir", str(work)]]
    for step in steps:
        subprocess.run(me + step, check=True, env=env)
    enc = json.loads((work / "encode.json").read_text())
    base = json.loads((work / "baseline.json").read_text())
    comp = json.loads((work / "compressed.json").read_text())
    deg, compression, checks, passed = verdict(enc, base, comp)
    result = dict(
        experiment="whole-model paired G9 objective test, pythia-70m-deduped "
                   "canonical fixture vs experimental_pipeline container, "
                   "subprocess-isolated, evidence only, no GO",
        g9="NOT_APPROVED", final_go="BLOCKED",
        thresholds=dict(max_ppl_degradation=MAX_PPL_DEGRADATION,
                        min_linears_compression=MIN_COMPRESSION,
                        max_peak_rss_bytes=MAX_PEAK_RSS_BYTES,
                        no_dense="dense_bytes==0"),
        seed=SEED, threads=a.threads, repeats=REPEATS,
        encode=enc, baseline=base, compressed=comp,
        ppl_degradation=deg, linears_compression=compression,
        whole_model_compression=enc["fixture_bytes"] / enc["container_bytes"],
        peak_rss_diff_bytes=comp["peak_rss_bytes"] - base["peak_rss_bytes"],
        latency_ratio=comp["latency_s_median"] / base["latency_s_median"],
        checks=checks, verdict="PASSOU" if passed else "FALHOU",
        ready_for_owner_decision=bool(passed))
    canonical = json.dumps(result, sort_keys=True).encode()
    result["metrics_sha256"] = hashlib.sha256(canonical).hexdigest()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("all", "encode", "baseline", "compressed"),
                    default="all")
    ap.add_argument("--model-file"); ap.add_argument("--tokenizer-file")
    ap.add_argument("--workdir", default="/tmp/hpsi-whole-model-g9")
    ap.add_argument("--out", default="whole_model_g9.json")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.mode in ("all", "encode") and not (a.model_file and a.tokenizer_file):
        ap.error("--model-file and --tokenizer-file required")
    if a.mode == "baseline" and not a.model_file:
        ap.error("--model-file required")
    return {"all": mode_all, "encode": mode_encode,
            "baseline": mode_baseline, "compressed": mode_compressed}[a.mode](a)


if __name__ == "__main__":
    raise SystemExit(main())
