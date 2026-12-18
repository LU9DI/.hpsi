"""Pythia-1B whole-model HPSI test (pre-registered 2026-12-17).

EleutherAI/pythia-1b is Apache-2.0 (model card); weights are NEVER
committed to this repo -- the isolated workflow downloads them to the
runner temp dir, this bench records size + SHA-256 of every input and
emits one metrics JSON. Geometry differs from Pythia-70m: hidden
2048, 16 layers, 8 heads (head_dim 256), rotary_pct 0.25
(rotary_dim 64), vocab 50304, intermediate 8192. The pipeline geometry
is passed explicitly and persisted in the container manifest.

Modes: smoke (synthetic 1B-geometry tensors, no download, proves
encode->container->load->kernel forward with dense=0), encode /
baseline / compressed (each its own subprocess under --mode all, so
RSS is per-side and compressed never loads fixture weights), all.

Gates (fixed before measurement, reused from the 70m whole-model
test): PPL degradation <= 5% vs fp16 baseline, linears compression
>= 1.9x, dense bytes materialized == 0, container < fixture bytes,
each subprocess peak RSS <= 12 GiB (1B fp32 baseline/encode window;
the 70m 2 GiB cap does not scale). Latency, CPU, RSS diff, top-1 and
numeric diffs are reported, not gated. PASSOU is evidence only:
G9 stays PASS_WITH_RESTRICTIONS, FINAL_GO BLOCKED, no release claim,
no trillion-parameter claim.
"""
from __future__ import annotations
import argparse, hashlib, json, os, resource, struct, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi import experimental_pipeline as P

GEOMETRY = dict(hidden_size=2048, num_hidden_layers=16,
                num_attention_heads=8, head_dim=256, rotary_dim=64,
                vocab_size=50304, intermediate_size=8192)
MAX_PPL_DEGRADATION, MIN_LINEARS = 0.05, 1.9
MAX_RSS_BYTES = 12 * 1024**3
SEED, EVAL_TOKENS = 20261217, 512


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rss():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def validate_config(cfg):
    """Fail closed unless the fixture config is exactly Pythia-1B."""
    want = dict(hidden_size=2048, num_hidden_layers=16,
                num_attention_heads=8, vocab_size=50304,
                intermediate_size=8192)
    for key, value in want.items():
        if cfg.get(key) != value:
            raise ValueError(f"config {key}={cfg.get(key)!r} != {value}")
    if cfg.get("rotary_pct") not in (0.25, None):
        raise ValueError(f"config rotary_pct={cfg.get('rotary_pct')!r}")
    return dict(GEOMETRY)


def load_safetensors(path):
    """Generic F16 safetensors -> fp32 dict; size/SHA recorded by caller."""
    data = Path(path).read_bytes()
    hl = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:8 + hl]); base = 8 + hl
    weights = {}
    for name, spec in header.items():
        if name == "__metadata__" or spec["dtype"] != "F16" \
                or not spec["shape"]:
            continue
        start, end = spec["data_offsets"]
        weights[name] = np.frombuffer(
            data[base + start:base + end], dtype="<f2").reshape(
            spec["shape"]).copy().astype(np.float32)
    del data
    layers = P._layers(weights)
    if layers != GEOMETRY["num_hidden_layers"]:
        raise ValueError(f"layers {layers} != 16")
    embed = weights["gpt_neox.embed_in.weight"].shape
    if tuple(embed) != (GEOMETRY["vocab_size"], GEOMETRY["hidden_size"]):
        raise ValueError(f"embed shape {embed} != Pythia-1B")
    return weights


def _ids(tokenizer_file):
    encode, _ = F.make_tokenizer(json.loads(
        Path(tokenizer_file).read_text()))
    return (np.array(encode(F.EVAL)[:EVAL_TOKENS]),
            np.array(encode(F.CAL)[:EVAL_TOKENS]))


def _ppl_from_logits(logits, ids):
    lp = logits[:-1] - logits[:-1].max(-1, keepdims=True)
    lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
    nll = -lp[np.arange(len(ids) - 1), ids[1:]].mean()
    return float(np.exp(nll)), float(nll)


def mode_encode(a):
    weights = load_safetensors(a.model_file)
    _, cal = _ids(a.tokenizer_file)
    t = time.perf_counter()
    encoded = P.encode_model(weights, cal, head_dim=GEOMETRY["head_dim"],
                             rotary_dim=GEOMETRY["rotary_dim"])
    encode_s = time.perf_counter() - t
    del weights
    t = time.perf_counter()
    P.write_encoded(a.container, encoded)
    result = dict(encode_s=encode_s, write_s=time.perf_counter() - t,
                  container_bytes=Path(a.container).stat().st_size,
                  container_sha256=_sha256_file(a.container),
                  fixture_bytes=Path(a.model_file).stat().st_size,
                  fixture_sha256=_sha256_file(a.model_file),
                  tokenizer_sha256=_sha256_file(a.tokenizer_file),
                  config_sha256=_sha256_file(a.config_file),
                  peak_rss_bytes=_rss())
    Path(a.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result)); return 0


def mode_baseline(a):
    weights = load_safetensors(a.model_file)
    ids, _ = _ids(a.tokenizer_file)
    profile = {}
    t = time.perf_counter()
    logits = P._forward(
        lambda name, x: x @ weights[name].T, weights,
        GEOMETRY["num_hidden_layers"], ids, profile=profile,
        head_dim=GEOMETRY["head_dim"], rotary_dim=GEOMETRY["rotary_dim"])
    latency = time.perf_counter() - t
    ppl, nll = _ppl_from_logits(logits, ids)
    np.save(a.logits_out, logits[::127].astype(np.float32))
    result = dict(ppl=ppl, nll=nll, latency_s=latency,
                  profile_s={k: profile[k] for k in sorted(profile)},
                  top1_sha256=hashlib.sha256(
                      logits.argmax(-1).astype(np.int64).tobytes()
                  ).hexdigest(),
                  eval_ids_sha256=hashlib.sha256(
                      ids.astype(np.int64).tobytes()).hexdigest(),
                  peak_rss_bytes=_rss())
    Path(a.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result)); return 0


def mode_compressed(a):
    model = P.load_encoded(a.container)
    if (model.head_dim, model.rotary_dim) != (256, 64):
        raise ValueError(f"container geometry {model.head_dim}/"
                         f"{model.rotary_dim} != 256/64")
    ids, _ = _ids(a.tokenizer_file)
    profile = {}
    t = time.perf_counter()
    logits = model.forward(ids, profile=profile)
    latency = time.perf_counter() - t
    ppl, nll = _ppl_from_logits(logits, ids)
    np.save(a.logits_out, logits[::127].astype(np.float32))
    result = dict(ppl=ppl, nll=nll, latency_s=latency,
                  # A/B arm label: native dispatch is opt-in via env
                  # (batch>=8 prefill since the 041 wiring); the
                  # sub-profile splits gelu/ln/attn/raw_matmul etc.
                  # from coded-kernel time (latency - profile sum
                  # is coded linears + head + overhead).
                  native_kernel_env=os.environ.get(
                      "HPSI_NATIVE_KERNEL", ""),
                  profile_s={k: profile[k] for k in sorted(profile)},
                  linears_payload_bytes=int(model.linears_payload_bytes),
                  dense_bytes_materialized=int(
                      model.stats.dense_weight_bytes_materialized),
                  top1_sha256=hashlib.sha256(
                      logits.argmax(-1).astype(np.int64).tobytes()
                  ).hexdigest(),
                  peak_rss_bytes=_rss())
    Path(a.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result)); return 0


def verdict(baseline, compressed, encode, fp16_linears_bytes):
    degradation = compressed["ppl"] / baseline["ppl"] - 1
    linears = fp16_linears_bytes / compressed["linears_payload_bytes"]
    checks = dict(
        ppl_degradation_ok=degradation <= MAX_PPL_DEGRADATION,
        linears_compression_ok=linears >= MIN_LINEARS,
        no_dense_ok=compressed["dense_bytes_materialized"] == 0,
        container_smaller_than_fixture=(
            encode["container_bytes"] < encode["fixture_bytes"]),
        baseline_rss_ok=baseline["peak_rss_bytes"] <= MAX_RSS_BYTES,
        compressed_rss_ok=compressed["peak_rss_bytes"] <= MAX_RSS_BYTES,
        encode_rss_ok=encode["peak_rss_bytes"] <= MAX_RSS_BYTES)
    return degradation, linears, checks, all(checks.values())


def mode_all(a):
    validate_config(json.loads(Path(a.config_file).read_text()))
    work = Path(a.workdir); work.mkdir(parents=True, exist_ok=True)
    container = work / "pythia-1b.hpsi"
    parts = {}
    for mode in ("encode", "baseline", "compressed"):
        out = work / f"{mode}.json"
        cmd = [sys.executable, __file__, "--mode", mode,
               "--model-file", a.model_file,
               "--tokenizer-file", a.tokenizer_file,
               "--config-file", a.config_file,
               "--container", str(container), "--out", str(out),
               "--logits-out", str(work / f"{mode}_logits.npy")]
        subprocess.run(cmd, check=True)
        parts[mode] = json.loads(out.read_text())
    # fp16 linears bytes from geometry (16 layers; QKV 3h x h, dense
    # h x h, MLP 2 x intermediate x h), no fixture reload needed.
    h, inter, layers = 2048, 8192, 16
    fp16_linears = layers * (3 * h * h + h * h + 2 * inter * h) * 2
    degradation, linears, checks, passed = verdict(
        parts["baseline"], parts["compressed"], parts["encode"],
        fp16_linears)
    base_logits = np.load(work / "baseline_logits.npy")
    comp_logits = np.load(work / "compressed_logits.npy")
    result = dict(
        experiment="pythia-1b whole-model paired HPSI test, "
                   "EleutherAI/pythia-1b Apache-2.0, weights outside Git",
        geometry=GEOMETRY, seed=SEED, eval_tokens=EVAL_TOKENS,
        gates=dict(max_ppl_degradation=MAX_PPL_DEGRADATION,
                   min_linears_compression=MIN_LINEARS,
                   max_rss_bytes_per_subprocess=MAX_RSS_BYTES,
                   dense_bytes_materialized=0),
        encode=parts["encode"], baseline=parts["baseline"],
        compressed=parts["compressed"],
        ppl_degradation=degradation, linears_compression=linears,
        whole_model_compression=(parts["encode"]["fixture_bytes"]
                                 / parts["encode"]["container_bytes"]),
        latency_ratio=(parts["compressed"]["latency_s"]
                       / parts["baseline"]["latency_s"]),
        sampled_logits_max_abs_diff=float(
            np.abs(base_logits - comp_logits).max()),
        checks=checks, verdict="PASSOU" if passed else "FALHOU",
        g9="PASS_WITH_RESTRICTIONS", final_go="BLOCKED")
    canonical = json.dumps(result, sort_keys=True).encode()
    result["metrics_sha256"] = hashlib.sha256(canonical).hexdigest()
    Path(a.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


def mode_smoke(a):
    """Synthetic 1B geometry (head 256/rotary 64), no download."""
    rng = np.random.default_rng(SEED)
    hidden, vocab, inter, layers = 2048, 64, 1024, 1
    def w(*shape):
        return (rng.standard_normal(shape) * 0.02).astype(np.float32)
    weights = {"gpt_neox.embed_in.weight": w(vocab, hidden),
               "embed_out.weight": w(vocab, hidden),
               "gpt_neox.final_layer_norm.weight":
                   np.ones(hidden, np.float32),
               "gpt_neox.final_layer_norm.bias":
                   np.zeros(hidden, np.float32)}
    for layer in range(layers):
        p = f"gpt_neox.layers.{layer}."
        weights[p + "input_layernorm.weight"] = np.ones(hidden, np.float32)
        weights[p + "input_layernorm.bias"] = np.zeros(hidden, np.float32)
        weights[p + "post_attention_layernorm.weight"] = np.ones(
            hidden, np.float32)
        weights[p + "post_attention_layernorm.bias"] = np.zeros(
            hidden, np.float32)
        weights[p + "attention.query_key_value.weight"] = w(3 * hidden, hidden)
        weights[p + "attention.query_key_value.bias"] = np.zeros(
            3 * hidden, np.float32)
        weights[p + "attention.dense.weight"] = w(hidden, hidden)
        weights[p + "attention.dense.bias"] = np.zeros(hidden, np.float32)
        weights[p + "mlp.dense_h_to_4h.weight"] = w(inter, hidden)
        weights[p + "mlp.dense_h_to_4h.bias"] = np.zeros(inter, np.float32)
        weights[p + "mlp.dense_4h_to_h.weight"] = w(hidden, inter)
        weights[p + "mlp.dense_4h_to_h.bias"] = np.zeros(hidden, np.float32)
    ids = rng.integers(0, vocab, 16)
    baseline = P._forward(lambda n, x: x @ weights[n].T, weights, layers,
                          ids, head_dim=256, rotary_dim=64)
    encoded = P.encode_model(weights, ids, stages=2, sample_size=1024,
                             iterations=1, head_dim=256, rotary_dim=64)
    container = Path(a.workdir) / "smoke-1b-geometry.hpsi"
    container.parent.mkdir(parents=True, exist_ok=True)
    P.write_encoded(container, encoded)
    model = P.load_encoded(container)
    logits = model.forward(ids)
    result = dict(smoke=True, synthetic=True, geometry=dict(
                      hidden=hidden, head_dim=model.head_dim,
                      rotary_dim=model.rotary_dim, layers=layers),
                  baseline_shape=list(baseline.shape),
                  compressed_shape=list(logits.shape),
                  finite=bool(np.isfinite(logits).all()),
                  dense_bytes_materialized=int(
                      model.stats.dense_weight_bytes_materialized),
                  container_bytes=container.stat().st_size,
                  verdict="PASSOU" if (
                      baseline.shape == logits.shape
                      and np.isfinite(logits).all()
                      and model.stats.dense_weight_bytes_materialized == 0
                      and (model.head_dim, model.rotary_dim) == (256, 64))
                  else "FALHOU")
    Path(a.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["verdict"] == "PASSOU" else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=("smoke", "encode", "baseline", "compressed",
                             "all"))
    ap.add_argument("--model-file"); ap.add_argument("--tokenizer-file")
    ap.add_argument("--config-file"); ap.add_argument("--container")
    ap.add_argument("--workdir", default="/tmp/hpsi-pythia-1b")
    ap.add_argument("--out", default="pythia_1b.json")
    ap.add_argument("--logits-out", default="/tmp/pythia_1b_logits.npy")
    a = ap.parse_args()
    if a.mode != "smoke" and not (a.model_file and a.tokenizer_file
                                  and a.config_file):
        ap.error("--model-file/--tokenizer-file/--config-file required "
                 "(outside Git)")
    return {"smoke": mode_smoke, "encode": mode_encode,
            "baseline": mode_baseline, "compressed": mode_compressed,
            "all": mode_all}[a.mode](a)


if __name__ == "__main__":
    raise SystemExit(main())
