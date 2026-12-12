"""Feature 030: whole-model inference through the compressed kernel.

Pythia-410m-deduped, same protocol as 029 (calibration 512, all
layer linears, dim2/1-stage moments^0.5 vs INT4 group 128;
embeddings/norms/biases/head untouched FP32-from-FP16 in every
variant, so the dense baseline is FP32 dense, not pure FP16).
Encode once to an artifact outside Git; each inference variant
runs in its own subprocess (clean peak RSS) and never materializes
a compressed linear densely: the safetensors loader mmaps the file
and copies only non-linear tensors for compressed variants.
Measured: greedy batch-1 decode with KV cache (16-token prompt,
32 generated tokens, prompt time reported separately) and a
128-token prefill forward (with PPL-128). Tokens/s, ms/token,
peak RSS (ru_maxrss), resident weight bytes.

Usage: python3 benchmarks/feature030.py --encode --model-dir DIR
           --artifact-dir DIR
       python3 benchmarks/feature030.py --run-all --model-dir DIR
           --artifact-dir DIR [--tag baseline] [--out-dir DIR]
       python3 benchmarks/feature030.py --smoke [--out-dir DIR]
"""
from __future__ import annotations
import argparse, json, math, os, resource, struct, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import feature027 as F
import feature029 as F29
from hpsi import codec

PROMPT_TOKENS, DECODE_TOKENS, PREFILL_TOKENS = 16, 32, 128

# -- loading ---------------------------------------------------------------

def load_mmap(path, skip=()):
    """Copy wanted F16 tensors as FP32 via mmap; skipped tensors are
    never read into RAM (compressed linears stay out of the process)."""
    skip = set(skip)
    with open(path, 'rb') as fh:
        hl = struct.unpack('<Q', fh.read(8))[0]
        header = json.loads(fh.read(hl))
    base = 8 + hl
    mm = np.memmap(path, dtype=np.uint8, mode='r')
    W = {}
    for k, meta in header.items():
        if k == '__metadata__' or not meta['shape'] or meta['dtype'] != 'F16':
            continue
        if k in skip:
            continue
        s, en = meta['data_offsets']
        W[k] = (np.frombuffer(mm[base + s:base + en], dtype='<f2')
                .reshape(meta['shape']).astype(np.float32))
    del mm
    return W

def save_artifact(artifact_dir, reps_by_kind, manifest):
    d = Path(artifact_dir); d.mkdir(parents=True, exist_ok=True)
    for kind, reps in reps_by_kind.items():
        arrays = {}
        for i, (name, rep) in enumerate(reps):
            if kind == 'dim2':
                arrays[f'{i}.codes'] = np.ascontiguousarray(rep.codes)
                arrays[f'{i}.codebooks'] = rep.codebooks
                arrays[f'{i}.scales'] = rep.scales
            else:
                arrays[f'{i}.packed'] = rep.packed
                arrays[f'{i}.scales'] = rep.scales
        np.savez(d / f'{kind}.npz', **arrays)
    (d / 'manifest.json').write_text(json.dumps(manifest, indent=2))

def load_artifact(artifact_dir, kind):
    d = Path(artifact_dir)
    manifest = json.loads((d / 'manifest.json').read_text())
    z = np.load(d / f'{kind}.npz')
    reps = {}
    for i, entry in enumerate(manifest['linears']):
        shape = tuple(entry['shape'])
        if kind == 'dim2':
            reps[entry['name']] = codec.ScaledAdditiveRepresentation(
                z[f'{i}.codes'], z[f'{i}.codebooks'], z[f'{i}.scales'],
                shape, dim=2, group=128)
        else:
            reps[entry['name']] = codec.IntRepresentation(
                4, z[f'{i}.packed'], z[f'{i}.scales'], shape, group=128)
    return reps, manifest

# -- forward with pluggable linear -----------------------------------------

def make_linear(variant, W, reps, stats=None):
    def linear(name, x):
        x = np.ascontiguousarray(x, dtype=np.float32)
        if variant == 'dense':
            y = x @ W[name].T
        elif variant == 'int4':
            y = codec.int_kernel(x, reps[name])
        else:
            y = codec.scaled_additive_kernel(x, reps[name], stats)
        return y + W[name[:-len('.weight')] + '.bias']
    return linear

def forward(ids, cfg, W, linear, cache=None, start_pos=0):
    """GPT-NeoX forward; with cache (list of (k, v) per layer) runs
    ids as the next chunk at start_pos and returns (logits, cache)."""
    hidden = cfg['hidden_size']; heads = cfg['num_attention_heads']
    head_dim = hidden // heads
    rotary_dim = int(head_dim * cfg.get('rotary_pct', 0.25))
    eps = cfg.get('layer_norm_eps', 1e-5)
    seq = len(ids)
    h = W['gpt_neox.embed_in.weight'][ids].copy()
    pos = np.arange(start_pos, start_pos + seq)
    inv_freq = 1.0 / (cfg.get('rotary_emb_base', 10000)
                      ** (np.arange(0, rotary_dim, 2) / rotary_dim))
    ang = np.outer(pos, inv_freq); emb = np.concatenate([ang, ang], axis=-1)
    cos = np.cos(emb)[None].astype(np.float32)
    sin = np.sin(emb)[None].astype(np.float32)
    def rotary(x):
        xr, xp = x[..., :rotary_dim], x[..., rotary_dim:]
        half = rotary_dim // 2
        rot = np.concatenate([-xr[..., half:], xr[..., :half]], axis=-1)
        return np.concatenate([xr * cos + rot * sin, xp], axis=-1)
    new_cache = []
    for L in range(cfg['num_hidden_layers']):
        p = f'gpt_neox.layers.{L}.'
        a = F29.ln(h, W[p + 'input_layernorm.weight'],
                   W[p + 'input_layernorm.bias'], eps)
        qkv = linear(p + 'attention.query_key_value.weight', a)
        qkv = qkv.reshape(seq, heads, 3 * head_dim)
        q = rotary(qkv[:, :, :head_dim].transpose(1, 0, 2))
        k = rotary(qkv[:, :, head_dim:2 * head_dim].transpose(1, 0, 2))
        v = qkv[:, :, 2 * head_dim:].transpose(1, 0, 2)
        if cache is not None:
            if cache[L] is not None:
                k = np.concatenate([cache[L][0], k], axis=1)
                v = np.concatenate([cache[L][1], v], axis=1)
            new_cache.append((k, v))
        att = q @ k.transpose(0, 2, 1) / math.sqrt(head_dim)
        if seq > 1:
            mask = np.triu(np.ones((seq, k.shape[1]), bool),
                           1 + start_pos)
            att = np.where(mask, np.float32(-1e30), att)
        att -= att.max(-1, keepdims=True); att = np.exp(att)
        att /= att.sum(-1, keepdims=True)
        ao = (att @ v).transpose(1, 0, 2).reshape(seq, hidden)
        ao = linear(p + 'attention.dense.weight', ao)
        m = F29.ln(h, W[p + 'post_attention_layernorm.weight'],
                   W[p + 'post_attention_layernorm.bias'], eps)
        g = F29.gelu(linear(p + 'mlp.dense_h_to_4h.weight', m)).astype(np.float32)
        m = linear(p + 'mlp.dense_4h_to_h.weight', g)
        h = h + ao + m
    h = F29.ln(h, W['gpt_neox.final_layer_norm.weight'],
               W['gpt_neox.final_layer_norm.bias'], eps)
    logits = h @ W['embed_out.weight'].T
    return (logits, new_cache) if cache is not None else logits

def greedy_decode(cfg, W, linear, prompt, n_tokens):
    cache = [None] * cfg['num_hidden_layers']
    t = time.perf_counter()
    logits, cache = forward(prompt, cfg, W, linear, cache, 0)
    prompt_s = time.perf_counter() - t
    out = []
    t = time.perf_counter()
    for i in range(n_tokens):
        nxt = int(np.argmax(logits[-1]))
        out.append(nxt)
        # Forward every generated token (last one's logits discarded)
        # so decode_s is exactly n_tokens steady-state steps.
        logits, cache = forward(np.array([nxt]), cfg, W, linear,
                                cache, len(prompt) + i)
    return out, prompt_s, time.perf_counter() - t

# -- modes -------------------------------------------------------------------

def encode(model_dir, artifact_dir):
    d = Path(model_dir)
    cfg = json.loads((d / 'config.json').read_text())
    W, size, digest = F29.load_safetensors(d / 'model.safetensors')
    encode_text, _ = F.make_tokenizer(
        json.loads((d / 'tokenizer.json').read_text()))
    cal_ids = np.array(encode_text(F.CAL)[:512])
    moments = {}; F29.forward(W, cal_ids, cfg, capture_moments=moments)
    names = F29.linear_names(cfg)
    reps_by_kind, manifest = {}, dict(
        model='EleutherAI/pythia-410m-deduped', license=F29.LICENSE,
        model_file_bytes=size, model_sha256=digest, encode_s={},
        linears=[dict(name=n, shape=list(W[n].shape)) for n in names])
    for kind in ('int4', 'dim2'):
        t = time.perf_counter(); reps = []
        for name in names:
            w = W[name]
            if kind == 'int4':
                rep = codec.quantize_int(w, 4)
            else:
                rep = codec.train_scaled_additive(
                    w, 1, dim=2, group=128, moments=moments[name],
                    moments_power=0.5, sample_size=F29.SAMPLE_SIZE,
                    iterations=F29.ITERATIONS, init='kmeans++')
            reps.append((name, rep))
        manifest['encode_s'][kind] = time.perf_counter() - t
        manifest[f'{kind}_artifact_mb'] = sum(
            (r.artifact_bytes if kind == 'dim2'
             else r.packed.nbytes + r.scales.nbytes)
            for _, r in reps) / 1e6
        reps_by_kind[kind] = reps
        print(kind, 'encode_s', manifest['encode_s'][kind],
              'artifact_mb', manifest[f'{kind}_artifact_mb'], flush=True)
    save_artifact(artifact_dir, reps_by_kind, manifest)
    print('wrote artifact', artifact_dir)
    return manifest

def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

def infer(variant, model_dir, artifact_dir):
    d = Path(model_dir)
    cfg = json.loads((d / 'config.json').read_text())
    names = F29.linear_names(cfg)
    reps, manifest = ({}, None) if variant == 'dense' else \
        load_artifact(artifact_dir, variant)
    W = load_mmap(d / 'model.safetensors',
                  skip=() if variant == 'dense' else names)
    encode_text, decode_ids = F.make_tokenizer(
        json.loads((d / 'tokenizer.json').read_text()))
    eval_ids = np.array(encode_text(F.EVAL)[:PREFILL_TOKENS])
    prompt = eval_ids[:PROMPT_TOKENS]
    stats = codec.KernelStats() if variant == 'dim2' else None
    linear = make_linear(variant, W, reps, stats)
    # Warmup: 1 decode step on a throwaway cache (BLAS/thread spin-up).
    greedy_decode(cfg, W, linear, prompt[:4], 2)
    generated, prompt_s, decode_s = greedy_decode(
        cfg, W, linear, prompt, DECODE_TOKENS)
    t = time.perf_counter()
    logits = forward(eval_ids, cfg, W, linear)
    prefill_s = time.perf_counter() - t
    lp = logits[:-1] - logits[:-1].max(-1, keepdims=True)
    lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
    nll = float(-lp[np.arange(len(eval_ids) - 1), eval_ids[1:]].mean())
    resident = sum(v.nbytes for v in W.values()) + sum(
        (r.artifact_bytes if variant == 'dim2'
         else r.packed.nbytes + r.scales.nbytes) for r in reps.values())
    row = dict(variant=variant,
               decode_tokens=DECODE_TOKENS,
               decode_s=decode_s, decode_tok_s=DECODE_TOKENS / decode_s,
               ms_per_token=decode_s * 1000 / DECODE_TOKENS,
               prompt_tokens=PROMPT_TOKENS, prompt_s=prompt_s,
               prefill_tokens=PREFILL_TOKENS, prefill_s=prefill_s,
               prefill_tok_s=PREFILL_TOKENS / prefill_s,
               ppl128=float(np.exp(nll)), nll128=nll,
               generated_ids=generated,
               generated_text=decode_ids(generated),
               resident_weight_mb=resident / 1e6,
               peak_rss_mb=rss_mb(),
               kernel_dense_bytes=(stats.dense_weight_bytes_materialized
                                   if stats else None),
               kernel_max_slab_bytes=(stats.max_decoded_slab_bytes
                                      if stats else None))
    print('RESULT_JSON ' + json.dumps(row), flush=True)
    return row

def smoke():
    rng = np.random.default_rng(30)
    cfg = dict(hidden_size=64, num_attention_heads=4, num_hidden_layers=2,
               intermediate_size=128, vocab_size=97, rotary_pct=0.25,
               layer_norm_eps=1e-5)
    W = {'gpt_neox.embed_in.weight': rng.standard_normal((97, 64)).astype(np.float32) * 0.02,
         'embed_out.weight': rng.standard_normal((97, 64)).astype(np.float32) * 0.02,
         'gpt_neox.final_layer_norm.weight': np.ones(64, np.float32),
         'gpt_neox.final_layer_norm.bias': np.zeros(64, np.float32)}
    for L in range(2):
        p = f'gpt_neox.layers.{L}.'
        for s, shape in (('attention.query_key_value', (192, 64)),
                         ('attention.dense', (64, 64)),
                         ('mlp.dense_h_to_4h', (128, 64)),
                         ('mlp.dense_4h_to_h', (64, 128))):
            W[p + s + '.weight'] = rng.standard_normal(shape).astype(np.float32) * 0.02
            W[p + s + '.bias'] = np.zeros(shape[0], np.float32)
        for s in ('input_layernorm', 'post_attention_layernorm'):
            W[p + s + '.weight'] = np.ones(64, np.float32)
            W[p + s + '.bias'] = np.zeros(64, np.float32)
    ids = rng.integers(0, 97, 24)
    names = F29.linear_names(cfg)
    moments = {}; F29.forward(W, ids, cfg, capture_moments=moments)
    checks = {}
    for kind in ('dim2', 'int4'):
        reps, Wdec = {}, dict(W)
        for name in names:
            if kind == 'dim2':
                reps[name] = codec.train_scaled_additive(
                    W[name], 1, dim=2, group=64, moments=moments[name],
                    moments_power=0.5, sample_size=4096, iterations=3,
                    init='kmeans++')
                Wdec[name] = codec.decode_scaled_additive_reference(reps[name])
            else:
                reps[name] = codec.quantize_int(W[name], 4, group=64)
                Wdec[name] = F.decode_int(reps[name])
        # Kernel forward must match dense-decode forward of same reps.
        # (group=64 here only because smoke shapes are tiny; the real
        # artifact uses group=128 and load_artifact enforces it.)
        if kind == 'dim2':
            stats = codec.KernelStats()
            lin = lambda n, x: codec.scaled_additive_kernel(x, reps[n], stats) \
                + W[n[:-7] + '.bias']
        else:
            stats = None
            lin = lambda n, x: codec.int_kernel(x, reps[n]) + W[n[:-7] + '.bias']
        a = forward(ids, cfg, W, lin)
        b = forward(ids, cfg, Wdec, make_linear('dense', Wdec, {}))
        checks[f'{kind}_kernel_vs_decode_maxdiff'] = float(np.abs(a - b).max())
        assert checks[f'{kind}_kernel_vs_decode_maxdiff'] < 1e-4
        if stats is not None:
            assert stats.dense_weight_bytes_materialized == 0
        # KV-cache greedy must match full-forward greedy.
        gen, _, _ = greedy_decode(cfg, W, lin, ids[:8], 8)
        seq = list(ids[:8]); ref = []
        for _ in range(8):
            ref.append(int(np.argmax(forward(np.array(seq), cfg, W, lin)[-1])))
            seq.append(ref[-1])
        assert gen == ref, (kind, gen, ref)
        checks[f'{kind}_kv_greedy_match'] = True
    return dict(smoke=True, checks=checks)

def run_all(model_dir, artifact_dir, out_dir, tag):
    load_before = os.getloadavg()
    rows = []
    for variant in ('dense', 'int4', 'dim2'):
        out = subprocess.run(
            [sys.executable, __file__, '--infer', variant,
             '--model-dir', model_dir, '--artifact-dir', artifact_dir],
            capture_output=True, text=True, timeout=3600)
        if out.returncode != 0:
            raise RuntimeError(f'{variant} failed:\n{out.stdout}\n{out.stderr}')
        line = [l for l in out.stdout.splitlines()
                if l.startswith('RESULT_JSON ')][-1]
        row = json.loads(line[len('RESULT_JSON '):])
        rows.append(row); print(variant, row, flush=True)
    manifest = json.loads(
        (Path(artifact_dir) / 'manifest.json').read_text())
    result = dict(smoke=False, tag=tag or 'final',
                  model=manifest['model'], license=manifest['license'],
                  model_file_bytes=manifest['model_file_bytes'],
                  model_sha256=manifest['model_sha256'],
                  encode_s=manifest['encode_s'],
                  cpu_count=os.cpu_count(), loadavg_before=load_before,
                  loadavg_after=os.getloadavg(), variants=rows)
    suffix = f'-{tag}' if tag else ''
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / f'feature030{suffix}.json').write_text(json.dumps(result, indent=2))
    lines = [f'# Feature 030 results (whole-model kernel inference, '
             f'{result["tag"]})', '',
             f"- model {result['model']}, {result['license']}",
             f"- file {result['model_file_bytes']} bytes sha256 {result['model_sha256']}",
             f"- encode s {result['encode_s']}, CPUs {result['cpu_count']}, "
             f"loadavg before {result['loadavg_before']} after {result['loadavg_after']} (shared VM; absolute times vary, "
             'same-run ratios are the signal), '
             'numpy CPU, head/embeddings FP32 in all variants '
             '(dense baseline is FP32-from-FP16, not pure FP16)', '']
    for r in rows:
        lines.append(
            f"- {r['variant']}: decode {r['decode_tok_s']:.2f} tok/s "
            f"({r['ms_per_token']:.0f} ms/token, {r['decode_tokens']} tokens, "
            f"prompt {r['prompt_s'] * 1000:.0f} ms) | prefill "
            f"{r['prefill_tok_s']:.1f} tok/s ({r['prefill_tokens']} tokens) | "
            f"PPL128 {r['ppl128']:.3f} | resident {r['resident_weight_mb']:.0f} MB "
            f"| peak RSS {r['peak_rss_mb']:.0f} MB")
        lines.append(f"  generated: {r['generated_text']!r}")
    (out / f'feature030{suffix}.md').write_text("\n".join(lines) + "\n")
    print('wrote', out / f'feature030{suffix}.json')
    return result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir'); ap.add_argument('--artifact-dir')
    ap.add_argument('--encode', action='store_true')
    ap.add_argument('--infer', choices=('dense', 'int4', 'dim2'))
    ap.add_argument('--run-all', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--tag', default='')
    ap.add_argument('--out-dir', default=str(Path(__file__).parent / 'results'))
    a = ap.parse_args()
    if a.smoke:
        result = smoke()
        out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
        (out / 'feature030.json').write_text(json.dumps(result, indent=2))
        print('smoke ok', result)
    elif a.encode:
        encode(a.model_dir, a.artifact_dir)
    elif a.infer:
        infer(a.variant if hasattr(a, 'variant') else a.infer,
              a.model_dir, a.artifact_dir)
    elif a.run_all:
        run_all(a.model_dir, a.artifact_dir, a.out_dir, a.tag)
    else:
        ap.error('one of --smoke/--encode/--infer/--run-all required')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
