"""Feature 029 benchmark: larger-model evidence (Pythia-410m-deduped).

Same protocol as Feature 028 (512 cal / 512 eval tokens, disjoint
texts reused from feature027, all layer linears quantized,
embeddings/norms/biases untouched, sample 32768, iterations 10,
group 128) on EleutherAI/pythia-410m-deduped (Apache-2.0 per the
Hugging Face API; model/tokenizer/config stay outside Git, file
size + SHA-256 recorded and optionally verified). Variants: FP16,
INT4 group 128, dim2/1-stage moments^0.5. bpw counts
codes+codebooks+scales (packed+scales for INT) over quantized
weights; total model bytes assume the rest stays FP16. The GPT-NeoX
forward is generalized from config.json (parallel residual, partial
rotary). Kernel batch-1 (plus batch 64 on one shape) on the real
410m shapes, timed without tracemalloc, peak measured separately,
seeded synthetic weights as in 028. Peak process RSS is recorded.
This is intermediate evidence; it does not by itself approve D-15 G0.

Usage: python3 benchmarks/feature029.py --model-dir DIR
       [--expected-size N --expected-sha256 HEX] [--out-dir DIR]
       python3 benchmarks/feature029.py --smoke [--out-dir DIR]
"""
from __future__ import annotations
import argparse, hashlib, json, math, resource, struct, sys, time, tracemalloc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import feature027 as F
from hpsi import codec

SAMPLE_SIZE, ITERATIONS = 32768, 10
LICENSE = "Apache-2.0 (Hugging Face API, EleutherAI/pythia-410m-deduped)"

def load_safetensors(path, expected_size=None, expected_sha256=None):
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected_size is not None and len(data) != expected_size:
        raise ValueError(f"size {len(data)} != expected {expected_size}")
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"sha256 {digest} != expected {expected_sha256}")
    hl = struct.unpack('<Q', data[:8])[0]
    header = json.loads(data[8:8 + hl]); base = 8 + hl
    W = {}
    for k, meta in header.items():
        if k == '__metadata__' or not meta['shape']:
            continue
        if meta['dtype'] != 'F16':
            continue  # e.g. U8 causal-mask buffers, as in feature027
        s, en = meta['data_offsets']
        W[k] = (np.frombuffer(data[base + s:base + en], dtype='<f2')
                .reshape(meta['shape']).copy().astype(np.float32))
    return W, len(data), digest

def ln(x, w, b, eps):
    mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b

try:
    from scipy.special import erf as _erf  # exact erf, C-vectorized
except ImportError:
    _erf = np.vectorize(math.erf)
def gelu(x):
    return 0.5 * x * (1 + _erf(x / math.sqrt(2)))

def forward(weights, ids, cfg, capture_moments=None):
    hidden = cfg['hidden_size']; heads = cfg['num_attention_heads']
    head_dim = hidden // heads
    rotary_dim = int(head_dim * cfg.get('rotary_pct', 0.25))
    eps = cfg.get('layer_norm_eps', 1e-5)
    seq = len(ids)
    h = weights['gpt_neox.embed_in.weight'][ids].copy()
    pos = np.arange(seq)
    inv_freq = 1.0 / (cfg.get('rotary_emb_base', 10000)
                      ** (np.arange(0, rotary_dim, 2) / rotary_dim))
    ang = np.outer(pos, inv_freq); emb = np.concatenate([ang, ang], axis=-1)
    cos, sin = np.cos(emb)[None], np.sin(emb)[None]
    mask = np.triu(np.ones((seq, seq), bool), 1)
    def rotary(x):
        xr, xp = x[..., :rotary_dim], x[..., rotary_dim:]
        half = rotary_dim // 2
        rot = np.concatenate([-xr[..., half:], xr[..., :half]], axis=-1)
        return np.concatenate([xr * cos + rot * sin, xp], axis=-1)
    def cap(name, a):
        if capture_moments is not None:
            capture_moments[name] = codec.diagonal_moments(a)
    for L in range(cfg['num_hidden_layers']):
        p = f'gpt_neox.layers.{L}.'
        a = ln(h, weights[p + 'input_layernorm.weight'],
               weights[p + 'input_layernorm.bias'], eps)
        cap(p + 'attention.query_key_value.weight', a)
        qkv = a @ weights[p + 'attention.query_key_value.weight'].T \
            + weights[p + 'attention.query_key_value.bias']
        qkv = qkv.reshape(seq, heads, 3 * head_dim)
        q = rotary(qkv[:, :, :head_dim].transpose(1, 0, 2))
        k = rotary(qkv[:, :, head_dim:2 * head_dim].transpose(1, 0, 2))
        v = qkv[:, :, 2 * head_dim:].transpose(1, 0, 2)
        att = q @ k.transpose(0, 2, 1) / math.sqrt(head_dim)
        att = np.where(mask, -1e30, att)
        att -= att.max(-1, keepdims=True); att = np.exp(att)
        att /= att.sum(-1, keepdims=True)
        ao = (att @ v).transpose(1, 0, 2).reshape(seq, hidden)
        cap(p + 'attention.dense.weight', ao)
        ao = ao @ weights[p + 'attention.dense.weight'].T \
            + weights[p + 'attention.dense.bias']
        m = ln(h, weights[p + 'post_attention_layernorm.weight'],
               weights[p + 'post_attention_layernorm.bias'], eps)
        cap(p + 'mlp.dense_h_to_4h.weight', m)
        g = gelu(m @ weights[p + 'mlp.dense_h_to_4h.weight'].T
                 + weights[p + 'mlp.dense_h_to_4h.bias'])
        cap(p + 'mlp.dense_4h_to_h.weight', g)
        m = g @ weights[p + 'mlp.dense_4h_to_h.weight'].T \
            + weights[p + 'mlp.dense_4h_to_h.bias']
        h = h + ao + m
    h = ln(h, weights['gpt_neox.final_layer_norm.weight'],
           weights['gpt_neox.final_layer_norm.bias'], eps)
    return h @ weights['embed_out.weight'].T

def ppl(weights, ids, cfg):
    logits = forward(weights, ids, cfg)
    lp = logits[:-1] - logits[:-1].max(-1, keepdims=True)
    lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
    nll = -lp[np.arange(len(ids) - 1), ids[1:]].mean()
    return float(np.exp(nll)), float(nll)

def linear_names(cfg):
    return [f'gpt_neox.layers.{L}.{s}.weight'
            for L in range(cfg['num_hidden_layers']) for s in
            ('attention.query_key_value', 'attention.dense',
             'mlp.dense_h_to_4h', 'mlp.dense_4h_to_h')]

def run_variant(W, ids, cfg, moments, label, kind):
    names = linear_names(cfg)
    w2 = dict(W); t = time.perf_counter(); art = mse = cnt = 0
    for name in names:
        w = W[name]
        if kind == 'int4':
            rep = codec.quantize_int(w, 4); dec = F.decode_int(rep)
            art += rep.packed.nbytes + rep.scales.nbytes
        else:
            rep = codec.train_scaled_additive(
                w, 1, dim=2, group=128, moments=moments[name],
                moments_power=0.5, sample_size=SAMPLE_SIZE,
                iterations=ITERATIONS, init='kmeans++')
            dec = codec.decode_scaled_additive_reference(rep)
            art += rep.artifact_bytes
        w2[name] = dec; mse += float(((dec - w) ** 2).sum()); cnt += w.size
    enc = time.perf_counter() - t
    p, nll = ppl(w2, ids, cfg); del w2
    total_params = sum(v.size for v in W.values())
    row = dict(variant=label, ppl=p, nll=nll, encode_s=enc,
               artifact_mb=art / 1e6, bpw=art * 8 / cnt,
               weight_mse=mse / cnt, quantized_params=int(cnt),
               total_model_mb_fp16_rest=(art + (total_params - cnt) * 2) / 1e6)
    print(label, {k: (round(v, 4) if isinstance(v, float) else v)
                  for k, v in row.items()}, flush=True)
    return row

def kernel_bench(cfg, trials=9):
    hidden = cfg['hidden_size']; inter = cfg['intermediate_size']
    shapes = ((3 * hidden, hidden), (hidden, hidden),
              (inter, hidden), (hidden, inter))
    rng = np.random.default_rng(29); rows = []
    for shape in shapes:
        w = (rng.standard_normal(shape) * 0.02).astype(np.float32)
        reps = {'dim2-sqrt-hybrid': codec.train_scaled_additive(
                    w, 1, dim=2, group=min(128, shape[1]),
                    sample_size=8192, iterations=3, init='kmeans++'),
                'int4': codec.quantize_int(w, 4, group=min(128, shape[1]))}
        fns = {'dim2-sqrt-hybrid': codec.scaled_additive_kernel,
               'int4': codec.int_kernel}
        for batch in (1, 64) if shape == shapes[0] else (1,):
            x = rng.standard_normal((batch, shape[1])).astype(np.float32)
            for name, rep in reps.items():
                times = []
                for _ in range(trials):
                    t = time.perf_counter(); fns[name](x, rep)
                    times.append(time.perf_counter() - t)
                tracemalloc.start(); fns[name](x, rep)
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
                rows.append(dict(shape=list(shape), batch=batch, kernel=name,
                                 median_ms=float(np.median(times) * 1000),
                                 peak_mb=peak / 1e6))
            times = []
            for _ in range(trials):
                t = time.perf_counter(); x @ w.T
                times.append(time.perf_counter() - t)
            rows.append(dict(shape=list(shape), batch=batch,
                             kernel='fp32_dense',
                             median_ms=float(np.median(times) * 1000),
                             peak_mb=None))
    for r in rows:
        print('kernel', r, flush=True)
    return rows

def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

def smoke():
    rng = np.random.default_rng(0)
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
    ids = rng.integers(0, 97, 32)
    moments = {}; forward(W, ids, cfg, capture_moments=moments)
    assert len(moments) == 8
    p, nll = ppl(W, ids, cfg)
    assert math.isfinite(p) and p > 1
    return dict(smoke=True, ppl=p, nll=nll, moments=len(moments),
                kernels=kernel_bench(cfg, trials=3))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir'); ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--expected-size', type=int)
    ap.add_argument('--expected-sha256')
    ap.add_argument('--out-dir', default=str(Path(__file__).parent / 'results'))
    a = ap.parse_args(); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        result = smoke()
    else:
        if not a.model_dir:
            ap.error('--model-dir required (outside Git)')
        d = Path(a.model_dir)
        cfg = json.loads((d / 'config.json').read_text())
        W, size, digest = load_safetensors(
            d / 'model.safetensors', a.expected_size, a.expected_sha256)
        print('model', d, size, digest, cfg, flush=True)
        encode_text, decode_ids = F.make_tokenizer(
            json.loads((d / 'tokenizer.json').read_text()))
        ids = np.array(encode_text(F.EVAL)[:512])
        cal_ids = np.array(encode_text(F.CAL)[:512])
        assert decode_ids(list(ids)) == F.EVAL[:len(decode_ids(list(ids)))]
        moments = {}; forward(W, cal_ids, cfg, capture_moments=moments)
        p, nll = ppl(W, ids, cfg)
        print('FP16 ppl', p, 'nll', nll, flush=True)
        rows = [dict(variant='fp16', ppl=p, nll=nll),
                run_variant(W, ids, cfg, moments, 'int4', 'int4'),
                run_variant(W, ids, cfg, moments, 'dim2-sqrt', 'dim2')]
        result = dict(
            smoke=False, model='EleutherAI/pythia-410m-deduped',
            license=LICENSE, model_file_bytes=size, model_sha256=digest,
            config={k: cfg[k] for k in ('hidden_size', 'num_hidden_layers',
                    'num_attention_heads', 'intermediate_size', 'vocab_size',
                    'rotary_pct')},
            total_params=int(sum(v.size for v in W.values())),
            eval_tokens=int(len(ids)), cal_tokens=int(len(cal_ids)),
            variants=rows, kernels=kernel_bench(cfg), peak_rss_mb=rss_mb())
    (out / 'feature029.json').write_text(json.dumps(result, indent=2))
    lines = ['# Feature 029 results (Pythia-410m-deduped)', '']
    if not result.get('smoke'):
        lines += [f"- model {result['model']}, {result['license']}",
                  f"- file {result['model_file_bytes']} bytes sha256 {result['model_sha256']}",
                  f"- params {result['total_params']}, eval {result['eval_tokens']} / cal {result['cal_tokens']} tokens, peak RSS {result['peak_rss_mb']:.0f} MB", '']
    for r in result.get('variants', []):
        lines.append(f"- {r['variant']}: PPL {r['ppl']:.3f} NLL {r['nll']:.4f}"
                     + (f" bpw {r['bpw']:.3f} artifact {r['artifact_mb']:.2f} MB "
                        f"total-model {r['total_model_mb_fp16_rest']:.1f} MB "
                        f"encode {r['encode_s']:.1f} s mse {r['weight_mse']:.3e}"
                        if 'bpw' in r else ''))
    for r in result.get('kernels', []):
        lines.append(f"- kernel {r['kernel']} {r['shape']} batch {r['batch']}: "
                     f"{r['median_ms']:.2f} ms median, peak {r['peak_mb']} MB")
    (out / 'feature029.md').write_text("\n".join(lines) + "\n")
    print('wrote', out / 'feature029.json', out / 'feature029.md')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
