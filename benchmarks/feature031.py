"""Feature 031: >=1B evidence (Pythia-1.4b-deduped), streaming.

Same protocol as 029/030 (cal 512 / eval 512 disjoint texts from
feature027, all layer linears, dim2/1-stage moments^0.5 sample
32768 iter 10 group 128 vs INT4 group 128) on
EleutherAI/pythia-1.4b-deduped (Apache-2.0 per the Hugging Face
API; 1,414,647,808 params; model/tokenizer/artifacts outside
Git, shard sizes + SHA-256 recorded). The official safetensors
are F32 in 2 shards (5.66 GB): dense FP32 does not fit this
shared 7.8 GiB VM, so everything streams tensor-by-tensor via
mmap -- moments from a lazy dense forward (one linear at a
time), encode per kind saving the artifact and freeing reps
before the next kind, inference per variant in a subprocess
(greedy batch-1 KV-cache decode prompt 16 / 32 tokens, prefill
128, PPL-512 through the kernel, never dense-decoding a
compressed linear). Embeddings/head stay resident in FP16
(converted from F32, head applied in slabs) in both compressed
variants -- a declared deviation from 030's FP32, for RAM;
norms/biases FP32. Dense baseline is PPL-512 streaming only:
dense decode would re-read 4.8 GB of linears per token from the
page cache, so it is not measured (declared, not hidden).

Usage: python3 benchmarks/feature031.py --encode --model-dir DIR
           --artifact-dir DIR
       python3 benchmarks/feature031.py --run-all --model-dir DIR
           --artifact-dir DIR [--out-dir DIR]
       python3 benchmarks/feature031.py --smoke [--out-dir DIR]
"""
from __future__ import annotations
import argparse, gc, hashlib, json, math, os, resource, struct
import subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import feature027 as F
import feature029 as F29
import feature030 as F30
from hpsi import codec

MODEL = 'EleutherAI/pythia-1.4b-deduped'
LICENSE = 'Apache-2.0 (Hugging Face API, EleutherAI/pythia-1.4b-deduped)'
PROMPT_TOKENS, DECODE_TOKENS, PREFILL_TOKENS, EVAL_TOKENS = 16, 32, 128, 512
HEAD_SLAB = 4096

# -- streaming shard store ---------------------------------------------------

class ShardStore:
    """mmap access to sharded safetensors (F32/F16), one tensor
    copied at a time; the whole model is never materialized."""
    def __init__(self, model_dir):
        d = Path(model_dir)
        index = d / 'model.safetensors.index.json'
        if index.exists():
            self.weight_map = json.loads(index.read_text())['weight_map']
            shards = sorted(set(self.weight_map.values()))
        else:
            shards = ['model.safetensors']
            self.weight_map = None
        self.dir, self.headers, self.bases, self.mmaps = d, {}, {}, {}
        for shard in shards:
            with open(d / shard, 'rb') as fh:
                hl = struct.unpack('<Q', fh.read(8))[0]
                self.headers[shard] = json.loads(fh.read(hl))
            self.bases[shard] = 8 + hl
            self.mmaps[shard] = np.memmap(d / shard, dtype=np.uint8, mode='r')
        if self.weight_map is None:
            self.weight_map = {k: shards[0] for k in self.headers[shards[0]]
                               if k != '__metadata__'}

    def meta(self, name):
        return self.headers[self.weight_map[name]][name]

    def get(self, name, dtype=np.float32):
        shard = self.weight_map[name]
        meta = self.headers[shard][name]
        src = {'F32': '<f4', 'F16': '<f2'}[meta['dtype']]
        s, en = meta['data_offsets']
        base = self.bases[shard]
        return (np.frombuffer(self.mmaps[shard][base + s:base + en],
                              dtype=src).reshape(meta['shape'])
                .astype(dtype))

    def small_weights(self, cfg):
        """Norms/biases FP32 + embeddings/head FP16 (resident)."""
        W = {'gpt_neox.embed_in.weight':
             self.get('gpt_neox.embed_in.weight', np.float16),
             'embed_out.weight': self.get('embed_out.weight', np.float16),
             'gpt_neox.final_layer_norm.weight':
             self.get('gpt_neox.final_layer_norm.weight'),
             'gpt_neox.final_layer_norm.bias':
             self.get('gpt_neox.final_layer_norm.bias')}
        for L in range(cfg['num_hidden_layers']):
            p = f'gpt_neox.layers.{L}.'
            for s in ('input_layernorm.weight', 'input_layernorm.bias',
                      'post_attention_layernorm.weight',
                      'post_attention_layernorm.bias',
                      'attention.query_key_value.bias',
                      'attention.dense.bias', 'mlp.dense_h_to_4h.bias',
                      'mlp.dense_4h_to_h.bias'):
                W[p + s] = self.get(p + s)
        return W

    def shard_hashes(self):
        out = {}
        for shard in sorted(self.headers):
            h = hashlib.sha256()
            with open(self.dir / shard, 'rb') as fh:
                for chunk in iter(lambda: fh.read(1 << 23), b''):
                    h.update(chunk)
            out[shard] = dict(bytes=(self.dir / shard).stat().st_size,
                              sha256=h.hexdigest())
        return out

# -- forward with pluggable linear, FP16 embed/head --------------------------

def forward(ids, cfg, W, linear, cache=None, start_pos=0,
            capture_moments=None):
    hidden = cfg['hidden_size']; heads = cfg['num_attention_heads']
    head_dim = hidden // heads
    rotary_dim = int(head_dim * cfg.get('rotary_pct', 0.25))
    eps = cfg.get('layer_norm_eps', 1e-5)
    seq = len(ids)
    h = W['gpt_neox.embed_in.weight'][ids].astype(np.float32)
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
    def cap(name, a):
        if capture_moments is not None:
            capture_moments[name] = codec.diagonal_moments(a)
    new_cache = []
    for L in range(cfg['num_hidden_layers']):
        p = f'gpt_neox.layers.{L}.'
        a = F29.ln(h, W[p + 'input_layernorm.weight'],
                   W[p + 'input_layernorm.bias'], eps)
        cap(p + 'attention.query_key_value.weight', a)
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
            mask = np.triu(np.ones((seq, k.shape[1]), bool), 1 + start_pos)
            att = np.where(mask, np.float32(-1e30), att)
        att -= att.max(-1, keepdims=True); att = np.exp(att)
        att /= att.sum(-1, keepdims=True)
        ao = (att @ v).transpose(1, 0, 2).reshape(seq, hidden)
        cap(p + 'attention.dense.weight', ao)
        ao = linear(p + 'attention.dense.weight', ao)
        m = F29.ln(h, W[p + 'post_attention_layernorm.weight'],
                   W[p + 'post_attention_layernorm.bias'], eps)
        cap(p + 'mlp.dense_h_to_4h.weight', m)
        g = F29.gelu(linear(p + 'mlp.dense_h_to_4h.weight', m)).astype(np.float32)
        cap(p + 'mlp.dense_4h_to_h.weight', g)
        m = linear(p + 'mlp.dense_4h_to_h.weight', g)
        h = h + ao + m
    h = F29.ln(h, W['gpt_neox.final_layer_norm.weight'],
               W['gpt_neox.final_layer_norm.bias'], eps)
    head = W['embed_out.weight']
    logits = np.empty((seq, head.shape[0]), np.float32)
    for s in range(0, head.shape[0], HEAD_SLAB):
        logits[:, s:s + HEAD_SLAB] = \
            h @ head[s:s + HEAD_SLAB].astype(np.float32).T
    return (logits, new_cache) if cache is not None else logits

def make_linear(variant, W, reps=None, store=None, stats=None):
    def linear(name, x):
        x = np.ascontiguousarray(x, dtype=np.float32)
        if variant == 'dense':
            y = x @ store.get(name).T
        elif variant == 'int4':
            y = codec.int_kernel(x, reps[name])
        else:
            y = codec.scaled_additive_kernel(x, reps[name], stats)
        return y + W[name[:-len('.weight')] + '.bias']
    return linear

def greedy_decode(cfg, W, linear, prompt, n_tokens):
    cache = [None] * cfg['num_hidden_layers']
    t = time.perf_counter()
    logits, cache = forward(prompt, cfg, W, linear, cache, 0)
    prompt_s = time.perf_counter() - t
    out = []
    t = time.perf_counter()
    for i in range(n_tokens):
        nxt = int(np.argmax(logits[-1])); out.append(nxt)
        logits, cache = forward(np.array([nxt]), cfg, W, linear,
                                cache, len(prompt) + i)
    return out, prompt_s, time.perf_counter() - t

def ppl_of(logits, ids):
    total = 0.0
    for s in range(0, len(ids) - 1, 64):
        chunk = logits[s:min(s + 64, len(ids) - 1)]
        lp = chunk - chunk.max(-1, keepdims=True)
        lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
        total -= float(lp[np.arange(len(chunk)), ids[s + 1:s + 1 + len(chunk)]].sum())
    nll = total / (len(ids) - 1)
    return float(np.exp(nll)), nll

def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

def tokenizer(model_dir):
    return F.make_tokenizer(
        json.loads((Path(model_dir) / 'tokenizer.json').read_text()))

# -- encode (streaming, per kind) --------------------------------------------

def encode(model_dir, artifact_dir, sample_size=F29.SAMPLE_SIZE,
           iterations=F29.ITERATIONS):
    d = Path(model_dir)
    cfg = json.loads((d / 'config.json').read_text())
    store = ShardStore(d)
    W = store.small_weights(cfg)
    encode_text, _ = tokenizer(d)
    cal_ids = np.array(encode_text(F.CAL)[:512])
    moments = {}
    t = time.perf_counter()
    forward(cal_ids, cfg, W, make_linear('dense', W, store=store),
            capture_moments=moments)
    moments_s = time.perf_counter() - t
    print('moments_s', moments_s, flush=True)
    names = F29.linear_names(cfg)
    manifest = dict(model=MODEL, license=LICENSE,
                    shards=store.shard_hashes(), moments_s=moments_s,
                    encode_s={}, linears=[
                        dict(name=n, shape=list(store.meta(n)['shape']))
                        for n in names])
    out = Path(artifact_dir); out.mkdir(parents=True, exist_ok=True)
    for kind in ('int4', 'dim2'):
        # Stream reps into the .npz zip tensor-by-tensor (same
        # layout F30.load_artifact reads) so encode never holds
        # the whole 623 MB artifact in RAM.
        import zipfile
        t = time.perf_counter(); art = mse = cnt = 0
        with zipfile.ZipFile(out / f'{kind}.npz', 'w',
                             zipfile.ZIP_STORED) as zf:
            for i, name in enumerate(names):
                w = store.get(name)
                if kind == 'int4':
                    rep = codec.quantize_int(w, 4)
                    dec = F.decode_int(rep)
                    art += rep.packed.nbytes + rep.scales.nbytes
                    arrays = {f'{i}.packed': rep.packed,
                               f'{i}.scales': rep.scales}
                else:
                    rep = codec.train_scaled_additive(
                        w, 1, dim=2, group=128, moments=moments[name],
                        moments_power=0.5, sample_size=sample_size,
                        iterations=iterations, init='kmeans++')
                    dec = codec.decode_scaled_additive_reference(rep)
                    art += rep.artifact_bytes
                    arrays = {f'{i}.codes': np.ascontiguousarray(rep.codes),
                              f'{i}.codebooks': rep.codebooks,
                              f'{i}.scales': rep.scales}
                mse += float(((dec - w) ** 2).sum()); cnt += w.size
                for key, arr in arrays.items():
                    with zf.open(key + '.npy', 'w') as fh:
                        np.lib.format.write_array(fh, arr)
                del w, dec, rep, arrays
        manifest['encode_s'][kind] = time.perf_counter() - t
        manifest[f'{kind}_artifact_mb'] = art / 1e6
        manifest[f'{kind}_bpw'] = art * 8 / cnt
        manifest[f'{kind}_weight_mse'] = mse / cnt
        manifest['quantized_params'] = int(cnt)
        print(kind, 'encode_s', manifest['encode_s'][kind],
              'artifact_mb', art / 1e6, 'bpw', art * 8 / cnt, flush=True)
        gc.collect()
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print('wrote artifact', out, flush=True)
    return manifest

# -- inference subprocesses ----------------------------------------------------

def infer(variant, model_dir, artifact_dir):
    d = Path(model_dir)
    cfg = json.loads((d / 'config.json').read_text())
    store = ShardStore(d)
    W = store.small_weights(cfg)
    encode_text, decode_ids = tokenizer(d)
    eval_ids = np.array(encode_text(F.EVAL)[:EVAL_TOKENS])
    if variant == 'dense':
        t = time.perf_counter()
        logits = forward(eval_ids, cfg, W,
                         make_linear('dense', W, store=store))
        p, nll = ppl_of(logits, eval_ids)
        row = dict(variant='dense', ppl512=p, nll512=nll,
                   ppl512_s=time.perf_counter() - t,
                   peak_rss_mb=rss_mb(),
                   note='streaming PPL only; dense decode not measured')
        print('RESULT_JSON ' + json.dumps(row), flush=True)
        return row
    reps, _ = F30.load_artifact(artifact_dir, variant)
    stats = codec.KernelStats() if variant == 'dim2' else None
    linear = make_linear(variant, W, reps, stats=stats)
    prompt = eval_ids[:PROMPT_TOKENS]
    greedy_decode(cfg, W, linear, prompt[:4], 2)  # warmup
    generated, prompt_s, decode_s = greedy_decode(
        cfg, W, linear, prompt, DECODE_TOKENS)
    t = time.perf_counter()
    logits128 = forward(eval_ids[:PREFILL_TOKENS], cfg, W, linear)
    prefill_s = time.perf_counter() - t
    p128, _ = ppl_of(logits128, eval_ids[:PREFILL_TOKENS])
    t = time.perf_counter()
    logits = forward(eval_ids, cfg, W, linear)
    ppl_s = time.perf_counter() - t
    p, nll = ppl_of(logits, eval_ids)
    resident = sum(v.nbytes for v in W.values()) + sum(
        (r.artifact_bytes if variant == 'dim2'
         else r.packed.nbytes + r.scales.nbytes) for r in reps.values())
    row = dict(variant=variant, ppl512=p, nll512=nll, ppl512_s=ppl_s,
               ppl128=p128, decode_tokens=DECODE_TOKENS,
               decode_s=decode_s, decode_tok_s=DECODE_TOKENS / decode_s,
               ms_per_token=decode_s * 1000 / DECODE_TOKENS,
               prompt_tokens=PROMPT_TOKENS, prompt_s=prompt_s,
               prefill_tokens=PREFILL_TOKENS, prefill_s=prefill_s,
               prefill_tok_s=PREFILL_TOKENS / prefill_s,
               generated_ids=generated,
               generated_text=decode_ids(generated),
               resident_weight_mb=resident / 1e6, peak_rss_mb=rss_mb(),
               kernel_dense_bytes=(stats.dense_weight_bytes_materialized
                                   if stats else None),
               kernel_max_slab_bytes=(stats.max_decoded_slab_bytes
                                      if stats else None))
    print('RESULT_JSON ' + json.dumps(row), flush=True)
    return row

def run_all(model_dir, artifact_dir, out_dir):
    load_before = os.getloadavg(); rows = []
    for variant in ('dense', 'int4', 'dim2'):
        out = subprocess.run(
            [sys.executable, __file__, '--infer', variant,
             '--model-dir', model_dir, '--artifact-dir', artifact_dir],
            capture_output=True, text=True, timeout=7200)
        if out.returncode != 0:
            raise RuntimeError(f'{variant} failed:\n{out.stdout}\n{out.stderr}')
        line = [l for l in out.stdout.splitlines()
                if l.startswith('RESULT_JSON ')][-1]
        rows.append(json.loads(line[len('RESULT_JSON '):]))
        print(variant, rows[-1], flush=True)
        partial = Path(out_dir); partial.mkdir(parents=True, exist_ok=True)
        (partial / 'feature031-partial.json').write_text(
            json.dumps(rows, indent=2))
    manifest = json.loads((Path(artifact_dir) / 'manifest.json').read_text())
    result = dict(smoke=False, model=manifest['model'],
                  license=manifest['license'], shards=manifest['shards'],
                  moments_s=manifest['moments_s'],
                  encode_s=manifest['encode_s'],
                  quantized_params=manifest['quantized_params'],
                  artifact_mb={k: manifest[f'{k}_artifact_mb']
                               for k in ('int4', 'dim2')},
                  bpw={k: manifest[f'{k}_bpw'] for k in ('int4', 'dim2')},
                  weight_mse={k: manifest[f'{k}_weight_mse']
                              for k in ('int4', 'dim2')},
                  cpu_count=os.cpu_count(), loadavg_before=load_before,
                  loadavg_after=os.getloadavg(), variants=rows)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / 'feature031.json').write_text(json.dumps(result, indent=2))
    lines = ['# Feature 031 results (Pythia-1.4b-deduped, streaming)', '',
             f"- model {result['model']}, {result['license']}",
             f"- shards {result['shards']}",
             f"- moments {result['moments_s']:.1f} s, encode s "
             f"{result['encode_s']}, CPUs {result['cpu_count']}, loadavg "
             f"before {load_before} after {result['loadavg_after']} "
             '(shared VM; same-run ratios are the signal), numpy CPU, '
             'embeddings/head FP16 resident in compressed variants, '
             'dense = streaming PPL-512 only (decode not measured)', '']
    for r in rows:
        if r['variant'] == 'dense':
            lines.append(f"- dense: PPL512 {r['ppl512']:.3f} "
                         f"({r['ppl512_s']:.1f} s streaming) | peak RSS "
                         f"{r['peak_rss_mb']:.0f} MB")
        else:
            lines.append(
                f"- {r['variant']}: PPL512 {r['ppl512']:.3f} | decode "
                f"{r['decode_tok_s']:.2f} tok/s ({r['ms_per_token']:.0f} "
                f"ms/token, prompt {r['prompt_s'] * 1000:.0f} ms) | "
                f"prefill {r['prefill_tok_s']:.1f} tok/s | PPL128 "
                f"{r['ppl128']:.3f} | resident "
                f"{r['resident_weight_mb']:.0f} MB | peak RSS "
                f"{r['peak_rss_mb']:.0f} MB | artifact "
                f"{result['artifact_mb'][r['variant']]:.1f} MB bpw "
                f"{result['bpw'][r['variant']]:.3f}")
            lines.append(f"  generated: {r['generated_text']!r}")
    (out / 'feature031.md').write_text("\n".join(lines) + "\n")
    print('wrote', out / 'feature031.json')
    return result

# -- smoke ---------------------------------------------------------------------

def write_shard(path, tensors):
    header, blobs, offset = {}, [], 0
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr, dtype='<f4').tobytes()
        header[name] = dict(dtype='F32', shape=list(arr.shape),
                            data_offsets=[offset, offset + len(raw)])
        blobs.append(raw); offset += len(raw)
    hj = json.dumps(header).encode()
    Path(path).write_bytes(struct.pack('<Q', len(hj)) + hj + b''.join(blobs))

def smoke(tmp=None):
    import tempfile
    rng = np.random.default_rng(31)
    cfg = dict(hidden_size=128, num_attention_heads=4, num_hidden_layers=2,
               intermediate_size=256, vocab_size=97, rotary_pct=0.25,
               layer_norm_eps=1e-5)
    W = {'gpt_neox.embed_in.weight': rng.standard_normal((97, 128)).astype(np.float32) * 0.02,
         'embed_out.weight': rng.standard_normal((97, 128)).astype(np.float32) * 0.02,
         'gpt_neox.final_layer_norm.weight': np.ones(128, np.float32),
         'gpt_neox.final_layer_norm.bias': np.zeros(128, np.float32)}
    for L in range(2):
        p = f'gpt_neox.layers.{L}.'
        for s, shape in (('attention.query_key_value', (384, 128)),
                         ('attention.dense', (128, 128)),
                         ('mlp.dense_h_to_4h', (256, 128)),
                         ('mlp.dense_4h_to_h', (128, 256))):
            W[p + s + '.weight'] = rng.standard_normal(shape).astype(np.float32) * 0.02
            W[p + s + '.bias'] = np.zeros(shape[0], np.float32)
        for s in ('input_layernorm', 'post_attention_layernorm'):
            W[p + s + '.weight'] = np.ones(128, np.float32)
            W[p + s + '.bias'] = np.zeros(128, np.float32)
    ids = rng.integers(0, 97, 24)
    checks = {}
    with tempfile.TemporaryDirectory(dir=tmp) as td:
        d = Path(td)
        names = sorted(W)
        half = names[:len(names) // 2]
        write_shard(d / 'model-00001-of-00002.safetensors',
                    {k: W[k] for k in half})
        write_shard(d / 'model-00002-of-00002.safetensors',
                    {k: W[k] for k in names[len(half):]})
        (d / 'model.safetensors.index.json').write_text(json.dumps(dict(
            metadata={}, weight_map={
                k: ('model-00001-of-00002.safetensors' if k in half
                    else 'model-00002-of-00002.safetensors') for k in names})))
        store = ShardStore(d)
        for k in names:
            assert np.array_equal(store.get(k), W[k]), k
        checks['shard_store_roundtrip'] = True
        Wsmall = store.small_weights(cfg)
        assert Wsmall['embed_out.weight'].dtype == np.float16
        moments = {}
        forward(ids, cfg, Wsmall, make_linear('dense', Wsmall, store=store),
                capture_moments=moments)
        assert len(moments) == 8
        for kind in ('dim2', 'int4'):
            reps, Wdec = {}, dict(Wsmall)
            for name in F29.linear_names(cfg):
                if kind == 'dim2':
                    reps[name] = codec.train_scaled_additive(
                        W[name], 1, dim=2, group=128, moments=moments[name],
                        moments_power=0.5, sample_size=4096, iterations=3,
                        init='kmeans++')
                    Wdec[name] = codec.decode_scaled_additive_reference(reps[name])
                else:
                    reps[name] = codec.quantize_int(W[name], 4)
                    Wdec[name] = F.decode_int(reps[name])
            stats = codec.KernelStats() if kind == 'dim2' else None
            lin = make_linear(kind, Wsmall, reps, stats=stats)
            a = forward(ids, cfg, Wsmall, lin)
            b = forward(ids, cfg, Wdec,
                        lambda n, x: x @ Wdec[n].T + Wsmall[n[:-7] + '.bias'])
            checks[f'{kind}_kernel_vs_decode_maxdiff'] = \
                float(np.abs(a - b).max())
            assert checks[f'{kind}_kernel_vs_decode_maxdiff'] < 1e-4
            if stats is not None:
                assert stats.dense_weight_bytes_materialized == 0
            gen, _, _ = greedy_decode(cfg, Wsmall, lin, ids[:8], 8)
            seq = list(ids[:8]); ref = []
            for _ in range(8):
                ref.append(int(np.argmax(forward(np.array(seq), cfg, Wsmall, lin)[-1])))
                seq.append(ref[-1])
            assert gen == ref, (kind, gen, ref)
            checks[f'{kind}_kv_greedy_match'] = True
    return dict(smoke=True, checks=checks)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir'); ap.add_argument('--artifact-dir')
    ap.add_argument('--encode', action='store_true')
    ap.add_argument('--infer', choices=('dense', 'int4', 'dim2'))
    ap.add_argument('--run-all', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--out-dir', default=str(Path(__file__).parent / 'results'))
    a = ap.parse_args()
    if a.smoke:
        result = smoke()
        out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
        (out / 'feature031.json').write_text(json.dumps(result, indent=2))
        print('smoke ok', result)
    elif a.encode:
        encode(a.model_dir, a.artifact_dir)
    elif a.infer:
        infer(a.infer, a.model_dir, a.artifact_dir)
    elif a.run_all:
        run_all(a.model_dir, a.artifact_dir, a.out_dir)
    else:
        ap.error('one of --smoke/--encode/--infer/--run-all required')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
