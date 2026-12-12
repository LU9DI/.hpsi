"""Feature 032: fast encode without losing PPL (Pythia-410m).

Feature 031 left encode as the bottleneck: dim2 874 s + moments
789 s vs INT4 332 s on Pythia-1.4b, G0 not approved. This round
profiles where encode time goes (moments / k-means++ / Lloyd /
labelling / scale fit; 1 stage, so no refinement passes) and
optimizes the encoder side only, same representation/rate and
same protocol (cal 512 / eval 512 disjoint texts from
feature027, dim2/1-stage moments^0.5 sample 32768 iter 10 group
128): grid-shortlist labelling with exact rescore (declared
approximation, codec._weighted_labels_fast), broadcasting
instead of skinny matmuls, no matrix-sized weight tiles, fp32
group normalization, and a moments forward that pre-transposes
each linear once and skips the LM head (moments never needed
logits). Measured on Pythia-410m-deduped (model/artifact
outside Git): encode s vs Feature 030 (332 s), PPL-512 through
the kernel vs Feature 029 (dim2 3.842, INT4 4.285), same-run
A/B for labelling and for the moments forward on a cal-128
subset (shared VM: same-run ratios are the signal).

Usage: python3 benchmarks/feature032.py --smoke [--out-dir DIR]
       python3 benchmarks/feature032.py --run --model-dir DIR
           --artifact-dir DIR [--out-dir DIR]
"""
from __future__ import annotations
import argparse, gc, json, math, os, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import feature027 as F
import feature029 as F29
import feature030 as F30
import feature031 as F31
from hpsi import codec

MODEL = 'EleutherAI/pythia-410m-deduped'
HIST = dict(encode_dim2_s_030=332.14, encode_int4_s_030=96.95,
            ppl512_dim2_029=3.842, ppl512_int4_029=4.285,
            ppl128_dim2_030=28.021)


def labels_old_matmul(sub, weights, centers):
    """Pre-032 exact labelling (two skinny matmuls), for A/B."""
    labels = np.empty(sub.shape[0], dtype=np.int32)
    centers_sq_t = (centers ** 2).T
    for s in range(0, sub.shape[0], 16384):
        chunk, a = sub[s:s + 16384], weights[s:s + 16384]
        dist = a @ centers_sq_t - 2.0 * (a * chunk) @ centers.T
        labels[s:s + 16384] = np.argmin(dist, axis=1)
    return labels


def distortion(sub, weights, centers, labels):
    return float((weights * (sub - centers[labels]) ** 2).sum()
                 / len(sub))


def profile_shape(w, moments):
    """Stage timings for one linear; moments may be synthetic."""
    powered = moments ** 0.5
    powered = powered / powered.mean()
    t = {}
    t0 = time.perf_counter()
    wn = codec.normalize_groups(w, group=128, moments=powered)
    t['normalize'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    codebooks = codec.train_additive_codebooks_weighted(
        wn, powered, stages=1, dim=2, sample_size=F29.SAMPLE_SIZE,
        iterations=F29.ITERATIONS, init='kmeans++')
    t['train_codebook_kmeanspp_lloyd'] = time.perf_counter() - t0
    centers = codebooks[0].astype(np.float32)
    sub = wn.reshape(-1, 2)
    colw = powered.reshape(-1, 2).astype(np.float32)
    weights = np.tile(colw, (w.shape[0], 1))
    for name, fn in (('labels_old_matmul', labels_old_matmul),
                     ('labels_exact_bcast', codec._weighted_labels),
                     ('labels_fast_shortlist',
                      codec._weighted_labels_fast)):
        t0 = time.perf_counter()
        labels = fn(sub, weights, centers)
        t[name] = time.perf_counter() - t0
        t[name + '_distortion'] = distortion(sub, weights, centers,
                                             labels)
        if name == 'labels_exact_bcast':
            exact_labels = labels
        else:
            t[name + '_agree_exact'] = float(
                (labels == exact_labels).mean()) \
                if name == 'labels_fast_shortlist' else None
    t0 = time.perf_counter()
    rep = codec.encode_additive_weighted(wn, codebooks, powered, dim=2)
    t['encode_additive_weighted'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    srep = codec.fit_additive_group_scales(w, rep, group=128,
                                           moments=powered)
    t['fit_scales'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    dec = codec.decode_scaled_additive_reference(srep)
    t['decode_mse_bench_only'] = time.perf_counter() - t0
    t['weight_mse'] = float(((dec - w) ** 2).mean())
    return t


def moments_forward_fast(W, ids, cfg):
    """Calibration moments: pre-transposed linears, no LM head.

    Same math as F29.forward(capture_moments=...) up to fp32
    matmul reduction order; logits are never needed for moments.
    """
    hidden = cfg['hidden_size']; heads = cfg['num_attention_heads']
    head_dim = hidden // heads
    rotary_dim = int(head_dim * cfg.get('rotary_pct', 0.25))
    eps = cfg.get('layer_norm_eps', 1e-5)
    seq = len(ids)
    h = W['gpt_neox.embed_in.weight'][ids].copy()
    pos = np.arange(seq)
    inv_freq = 1.0 / (cfg.get('rotary_emb_base', 10000)
                      ** (np.arange(0, rotary_dim, 2) / rotary_dim))
    ang = np.outer(pos, inv_freq)
    emb = np.concatenate([ang, ang], axis=-1)
    cos, sin = np.cos(emb)[None], np.sin(emb)[None]
    mask = np.triu(np.ones((seq, seq), bool), 1)

    def rotary(x):
        xr, xp = x[..., :rotary_dim], x[..., rotary_dim:]
        half = rotary_dim // 2
        rot = np.concatenate([-xr[..., half:], xr[..., :half]], axis=-1)
        return np.concatenate([xr * cos + rot * sin, xp], axis=-1)

    moments = {}

    def linear(name, a):
        moments[name] = codec.diagonal_moments(a)
        wt = np.ascontiguousarray(W[name].T)
        return a @ wt + W[name[:-len('.weight')] + '.bias']

    for L in range(cfg['num_hidden_layers']):
        p = f'gpt_neox.layers.{L}.'
        a = F29.ln(h, W[p + 'input_layernorm.weight'],
                   W[p + 'input_layernorm.bias'], eps)
        qkv = linear(p + 'attention.query_key_value.weight', a)
        qkv = qkv.reshape(seq, heads, 3 * head_dim)
        q = rotary(qkv[:, :, :head_dim].transpose(1, 0, 2))
        k = rotary(qkv[:, :, head_dim:2 * head_dim].transpose(1, 0, 2))
        v = qkv[:, :, 2 * head_dim:].transpose(1, 0, 2)
        att = q @ k.transpose(0, 2, 1) / math.sqrt(head_dim)
        att = np.where(mask, -1e30, att)
        att -= att.max(-1, keepdims=True); att = np.exp(att)
        att /= att.sum(-1, keepdims=True)
        ao = (att @ v).transpose(1, 0, 2).reshape(seq, hidden)
        ao = linear(p + 'attention.dense.weight', ao)
        m = F29.ln(h, W[p + 'post_attention_layernorm.weight'],
                   W[p + 'post_attention_layernorm.bias'], eps)
        g = F29.gelu(linear(p + 'mlp.dense_h_to_4h.weight', m))
        m = linear(p + 'mlp.dense_4h_to_h.weight', g)
        h = h + ao + m
    return moments


def encode_and_profile(model_dir, artifact_dir, cal_tokens=512,
                       profile=True):
    d = Path(model_dir)
    cfg = json.loads((d / 'config.json').read_text())
    W, size, digest = F29.load_safetensors(d / 'model.safetensors')
    encode_text, _ = F.make_tokenizer(
        json.loads((d / 'tokenizer.json').read_text()))
    cal_ids = np.array(encode_text(F.CAL)[:cal_tokens])
    result = dict(model=MODEL, license=F29.LICENSE,
                  cal_tokens=cal_tokens,
                  model_file_bytes=size, model_sha256=digest,
                  cpu_count=os.cpu_count(),
                  loadavg_before=os.getloadavg(), historical=HIST)
    if profile:
        # Moments A/B on cal-128 (same run), then full cal fast.
        t0 = time.perf_counter()
        old_moments = {}
        F29.forward(W, cal_ids[:128], cfg, capture_moments=old_moments)
        result['moments_cal128_old_s'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        fast128 = moments_forward_fast(W, cal_ids[:128], cfg)
        result['moments_cal128_fast_s'] = time.perf_counter() - t0
        result['moments_cal128_max_rel_diff'] = float(max(
            np.abs(old_moments[n] - fast128[n]).max()
            / np.abs(old_moments[n]).max() for n in old_moments))
        del old_moments, fast128
        print('moments cal128 old/fast s',
              result['moments_cal128_old_s'],
              result['moments_cal128_fast_s'], flush=True)
    t0 = time.perf_counter()
    moments = moments_forward_fast(W, cal_ids, cfg)
    result['moments_fast_s'] = time.perf_counter() - t0
    if cal_tokens == 512:
        result['moments_cal512_fast_s'] = result['moments_fast_s']
    print('moments fast s', cal_tokens, result['moments_fast_s'],
          flush=True)
    # Profile on layer-12 shapes with real moments.
    result['profile_layer12'] = {}
    if not profile:
        result['profile_layer12'] = {}
    for suffix in (('attention.query_key_value', 'attention.dense',
                    'mlp.dense_h_to_4h', 'mlp.dense_4h_to_h')
                   if profile else ()):
        name = f'gpt_neox.layers.12.{suffix}.weight'
        result['profile_layer12'][name] = profile_shape(
            W[name], moments[name])
        print('profile', name, result['profile_layer12'][name],
              flush=True)
    # Full dim2 encode, protocol unchanged.
    names = F29.linear_names(cfg)
    reps, mse_sum, cnt = [], 0.0, 0
    t0 = time.perf_counter()
    for name in names:
        w = W[name]
        rep = codec.train_scaled_additive(
            w, 1, dim=2, group=128, moments=moments[name],
            moments_power=0.5, sample_size=F29.SAMPLE_SIZE,
            iterations=F29.ITERATIONS, init='kmeans++')
        dec = codec.decode_scaled_additive_reference(rep)
        mse_sum += float(((dec - w) ** 2).sum()); cnt += w.size
        reps.append((name, rep))
    result['encode_dim2_s'] = time.perf_counter() - t0
    result['encode_includes_decode_mse'] = True
    result['weight_mse'] = mse_sum / cnt
    result['quantized_params'] = int(cnt)
    art = sum(r.artifact_bytes for _, r in reps)
    result['artifact_mb'] = art / 1e6
    result['bpw'] = art * 8 / cnt
    manifest = dict(model=MODEL, license=F29.LICENSE,
                    model_file_bytes=size, model_sha256=digest,
                    encode_s=dict(dim2=result['encode_dim2_s']),
                    linears=[dict(name=n, shape=list(W[n].shape))
                             for n in names])
    F30.save_artifact(artifact_dir, {'dim2': reps}, manifest)
    result['loadavg_after_encode'] = os.getloadavg()
    print('encode_dim2_s', result['encode_dim2_s'], 'bpw',
          result['bpw'], 'mse', result['weight_mse'], flush=True)
    return result


def ppl_kernel(model_dir, artifact_dir):
    d = Path(model_dir)
    cfg = json.loads((d / 'config.json').read_text())
    names = F29.linear_names(cfg)
    reps, _ = F30.load_artifact(artifact_dir, 'dim2')
    W = F30.load_mmap(d / 'model.safetensors', skip=names)
    encode_text, _ = F.make_tokenizer(
        json.loads((d / 'tokenizer.json').read_text()))
    eval_ids = np.array(encode_text(F.EVAL)[:512])
    stats = codec.KernelStats()
    linear = F30.make_linear('dim2', W, reps, stats)
    t0 = time.perf_counter()
    logits = F30.forward(eval_ids, cfg, W, linear)
    ppl_s = time.perf_counter() - t0
    p512, nll512 = F31.ppl_of(logits, eval_ids)
    p128, _ = F31.ppl_of(logits[:128], eval_ids[:128])
    row = dict(ppl512=p512, nll512=nll512, ppl128=p128,
               ppl512_forward_s=ppl_s,
               kernel_dense_bytes=stats.dense_weight_bytes_materialized)
    print('RESULT_JSON ' + json.dumps(row), flush=True)
    return row


def run(model_dir, artifact_dir, out_dir, cal_tokens=512,
        tag='feature032'):
    result = encode_and_profile(model_dir, artifact_dir,
                                cal_tokens=cal_tokens,
                                profile=(cal_tokens == 512))
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / f'{tag}-partial.json').write_text(json.dumps(result, indent=2))
    gc.collect()
    proc = subprocess.run(
        [sys.executable, __file__, '--ppl', '--model-dir', model_dir,
         '--artifact-dir', artifact_dir],
        capture_output=True, text=True, timeout=7200)
    if proc.returncode != 0:
        raise RuntimeError(f'ppl failed:\n{proc.stdout}\n{proc.stderr}')
    line = [l for l in proc.stdout.splitlines()
            if l.startswith('RESULT_JSON ')][-1]
    result.update(json.loads(line[len('RESULT_JSON '):]))
    result['smoke'] = False
    result['loadavg_after'] = os.getloadavg()
    (out / f'{tag}.json').write_text(json.dumps(result, indent=2))
    if tag != 'feature032':
        print('wrote', out / f'{tag}.json')
        return result
    write_report(result, out_dir)
    return result

def write_report(result, out_dir):
    out = Path(out_dir)
    prof = result['profile_layer12']
    lines = [
        '# Feature 032 results (fast encode, Pythia-410m)', '',
        f"- model {MODEL}, {F29.LICENSE}",
        f"- CPUs {result['cpu_count']}, loadavg before "
        f"{result['loadavg_before']} after {result['loadavg_after']} "
        '(shared VM; same-run ratios are the signal), numpy CPU, '
        'cal/eval 512, dim2 moments^0.5 sample 32768 iter 10 '
        'group 128 (protocol unchanged)', '',
        f"- moments cal128: old {result['moments_cal128_old_s']:.1f} s "
        f"vs fast (pre-transpose + skip head) "
        f"{result['moments_cal128_fast_s']:.1f} s same-run, max rel "
        f"diff {result['moments_cal128_max_rel_diff']:.2e}; "
        f"moments cal512 fast {result['moments_cal512_fast_s']:.1f} s",
        f"- encode dim2 (incl. decode+MSE): "
        f"{result['encode_dim2_s']:.1f} s vs 030 historical "
        f"{HIST['encode_dim2_s_030']:.1f} s (INT4 030: "
        f"{HIST['encode_int4_s_030']:.1f} s, not re-measured)",
        f"- PPL512 kernel {result['ppl512']:.3f} vs 029 dim2 "
        f"{HIST['ppl512_dim2_029']:.3f} / INT4 "
        f"{HIST['ppl512_int4_029']:.3f}; PPL128 {result['ppl128']:.3f} "
        f"vs 030 {HIST['ppl128_dim2_030']:.3f}; artifact "
        f"{result['artifact_mb']:.1f} MB bpw {result['bpw']:.3f}, "
        f"weight MSE {result['weight_mse']:.3e}, kernel dense bytes "
        f"{result['kernel_dense_bytes']}", '',
        'Profile layer 12 (real moments), seconds:', '',
        '| linear | normalize | train kmeans++/Lloyd | labels old '
        'matmul | labels exact bcast | labels fast | fast agree | '
        'fit scales |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, t in prof.items():
        lines.append(
            f"| {name.split('.', 3)[-1]} | {t['normalize']:.3f} | "
            f"{t['train_codebook_kmeanspp_lloyd']:.3f} | "
            f"{t['labels_old_matmul']:.3f} | "
            f"{t['labels_exact_bcast']:.3f} | "
            f"{t['labels_fast_shortlist']:.3f} | "
            f"{t['labels_fast_shortlist_agree_exact']:.5f} | "
            f"{t['fit_scales']:.3f} |")
    (out / 'feature032.md').write_text("\n".join(lines) + "\n")
    print('wrote', out / 'feature032.json')


def smoke():
    rng = np.random.default_rng(32)
    checks = {}
    sub = rng.standard_normal((262144, 2)).astype(np.float32)
    weights = np.exp(rng.standard_normal((262144, 2)) * 0.5) \
        .astype(np.float32)
    centers = (rng.standard_normal((256, 2)) * 0.8).astype(np.float32)
    exact = codec._weighted_labels(sub, weights, centers)
    fast = codec._weighted_labels_fast(sub, weights, centers)
    checks['fast_agree_exact'] = float((exact == fast).mean())
    checks['fast_distortion_rel_delta'] = float(
        (distortion(sub, weights, centers, fast)
         - distortion(sub, weights, centers, exact))
        / distortion(sub, weights, centers, exact))
    assert checks['fast_agree_exact'] > 0.999
    assert checks['fast_distortion_rel_delta'] < 1e-3
    w = (rng.standard_normal((1024, 512)) * 0.02).astype(np.float32)
    moments = np.exp(rng.standard_normal(512) * 0.5)
    moments /= moments.mean()
    rep = codec.train_scaled_additive(
        w, 1, dim=2, group=128, moments=moments, moments_power=0.5,
        sample_size=8192, iterations=5, init='kmeans++')
    dec = codec.decode_scaled_additive_reference(rep)
    checks['train_mse'] = float(((dec - w) ** 2).mean())
    assert checks['train_mse'] < float((w ** 2).mean()) * 0.2
    prof = profile_shape(
        (rng.standard_normal((512, 1024)) * 0.02).astype(np.float32),
        np.exp(rng.standard_normal(1024) * 0.5))
    checks['profile_keys'] = sorted(prof)
    return dict(smoke=True, checks=checks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir'); ap.add_argument('--artifact-dir')
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--cal-tokens', type=int, default=512)
    ap.add_argument('--ppl', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--out-dir',
                    default=str(Path(__file__).parent / 'results'))
    a = ap.parse_args()
    if a.smoke:
        result = smoke()
        out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
        (out / 'feature032.json').write_text(json.dumps(result, indent=2))
        print('smoke ok', result)
    elif a.ppl:
        ppl_kernel(a.model_dir, a.artifact_dir)
    elif a.run:
        tag = 'feature032' if a.cal_tokens == 512 else \
            f'feature032-cal{a.cal_tokens}'
        run(a.model_dir, a.artifact_dir, a.out_dir,
            cal_tokens=a.cal_tokens, tag=tag)
    else:
        ap.error('one of --smoke/--run/--ppl required')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
