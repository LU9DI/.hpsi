"""Feature 042: whole-model prefill (prompt 64) dense-chunk (041)
vs numpy lookup, real 410m artifact 033. 041 won per-shape at
batch64 but flagged: confirm whole-model before adopting. All 96
linears via NativeDense; embeddings/norms/biases/head untouched.
Interleaved rounds; logits argmax + max abs diff checked."""
import json, statistics, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import feature027 as F
import feature029 as F29
import feature030 as F30
from feature041 import NativeDense
from hpsi.codec import scaled_additive_lookup_kernel

def make_linears(W, reps):
    dense = {n: NativeDense(r) for n, r in reps.items()}
    def lin_numpy(name, x):
        return scaled_additive_lookup_kernel(
            np.ascontiguousarray(x, np.float32), reps[name]) \
            + W[name[:-7] + '.bias']
    def lin_dense(name, x):
        return dense[name](x) + W[name[:-7] + '.bias']
    return lin_numpy, lin_dense

def main(model_dir, artifact, rounds=2, prompt_tokens=64):
    d = Path(model_dir)
    cfg = json.loads((d / 'config.json').read_text())
    reps, _ = F30.load_artifact(artifact, 'dim2')
    W = F30.load_mmap(d / 'model.safetensors',
                      skip=F29.linear_names(cfg))
    encode_text, _ = F.make_tokenizer(
        json.loads((d / 'tokenizer.json').read_text()))
    prompt = np.array(encode_text(F.EVAL)[:prompt_tokens])
    fns = dict(zip(('numpy', 'dense'), make_linears(W, reps)))
    ts = {k: [] for k in fns}; logits = {}
    for _ in range(rounds):
        for k, lin in fns.items():
            t = time.perf_counter()
            logits[k] = F30.forward(prompt, cfg, W, lin)
            ts[k].append(time.perf_counter() - t)
            print(k, round(ts[k][-1], 2), flush=True)
    med = {k: statistics.median(v) for k, v in ts.items()}
    row = dict(prompt_tokens=prompt_tokens, rounds=rounds,
               linears=len(reps),
               numpy_s=med['numpy'], dense_s=med['dense'],
               numpy_tok_s=prompt_tokens / med['numpy'],
               dense_tok_s=prompt_tokens / med['dense'],
               speedup=med['numpy'] / med['dense'],
               argmax_match=bool(np.array_equal(
                   logits['numpy'].argmax(-1),
                   logits['dense'].argmax(-1))),
               logits_max_abs_diff=float(np.abs(
                   logits['numpy'] - logits['dense']).max()),
               times_s=ts)
    out = Path(__file__).parent / 'results' / 'feature042.json'
    out.write_text(json.dumps(row, indent=1))
    md = ['# Feature 042 results (whole-model prefill, 410m artifact 033)',
          '', f"Prompt {prompt_tokens}, {rounds} interleaved rounds, "
          'median; all 96 linears dense-chunk (041) vs numpy lookup; '
          'shared VM, ratio is the signal; G0 NOT approved.', '',
          f"- numpy: {med['numpy']:.2f} s ({row['numpy_tok_s']:.2f} tok/s)",
          f"- dense: {med['dense']:.2f} s ({row['dense_tok_s']:.2f} tok/s)",
          f"- speedup: {row['speedup']:.2f}x; argmax match (all "
          f"{prompt_tokens} positions): {row['argmax_match']}; "
          f"logits max abs diff {row['logits_max_abs_diff']:.2e}"]
    out.with_suffix('.md').write_text('\n'.join(md) + '\n')
    print(json.dumps(row))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
