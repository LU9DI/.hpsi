"""Feature 044: hybrid batch selector whole-model (410m 033).
043: decode batch1 native wins (1.20 vs dense 1.05 tok/s);
prefill16 dense wins (3.87 vs native 13.51 s); 041: dense wins
batch 8/64. Selector: batch<=1 -> native C, batch>1 -> dense-chunk.
Batch 2-7 crossover unmeasured; threshold is a parameter."""
import json, statistics, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import feature027 as F
import feature029 as F29
import feature030 as F30
from feature036 import Native
from feature041 import NativeDense

def choose(batch, threshold=1):
    return 'native' if batch <= threshold else 'dense'

def make_hybrid(W, reps, threshold=1):
    native = {n: Native(r) for n, r in reps.items()}
    dense = {n: NativeDense(r) for n, r in reps.items()}
    def lin(name, x):
        fn = native[name] if choose(x.shape[0], threshold) == 'native' \
            else dense[name]
        return fn(x) + W[name[:-7] + '.bias']
    return lin

def make_linears(W, reps):
    native = {n: Native(r) for n, r in reps.items()}
    dense = {n: NativeDense(r) for n, r in reps.items()}
    b = lambda name, y: y + W[name[:-7] + '.bias']
    return {'native': lambda n, x: b(n, native[n](x)),
            'dense': lambda n, x: b(n, dense[n](x)),
            'hybrid': make_hybrid(W, reps)}

def main(model_dir, artifact, rounds=2, prompt_tokens=16, n_tokens=8):
    d = Path(model_dir)
    cfg = json.loads((d / 'config.json').read_text())
    reps, _ = F30.load_artifact(artifact, 'dim2')
    W = F30.load_mmap(d / 'model.safetensors',
                      skip=F29.linear_names(cfg))
    encode_text, _ = F.make_tokenizer(
        json.loads((d / 'tokenizer.json').read_text()))
    prompt = np.array(encode_text(F.EVAL)[:prompt_tokens])
    fns = make_linears(W, reps)
    dec = {k: [] for k in fns}; pre = {k: [] for k in fns}; toks = {}
    for _ in range(rounds):
        for k, lin in fns.items():
            toks[k], p, s = F30.greedy_decode(cfg, W, lin, prompt, n_tokens)
            pre[k].append(p); dec[k].append(s)
            print(k, 'prefill', round(p, 2), 'decode', round(s, 2),
                  toks[k], flush=True)
    med = lambda v: statistics.median(v)
    row = dict(prompt_tokens=prompt_tokens, n_tokens=n_tokens,
               rounds=rounds, linears=len(reps), threshold=1,
               tokens=toks,
               tokens_match=bool(len({tuple(v) for v in toks.values()}) == 1),
               prefill_s_median={k: med(v) for k, v in pre.items()},
               decode_s_median={k: med(v) for k, v in dec.items()},
               total_s_median={k: med(pre[k]) + med(dec[k]) for k in fns},
               decode_tok_s={k: n_tokens / med(v) for k, v in dec.items()})
    out = Path(__file__).parent / 'results' / 'feature044.json'
    out.write_text(json.dumps(row, indent=1))
    md = ['# Feature 044 results (hybrid batch selector, 410m 033)', '',
          f"Prompt {prompt_tokens} (dense), {n_tokens} greedy decode "
          f"tokens batch1 (native), {rounds} interleaved rounds, "
          'median; shared VM, ratio is the signal; G0 NOT approved.', '']
    md += [f"- {k}: prefill {row['prefill_s_median'][k]:.2f} s + "
           f"decode {row['decode_s_median'][k]:.2f} s "
           f"({row['decode_tok_s'][k]:.2f} tok/s) = "
           f"total {row['total_s_median'][k]:.2f} s" for k in fns]
    md += ['', f"Tokens identical: {row['tokens_match']} {toks['hybrid']}"]
    out.with_suffix('.md').write_text('\n'.join(md) + '\n')
    print(json.dumps(row))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
