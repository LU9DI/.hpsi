"""Feature 043: whole-model decode batch1 (KV cache, greedy)
dense-chunk (041) vs native C (036) vs numpy lookup, real 410m
artifact 033. 042 confirmed dense for prefill batch64; decode
batch1 was only per-shape. Prompt 16 prefill timed separately;
decode_s = 8 steady-state steps (030 greedy_decode)."""
import json, statistics, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import feature027 as F
import feature029 as F29
import feature030 as F30
from feature036 import Native
from feature041 import NativeDense
from hpsi.codec import scaled_additive_lookup_kernel

def make_linears(W, reps):
    native = {n: Native(r) for n, r in reps.items()}
    dense = {n: NativeDense(r) for n, r in reps.items()}
    def bias(name, y):
        return y + W[name[:-7] + '.bias']
    return {
        'numpy': lambda name, x: bias(name, scaled_additive_lookup_kernel(
            np.ascontiguousarray(x, np.float32), reps[name])),
        'native': lambda name, x: bias(name, native[name](x)),
        'dense': lambda name, x: bias(name, dense[name](x)),
    }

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
    med = {k: statistics.median(v) for k, v in dec.items()}
    row = dict(prompt_tokens=prompt_tokens, n_tokens=n_tokens,
               rounds=rounds, linears=len(reps),
               tokens=toks,
               tokens_match=bool(len({tuple(v) for v in toks.values()}) == 1),
               decode_s_median=med,
               decode_tok_s={k: n_tokens / v for k, v in med.items()},
               prefill_s_median={k: statistics.median(v)
                                 for k, v in pre.items()},
               decode_times_s=dec, prefill_times_s=pre,
               speedup_vs_numpy={k: med['numpy'] / v
                                 for k, v in med.items()})
    out = Path(__file__).parent / 'results' / 'feature043.json'
    out.write_text(json.dumps(row, indent=1))
    md = ['# Feature 043 results (whole-model decode batch1, 410m 033)',
          '', f"Prompt {prompt_tokens}, {n_tokens} greedy tokens, "
          f"{rounds} interleaved rounds, median; 96 linears; prefill "
          'timed separately; shared VM, ratio is the signal; '
          'G0 NOT approved.', '']
    md += [f"- {k}: decode {med[k]:.2f} s "
           f"({row['decode_tok_s'][k]:.2f} tok/s, "
           f"{row['speedup_vs_numpy'][k]:.2f}x vs numpy), "
           f"prefill16 {row['prefill_s_median'][k]:.2f} s"
           for k in fns]
    md += ['', f"Tokens identical across variants: "
           f"{row['tokens_match']} {toks['numpy']}"]
    out.with_suffix('.md').write_text('\n'.join(md) + '\n')
    print(json.dumps(row))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
