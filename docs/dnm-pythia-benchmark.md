# DNM: real Pythia adapter + RTT benchmark (edge/25/50)

Date: 28/12/2026. Module: `hpsi/memory/dnm_pythia.py`
(`PythiaForward`, custom safetensors parser + GPT-NeoX
NumPy forward, no torch/transformers, no downloads; fail-closed without
checkpoint/NumPy/wrong architecture). Connects the real checkpoint to
DNM v2's `RemoteForwardServer`/`RemoteForwardClient`
(exact speculative decoding via Gumbel with a shared seed, 1 RTT/burst).

## Measured end to end (local CPU, real weights)

Draft/target pair Pythia-70m -> Pythia-410m-deduped, Portuguese prompt of 27
tokens, K=8, 16 tokens generated, RTT injected via `sleep` on the
server (loopback). Three rounds identical in tokens (fixed seed):

| Injected RTT | wall | CPU e2e tok/s | tokens/burst | bursts |
|---:|---:|---:|---:|---:|
| 10 ms (edge) | 142,1 s | 0,113 | 2,0 | 8 |
| 25 ms | 138,8 s | 0,115 | 2,0 | 8 |
| 50 ms | 140,0 s | 0,114 | 2,0 | 8 |

Honest reading: on this machine CPU/NumPy compute rules
(target forward ~11 s/burst; telemetry `rtt_p50` includes
that forward). The injected RTT (10-50 ms) is invisible in wall time.
This proves the adapter with real weights and measures tokens/burst;
it is not product tok/s. Telemetry `alpha_empirical=0,17` is
accepted/proposed tokens (includes proposals after the rejection,
wasted); the number that enters the cycle is tokens/burst=2,0,
consistent with alpha~0,47 measured earlier for 70m->410m.

## Cycle projection (labeled, not a measurement)

`tok/s = tokens_por_rajada / (draft_s + RTT + verify_s)`, with
declared assumptions draft_s=20 ms/burst and verify_s=10 ms
(hypothetical remote GPU). Two pairs:

| RTT | 70m->410m (2,0 tok/burst measured) | 410m->1.4b (E[N]=3,41, alpha=0,722 measured 27/12) |
|---:|---:|---:|
| 10 ms (near edge) | 50,0 | 85,3 |
| 20 ms (edge) | 40,0 | 68,2 |
| 25 ms | 36,4 | 62,0 |
| 50 ms | 25,0 | 42,6 |

Conclusion: ~70 tok/s only appears in the strong pair (410m->1.4b) with
edge RTT<=20 ms; at RTT 25 ms it is ~62 and at 50 ms ~43 (profile
35-49 already recorded). A near edge helps, but does not replace alpha:
99 tok/s remains dead without alpha>=0,84 (earlier KILLs).

## Reproduce

```bash
python -m hpsi.memory.dnm_pythia \
  --draft /caminho/pythia-70m --target /caminho/pythia-410m-deduped \
  --prompt-tokens 34,5153,571,4204 --rtt-ms 10,25,50 \
  --max-tokens 16 --burst-k 8
```

Checkpoint = local directory with gpt_neox `config.json` +
`model*.safetensors`. Nothing is downloaded.
