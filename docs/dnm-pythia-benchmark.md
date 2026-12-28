# DNM: adaptador Pythia real + benchmark RTT (edge/25/50)

Data: 28/12/2026. Modulo: `hpsi/memory/dnm_pythia.py`
(`PythiaForward`, parser safetensors proprio + forward GPT-NeoX
NumPy, sem torch/transformers, sem download; fail-closed sem
checkpoint/NumPy/arquitetura errada). Liga o checkpoint real ao
`RemoteForwardServer`/`RemoteForwardClient` do DNM v2
(speculative exato por Gumbel com seed compartilhada, 1 RTT/rajada).

## Medido fim-a-fim (CPU local, pesos reais)

Par draft Pythia-70m -> alvo Pythia-410m-deduped, prompt PT de 27
tokens, K=8, 16 tokens gerados, RTT injetado por `sleep` no
servidor (loopback). Tres rodadas identicas em tokens (seed fixa):

| RTT injetado | wall | tok/s CPU e2e | tokens/rajada | rajadas |
|---:|---:|---:|---:|---:|
| 10 ms (edge) | 142,1 s | 0,113 | 2,0 | 8 |
| 25 ms | 138,8 s | 0,115 | 2,0 | 8 |
| 50 ms | 140,0 s | 0,114 | 2,0 | 8 |

Leitura honesta: nesta maquina quem manda e o compute CPU/NumPy
(forward do alvo ~11 s/rajada; o `rtt_p50` da telemetria inclui
esse forward). O RTT injetado (10-50 ms) e invisivel no wall.
Isso prova o adaptador com pesos reais e mede tokens/rajada;
nao e tok/s de produto. `alpha_empirical=0,17` da telemetria e
aceitos/tokens-propostos (inclui propostas apos a rejeicao,
desperdicadas); o numero que entra no ciclo e tokens/rajada=2,0,
coerente com alpha~0,47 medido antes para 70m->410m.

## Projecao de ciclo (rotulada, nao medicao)

`tok/s = tokens_por_rajada / (draft_s + RTT + verify_s)`, com
premissas declaradas draft_s=20 ms/rajada e verify_s=10 ms
(GPU remota hipotetica). Dois pares:

| RTT | 70m->410m (2,0 tok/rajada medido) | 410m->1.4b (E[N]=3,41, alpha=0,722 medido 27/12) |
|---:|---:|---:|
| 10 ms (edge perto) | 50,0 | 85,3 |
| 20 ms (edge) | 40,0 | 68,2 |
| 25 ms | 36,4 | 62,0 |
| 50 ms | 25,0 | 42,6 |

Conclusao: ~70 tok/s so aparece no par forte (410m->1.4b) com
edge RTT<=20 ms; em RTT 25 ms fica ~62 e em 50 ms ~43 (perfil
35-49 ja registrado). Edge perto ajuda, mas nao substitui alpha:
99 tok/s segue morto sem alpha>=0,84 (KILLs anteriores).

## Reproduzir

```bash
python -m hpsi.memory.dnm_pythia \
  --draft /caminho/pythia-70m --target /caminho/pythia-410m-deduped \
  --prompt-tokens 34,5153,571,4204 --rtt-ms 10,25,50 \
  --max-tokens 16 --burst-k 8
```

Checkpoint = diretorio local com `config.json` gpt_neox +
`model*.safetensors`. Nada e baixado.
