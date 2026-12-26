# HPSI — tokens e velocidade como objetivos centrais
Tres objetivos inseparaveis: custo de representacao, custo por token, tokens/operacoes desnecessarios por tarefa.
## Preservar (ja existe no repo, maturidade declarada)
- Qwen Paged KV (`hpsi/qwen_kv_paged.py`): blocos KV compartilhados, opt-in, sem ganho real provado.
- Continuous batching (`hpsi/qwen_cont_batch.py`): decode priorizado, prefill limitado, experimental/sintetico.
- Streamed Embedding (`hpsi/qwen_embed.py`): linhas sob demanda, dedup, cache LRU, evidencia sintetica.
- Prefix cache, speculative, beam, latent KV, memory plan: idem, nao descartar.
## Cinco frentes
A eficiencia de tokens (prefixo/contexto reutilizado, tokenizer intacto); B decode (speculative verificado, kernels fundidos, KV/atencao); C prefill (chunked, cache prefixo, encode incremental); D concorrencia (batching, paged KV, scheduler adaptativo); E computacao (operar sobre compactado, precisao adaptativa, prefetch, RAM/SSD/GPU).
## Painel obrigatorio (painel.py)
PPL/qualidade, TTFT, prefill tok/s, decode tok/s, tokens uteis/tarefa, latencia total, memoria max, energia/token, compressao. Separar CPU/GPU/distribuido. Sintetico nunca vira claim real.
## Progressao
14B qualidade+encode/decode real; 30-34B cache/prefill/batching; 70B blocos/KV/throughput; 100-400B distribuicao; 1-1,2T MoE sob demanda. Otimizacao acompanha cada etapa, nao espera 70B.
