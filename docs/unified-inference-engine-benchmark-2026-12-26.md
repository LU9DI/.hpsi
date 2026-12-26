# HPSI Unified Inference Engine + benchmark integrado (proposta, 2026-12-26)

Estado: proposta a medir. Nenhum ganho alegado sem medição com pesos reais.
Candidata congelada: ADVANCE, ΔPPL 0,167% (1 janela, 2048 tokens), PPL baseline 3,2089 — subconjunto, não gate completo. Gate: compressão ≥3,50× (desenho 3,55×) + ΔPPL ≤+5%.

## Ideia
Integrar compressão, eficiência de tokens e velocidade numa arquitetura única, sem reescrever: decoder de tiles sob demanda (desquantizar só o tile e executar, sem materializar denso), KV paginado + adaptativo INT8, continuous batching real, embedding/LM-head streamed, prefix/contexto opcional, speculative decoding por último. Módulos existentes (qwen_kv_paged, qwen_cont_batch, qwen_embed, qwen_generate, qwen_memory_plan) têm evidência sintética/parcial — ganhos teóricos não se somam.

Prioridade: P0 execução direta dos pesos comprimidos + benchmark integrado; P1 KV paginado/adaptativo e batching real; P2 prefix cache e speculative.

## Benchmark integrado A–D (mesma configuração, prompts, limites, hardware)
A BF16/FP16 baseline · B HPSI/FP16 atual · C HPSI/KV INT8 adaptativo · D C + paged/batching.
Medir em todas: PPL e degradação por janela (≤5%), compressão, tokens entrada/saída/úteis por tarefa, TTFT, prefill e decode tok/s, latência, pico RAM/VRAM, tempo de descompressão/movimentação. Eficiência útil = tarefas corretas/(tokens×tempo).
Cota: triagem pequena → otimização só com gargalo concreto → validação final congelada. Sem GPU em funcionalidade sem teste CPU/equivalência numérica.
