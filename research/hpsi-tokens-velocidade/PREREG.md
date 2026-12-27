# Pre-registro
- Toda rodada reporta painel completo ou declara campo nao medido; nunca so PPL ou so velocidade.
- Claim de velocidade so com modelo real, mesmo hardware/protocolo, prefill e decode separados, TTFT incluido.
- Kill: otimizacao que melhora tok/s piorando PPL alem do gate, ou melhora PPL destruindo decode, nao entra.
- Speculative so com verificacao pelo modelo-alvo e taxa de aceitacao medida.
- Cache/prefixo so com hit-rate real medido; dedup embedding so se vencer direto em tempo real.
