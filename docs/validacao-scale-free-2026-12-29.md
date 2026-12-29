# HPSI validação scale-free (CPU, custo zero)
Veredito: PASS_SCALE_FREE. Gates pré-registrados no topo de validacao.py.
- G1 modelo virtual 1TB lógico/65.536 blocos, budget 256MiB: pico residente 16 blocos, dedup concorrente 1 fetch/64 threads, corrupção 1000/1000 rejeitada, oversize fail-closed, crash-recovery manifesto preservado.
- G2 MoE 128 experts cache16 200k eventos: zipf LRU .552 LFU .678 Belady .735; bursty LRU .766 LFU .326 Belady .900; localizado LRU .875 Belady .902; adversarial LRU/LFU 0.000 Belady .937 (política online colapsa, precisa adaptativa).
- G3 especulativo vocab32 60k/cenário: TV empírica .007-.008 (<.02), aceitação alta .849 baixa .342 idêntica 1.0; greedy paridade 10000/10000.
- G4 reuso rotulado 29/12: contexto -83,8% recall 100% (modelo pequeno), RTT50 17,57 vs 13,35 tok/s (hardware real), E2E combinado -62% (projeção/modelado).
Origem de cada número no evidence_manifest.json: sintetico|modelo_pequeno|hardware_real|projecao.
NÃO prova: desempenho 70B+ real, qualidade compressão em escala, compatibilidade universal, throughput E2E grande, representatividade de traces MoE reais.
## Rodada Gemini 1 (gates endurecidos)
- Manifesto fail-closed: 4/4 inválidos rejeitados (schema/origem ausente/origem inventada/nao_prova vazio).
- RSS físico budget 64MiB: delta ~47MiB (≤ budget+25%), SIGKILL durante escrita: manifesto íntegro versão preservada.
- MoE custo bytes ponderados, seletor shadow adaptativo (LRU/LFU/ARC/admissão, janela 2000, transição física paga): zipf +5,2%, bursty +23,8%, adversarial +88,0% vs melhor LRU/LFU; uniforme -0,4% e localizado -0,5% (sem ganho, declarado). Belady só referência.
- Especulativo vocab pequeno: só correção estatística (60k/cenário), sem extrapolar throughput.
## Rodada GPT 1 (cortes, sem simulador universal)
- Oráculo independente: 10k ops, hits implementação=referência=339, conjunto residente idêntico.
- 100 falhas injetadas (40 corrupção/30 oversize/30 fonte ausente): 0 aceitas indevidamente.
- IO físico 64MiB: write/read medidos via /proc/self/io, integridade SHA-256 OK (MiB/s no manifesto, hardware_real).
- G2: 1M eventos de traces no total, 10k sequências streaming equivalentes à referência.
- Manifesto: evidence_class por número + extrapolation.allowed=false (topo e por número), validador fail-closed.
