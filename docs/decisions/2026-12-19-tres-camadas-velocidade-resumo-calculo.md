# HPSI — três camadas de velocidade: resumo fora, cálculo dentro, especulação e sketch no KV

Data: 2026-12-19. Decisão de Lucas: guardar todas estas ideias no GitHub.
Estado: desenho e gates registrados. Nada aqui é claim de velocidade medida
em modelo real; números citados são medições já feitas ou tetos teóricos
declarados como hipótese. Regra de ouro: fechar a PPL do 14B
(≤ +5% cada janela e agregado, compressão ≥ 3,50×) antes de congelar o
layout do kernel, para não otimizar um formato de bloco que ainda muda.

## Ideia central original

- Fórmula/cálculo dentro do bloco: o payload comprimido gera os valores
  por cálculo, sem reconstruir tensor denso (`dense_bytes_materialized = 0`).
- Resumo fora do bloco: sketch pequeno por bloco permite pontuar só os
  resumos, abrir poucos candidatos e reordenar exato. Medido no 14B:
  precision@10 1,000, overhead ~0,009–0,010%, blocos abertos 0,21%.
- Aceleração real exige kernel que calcula direto do comprimido.
  Medir geração depois de descomprimir (empate ~7,5 tok/s no Kaggle T4)
  não prova velocidade; só prova que a qualidade sobrevive.

## Camada 1 — kernel direto (corta o gargalo de banda)

Decode de 1 token é limitado por banda de memória, não por FLOPs.
Desenho estilo Marlin/LUT-GEMM:

- Ler o bloco comprimido uma vez, desempacotar em registrador/shared
  memory, aplicar escala/zero e alimentar o MMA sem materializar FP16.
- Repack offline único no load: permutar pesos e escalas para a ordem
  dos fragmentos do tensor core; intercalar gate/up; concatenar QKV e
  gate+up em um GEMM por camada.
- Dispatch por regime: GEMV com loads vetorizados e split-K para batch
  mínimo; tile tipo Marlin para batch intermediário; GEMM agrupado para
  prefill. Um kernel só não serve aos dois regimes.
- Fusões: RMSNorm + quantização de ativação, SiLU×mul, residual e bias
  dentro do kernel; CUDA Graphs contra overhead de lançamento.
- Dequantização barata: conversão INT4→FP16 por truque de bits
  (LOP3/magic number), escalas pré-transpostas em registradores,
  simétrico quando a PPL permitir (elimina leitura/subtração do zero).
- Atacar o resto: lm_head/embeddings e KV-cache quantizado
  (FP8/INT8 + FlashDecoding) para contexto longo não virar gargalo.
- Layout físico em dois streams (SoA): metadados (escalas, zeros,
  flags, hierarquia superbloco→bloco) separados do payload INT4,
  alinhados 16/32/64 B, com prefetch do próximo bloco. Não intercalar
  header+payload quebrando alinhamento.
- Cálculo fatorado: Σ w_i·x_i = (d·s_j)·Σ q_i·x_i − (d_min·m_j)·Σ x_i,
  com Σx_i e quantização dinâmica da ativação calculados uma vez por
  vetor e reusados por todas as linhas. Dot inteiro INT8×INT4 em
  registrador; LUT em registrador decodifica 32 pesos em ~1 ciclo.
- Formatos candidatos no mesmo orçamento de bits (~4,50 bpw = 3,556×):
  hierarquia tipo Q4_K (superbloco 256, sub-blocos 32, escalas 6-bit);
  codebook 16 níveis tipo IQ4 (4,25 bpw, libera 0,25 bpw para precisão
  mista); g64 + ~6,25% canais quentes INT8. Avaliar um de cada vez,
  mesmas janelas, sem afrouxar o gate.

### Alerta de hardware T4

A T4 é Turing (sm_75): não tem `cp.async` (Ampere+) que o Marlin
original usa. Software pipelining manual: intercalar `ld.global` em
registrador com o cálculo para esconder latência de DRAM. Em contexto
longo, fundir RoPE + atenção direto no KV-cache quantizado.

Números honestos: teto teórico ~3,4–3,76× em batch pequeno;
85–90% de banda efetiva e 20–26 tok/s são teto otimista para sm_75.
Primeiro marco honesto: ≥ 1,5× tok/s real contra baseline justo na
própria T4 (cuBLAS FP16 limpo, não eager lento), 60–75% de banda
efetiva (~14–20 tok/s), contando attention, norms e lm_head no tempo.

## Camada 2 — especulação exata (fura o teto de banda)

Mesmo o melhor kernel bate no muro de banda. Para furar:

- Decodificação especulativa leve: n-gram/lookup de prefixo, Eagle ou
  drafter estilo DFlash; ou self-speculation (rascunho rápido pulando
  blocos frios). Ler os pesos comprimidos uma vez e verificar 4–8
  tokens em paralelo multiplica tok/s efetivos sem mexer nos bits.
- Verificação exata: não degrada qualidade por construção. Em
  código/agente a taxa de aceitação tende a ser alta — medir em tarefa
  real, não assumir.
- Pular blocos em runtime usando o próprio sketch: descartar blocos de
  baixa contribuição na ativação antes de ler o payload reduz bytes
  lidos da VRAM e fura o limite denso, desde que passe no gate de PPL.

## Camada 3 — sketch no contexto e KV-cache

Reaproveitar o resumo fora do bloco além dos pesos: selecionar só os
blocos relevantes do histórico/KV, economizando tokens e tempo de
prefill. Aposta agressiva: ciclo único no container — stream alinhado
de sketch + payload onde o sketch guia o rascunho rápido e a poda de
KV, e o kernel direto verifica em paralelo com os pesos cheios.

### Sketch32 medido — sinal forte com limite claro

- Regime estreito (200 mil blocos): sketch32 int8 recall@10 0,995,
  8,2× mais rápido que busca exata, metade dos bytes do sketch64
  (32 vs 64/bloco). Sketch64: recall 1,000, 3,9×. Dois níveis:
  44,9× mas recall 0,14 — reprovado, não adotar.
- Cauda longa (200 mil blocos, 1.000 centroides Zipf): recall@10 com
  2.000 candidatos — cluster raro 0,9995; entre clusters 0,833;
  head frequente 0,674; outlier_dim 0,633; ruído pesado 0,622;
  sinal fraco 0,272. Nem 5.000 candidatos salva (máx. 0,904 fora da
  cauda rara). Causa: cluster denso tem milhares de quase-empates e o
  sketch32 não distingue o top-10.
- Custo de falsos positivos incluído não é o gargalo: tempo total
  scan+gather/rerank 16,4–19,3× mais rápido que exato em lote;
  o scan do sketch domina os bytes, não os falsos positivos.
- Conclusão: arquitetura só fecha adaptativa — dimensão do sketch e
  número de candidatos guiados pelo gap de score, com fallback para
  sketch maior/exato quando a margem é pequena. Sketch32 fixo, não.
  Em N pequeno, busca exata ainda vence; resumo ganha em escala.

## Conta de tempo — condição para 1h virar ~10 min

Se as três camadas funcionarem juntas: kernel direto (~2,5×) ×
especulação exata (~2×) ≈ 5× na inferência (1h → ~12 min), e o sketch
podando KV/contexto empurra para baixo de 10 min. Condição clara: a
maior parte da hora precisa ser inferência. Se metade for build, rede,
CI ou ferramentas, nem GPU infinita baixa de 30 min. Medir onde o
tempo realmente vai antes de cravar meta.

## Gates separados, nesta ordem

1. PPL do 14B ≤ +5% (cada janela e agregado), compressão ≥ 3,50×.
   Estado em 2026-12-19: 7B aprovado (3,878×, +1,04% agregado);
   14B ainda não passou — melhor resultado GPTQ intra-bloco32
   +9,26% agregado, pior janela +18,13%, compressão 3,5523×;
   had32 sozinho não ajudou (+13,66%); INT3 morto (+19,67%).
   Próxima alavanca registrada: calibração multi-domínio + act-order;
   depois MagR, Qronos, proteger camadas sensíveis, precisão mista.
   Muse Glimmer 30B só depois do 14B passar e com decisão do Lucas.
2. Kernel direto na T4 ≥ 1,5× tok/s real, 60–75% da banda efetiva,
   PPL idêntica (kernel não muda a matemática; delta = bug de layout).
3. Especulação exata: PPL idêntica, taxa de aceitação medida em
   tarefa real.
4. Sketch no KV/contexto: tokens cortados vs qualidade em contexto
   longo, com desenho adaptativo por gap de score.

## O que matar / não fazer

- Layout com metadado dentro do bloco quebrando alinhamento.
- Qualquer `dense_bytes_materialized > 0` no caminho de inferência.
- Congelar layout de kernel antes da PPL fechar.
- Sketch32 fixo sem fallback; dois níveis com recall 0,14.
- Claim de velocidade a partir de medição pós-descompressão ou de
  baseline eager lento; teto teórico apresentado como resultado.
- Otimizar prefill/T-MAC completo antes do decode passar no gate.

## Origem das ideias

Desenho de Lucas (fórmula dentro do bloco, resumo fora, empilhar as
três camadas, gates separados), medições locais sketch32/cauda longa,
e pesquisa consultada a Gemini e GPT em 2026-12-19 (Marlin, Machete,
LUT-GEMM, T-MAC, Q4_K/IQ4 do llama.cpp, QuaRot, DuQuant, SpinQuant,
DartQuant, MagR, Qronos, AWQ, OWQ, MixLLM, especulação n-gram/Eagle/
DFlash). Ideias externas são hipóteses a validar em código e medição,
não resultados.
