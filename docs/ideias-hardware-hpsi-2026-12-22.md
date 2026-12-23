# Ideia de hardware .hpsi — bloco de cálculo direto sobre pesos compactados

Registro de ideia em 2026-12-22, por ordem de Lucas. **Registro sem
promoção e sem prova**: nada aqui declara PASS, FINAL_GO ou vantagem
medida de hardware. Cada fase só libera a próxima com prova concreta.

## Tese em uma frase

Transformar o formato `.hpsi` (OWQ 0,5% + RVQ) de "software rodando em
GPU comum" em um bloco de hardware sob medida que calcula direto em
cima dos pesos compactados, cortando o vai-e-vem de memória que faz as
GPUs gastarem tanta energia e dinheiro.

## Estado honesto na data do registro

- OWQ 0,5% + RVQ hier4 venceu no proxy CPU: **4,2124 bpw / 3,798×**,
  dentro do teto de 4,25 bpw e acima do gate de compressão ≥3,50×.
- O gate real do 14B ainda **não** foi medido: falta PPL ≤ +5% em GPU,
  com `metrics.dense_bytes_materialized == 0` e manifesto limpo
  (`evidence_manifest/v1`, `dirty == false`).
- Kernel direto OWQ+RVQ existe em software com `dense=0` e testes
  locais; tok/s real em GPU ainda não foi medido (proxy CPU não é
  prova de velocidade).
- Direct Compute em software já tem peças registradas (otimizações
  rANS #152/#155 e a meta do kernel CUDA). Economia de contexto
  (KV-cache recentes + H2O) é hipótese separada, ainda sem prova
  própria neste registro.

## Como o bloco funcionaria (4 passos)

1. **Leitura curta**: em vez de puxar 16 bits por peso da memória, ler
   só ~4,21 bpw (~3,8× menos dados cruzando o fio).
2. **Conta principal sem descompactar**: a entrada passa pelo RHT
   (quase só somas e subtrações) e multiplica direto pelos valores de
   uma tabela RVQ minúscula guardada dentro do próprio bloco. Nada
   volta para a memória externa no meio.
3. **Via separada para os difíceis (OWQ 0,5%)**: só os 0,5% de pesos
   mais sensíveis passam por uma conta pequena em precisão maior e se
   somam no resultado final, protegendo a qualidade sem pesar o resto.
4. **Fluxo contínuo (dataflow)**: o resultado sai direto para a
   próxima etapa da rede (RMSNorm / SwiGLU / camada seguinte), sem
   salvar e reler rascunho na memória principal.

## Fases — cada uma só libera a próxima com prova

### Fase 0 — Software (onde estamos)

Provar o OWQ 0,5% + RVQ no Qwen2.5-14B (PPL ≤ +5%, ≥3,50×,
≤4,25 bpw) e medir um kernel CUDA real com
`dense_bytes_materialized == 0` e tok/s medido em GPU nomeada.
**Sem isso, não avançar para hardware.**

### Fase 1 — Simulador (custo zero)

Simulador em Python/C++ medindo bytes lidos, acessos locais, ciclos e
energia estimada (pJ/op), comparando FP16, INT4 e o bloco `.hpsi`
nas mesmas camadas e entradas. Gate pré-declarado antes de rodar:
vantagem mínima exigida em bytes/ciclos/energia estimada; se não
ganhar com folga, para aqui.

### Fase 2 — Protótipo em FPGA

Um único bloco (só as contas lineares `.hpsi`) em placa programável,
medindo velocidade e watts reais na tomada contra uma referência
declarada. Sem extrapolar para modelo inteiro a partir de um bloco.

### Fase 3 — Escala modular

Vários blocos lado a lado (chiplets/placas próprias) para modelos
maiores (30B–500B), controle na CPU e camada de software simples em
volta do formato `.hpsi`. Escala só depois das fases 0–2 provadas;
compressão layer-by-layer não elimina a necessidade de medir PPL e
tok/s do modelo final montado.

## Diferença para um plano genérico de "substituir GPUs"

Começa pequeno, resolve um gargalo real medido em software próprio e
cada fase só libera a próxima com prova concreta. Se a Fase 0 ou a
Fase 1 falhar, a ideia de hardware morre rápido e barato — o formato
`.hpsi` em software continua sendo o produto.
