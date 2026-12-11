# HPSI — Visão: revolução para rodar localmente; integração com o Aurix

Direção registrada pelo dono do projeto em 2026-12-11: **o HPSI será
uma revolução para quem quer rodar localmente; se o Aurix der certo,
colocamos o HPSI nele.** Este documento registra essa direção e avalia
o caminho técnico **sem implementar integração prematura** e
respeitando o bloqueio D-15 G0. Nenhum número aqui é claim novo:
medições citadas são as dos artifacts em `benchmarks/results/`.

## Norte consolidado dos quatro projetos

Visão consolidada do dono (2026-12-11): **HPSI = dados, Zion = rede,
AEGIS = privacidade, Aurix = inteligência.** O HPSI é o runtime
verificável que executa operações diretamente sobre dados compactados
e estruturados, com localização hierárquica em blocos, importador
Safetensors e validação incorporada; aplicações possíveis incluem
tensores, modelos de IA, inferência com acesso seletivo e menos
memória. O desafio declarado do HPSI é **demonstrar vantagem prática
e correção** — não presumir nenhuma das duas.

Princípios comuns aos quatro projetos, que valem como norte aqui:

1. Verificação em vez de confiança cega.
2. Integridade e proveniência.
3. Independência entre execução e validação.
4. Resistência a falhas e a comportamentos incorretos.

E a distinção obrigatória de maturidade: **ideia concebida,
arquitetura documentada, protótipo implementado e capacidade
comprovada são níveis diferentes**; hipótese não é tecnologia pronta.
A semelhança conceitual entre os projetos **não** deve virar
arquitetura unificada prematuramente: cada projeto comprova as
próprias hipóteses, com testes e critérios específicos. Para o HPSI
hoje, honestamente:

| Componente | Nível atual |
|---|---|
| Container com blocos endereçáveis e integridade (main, Feature 001) | Protótipo implementado e testado |
| Kernels direct-compute/lookup sem reconstrução densa (Features 002–006) | Protótipo implementado, medido em sintético |
| Rate–distortion competitivo a ≈2 bits/peso | Capacidade comprovada **só** em pesos gaussianos sintéticos vs INT2 |
| Localização hierárquica em blocos, importador Safetensors, validação incorporada ampla | Arquitetura/protótipo na linhagem Rust das branches, não mergeada na main |
| Vantagem prática em modelo real local (qualidade, ms/token, memória) | Ideia/hipótese — não demonstrada |
| Integração com o Aurix | Ideia condicionada ("se o Aurix der certo") — nenhuma integração implementada

## O que um agente local CPU-only precisa de um formato de pesos

Um agente local (o Aurix, se der certo) rodando um modelo de
linguagem só em CPU tem três gargalos, nesta ordem prática:

1. **Memória e disco.** O modelo precisa caber na RAM da máquina do
   usuário e carregar rápido. É onde um container comprimido com
   acesso aleatório por bloco ajuda diretamente: pesos a ≈2
   bits/peso ocupam ~1/8 do FP16, e blocos independentes permitem
   ler só o necessário (ex.: linhas de embedding, experts) sem
   varrer o arquivo — direção já presente no container da Feature
   001 e, na linhagem Rust das branches, no lookup por linhas B2.1.
2. **Latência por token (batch 1).** Geração token a token é
   matvec, não matmul em lote: cada token lê praticamente todos os
   pesos ativos uma vez. O que importa é bytes lidos por token e
   custo de gather/decode por peso, não throughput de batch grande.
   Nossas medições de batch 1 (matriz única 4096×4096, NumPy, VM):
   VQ dim 4 lookup 29,21 ms (Feature 004), aditivo-2 lookup
   26,63 ms e aditivo-4 60,94 ms (Feature 005). Um modelo real tem
   dezenas de matrizes desse porte por camada e dezenas de camadas
   por token — ou seja, o kernel de referência em Python/NumPy está
   ordens de magnitude longe de tempo real de agente; ele prova a
   matemática e o formato, não a velocidade final.
3. **Qualidade.** Compressão que destrói perplexidade não serve,
   por menor que seja. Hoje só temos erro de saída em pesos
   gaussianos sintéticos (rel L2 0,31 a ≈2 bits/peso no VQ dim 4);
   isso **não** prevê perplexidade em modelo real, em nenhum dos
   sentidos.

## O que já existe a favor do caminho

- Container versionado com blocos endereçáveis e integridade
  (Feature 001) — a base de "ler só o bloco necessário".
- Kernels direct-compute sem reconstruir o tensor denso, com
  lookup exato mais rápido que o slab em todas as variantes medidas
  (Features 004/005) e escalas por grupo com custo de kernel
  pequeno (Feature 006).
- Rate–distortion competitivo a ≈2 bits/peso contra INT2 no
  sintético (Feature 003), com artefato medido byte a byte.
- Na linhagem Rust das branches (não mergeada): formato/ops em
  Rust, importador Safetensors, calibração por ativações e lookup
  por linhas — evidência de que o caminho nativo já foi explorado,
  pendente de decisão do dono sobre as linhagens (ver
  `docs/ideas-inventory-2026-12-11.md`).

## O que falta medir antes de qualquer integração

1. **Qualidade em tensor/modelo real** — perplexidade e erro por
   camada num modelo pequeno real, contra baselines fortes
   (GGUF/llama.cpp, INT4). Bloqueado na prática pelo D-15 G0 e pela
   falta de especificação do tensor/modelo; é o marco que decide se
   a representação presta, antes de qualquer otimização.
2. **Kernel nativo CPU batch 1** — Rust/C com SIMD, códigos em
   layout final (sem transpose por chamada), medindo ms/token e
   bytes lidos/token num modelo inteiro, não numa matriz. GPU é
   secundário para o caso "rodar localmente em qualquer máquina";
   CPU-only é o denominador comum, GPU entra depois se o Aurix
   precisar.
3. **Memória de pico e I/O** — RSS durante inferência, tempo de
   carga fria, comportamento com mmap/paginação quando o modelo não
   cabe folgado na RAM.
4. **Encode/conversão** — tempo e memória para converter um modelo
   real (hoje o encode aditivo sintético já custa 85–93 s por
   matriz 4096×4096); conversão precisa ser viável na máquina do
   usuário ou distribuída pronta.
5. **Interface de integração** — como o Aurix consumiria o HPSI:
   biblioteca com API de matvec/lookup por camada, ou processo
   servidor local. Decisão prematura agora; depende de 1–3.

## Marcos que destravam a integração (em ordem)

1. **G0 resolvido ou especificação explícita** do dono para o
   primeiro tensor/modelo real de avaliação.
2. **Rate–distortion real** medido e não desastroso vs INT4/GGUF em
   modelo pequeno (perplexidade registrada).
3. **Decisão de linhagem**: main Python de referência × linhagem
   Rust das branches — onde o runtime nativo vai viver.
4. **Kernel nativo batch 1** com ms/token e memória medidos num
   modelo inteiro pequeno, em hardware comum de usuário.
5. **Prova de agente**: o Aurix (se der certo) rodando um modelo
   via HPSI localmente, com latência/memória/qualidade registradas
   ponta a ponta. Só então integração vira produto, não aposta.

Até o marco 2, o trabalho correto é o que vem sendo feito: formato,
kernels e rate–distortion medidos com honestidade no sintético, sem
claim de revolução — a visão orienta a direção, a medição decide o
ritmo.
