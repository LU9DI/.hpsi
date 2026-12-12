# HPSI — Inventário de ideias mineradas e avaliação (2026-12-11)

Registro da mineração pedida pelo dono do projeto: todos os
repositórios têm ideias no GitHub, não só o Aurix. Fontes consultadas
em 2026-12-11 para `LU9DI/.hpsi`: issues, PRs (abertos, draft e
fechados), branches remotas e documentos de pesquisa/spec nas
branches e na `main`. Avaliação contra README, constituição Spec Kit
(`.specify/memory/constitution.md`) e o bloqueio D-15 G0 (fixture
canônico externo de 166.029.852 bytes indisponível; nada de fixture
sintético, nada que se aproxime do bloqueio sem especificação clara).

## O que a mineração encontrou

- **Issues:** nenhuma (abertas ou fechadas).
- **PRs abertos/draft:** nenhum. Fechados/mergeados: #1–#4
  (Features 001–005 e separação de pastas).
- **Branches remotas:** além das já mergeadas (004, 005, layout,
  001–003, CI), existem duas linhagens grandes **não mergeadas na
  main** e duas branches de auditoria documental:
  - `feat/hpsi-core-container` (650 commits à frente da main,
    último em 2026-11-10): implementação Rust anterior — crates
    `hpsi-format`/`hpsi-ops`, CLI, fuzzing, container RAW, VQ
    experimental, auditorias de readiness/licença/segurança.
  - `feat/hpsi-v0.2-p0-4-smollm2-t0` (771 commits à frente, último
    em 2026-12-09): evolução da linhagem Rust — roadmap v0.2,
    importador Safetensors (streaming), calibração por ativações,
    manifest v2/v3, kernel CPU de lookup por linhas (B2.1), safe
    loader, lazy digest, validação SmolLM2/GPT-NeoX e a longa trilha
    de auditorias D-15.
  - `audit/d15av-mobile` e `audit/d15av-mobile-g0-cloud`:
    recuperação documental D-15 com restrições. **Fora do escopo de
    implementação** enquanto o G0 não resolver; documentos
    reconstruídos não são fonte verificada.
- **Follow-ups nomeados nos converge da main:** lookup aditivo
  (feito, 005), escalas por grupo no VQ dim 4, rate–distortion em
  tensor real, quantização aditiva treinada conjuntamente.

Ou seja: as ideias do HPSI não estão em issues — estão nas branches
da linhagem Rust e nos converge reports da main (Python de
referência). Qualquer ideia portada da linhagem Rust precisa de
decisão do dono sobre a relação entre as duas linhagens (portar,
substituir ou manter a main como referência medida); não é decisão
que uma rodada de implementação deva tomar sozinha, e nada das
branches deve ser deletado ou mergeado em massa sem essa decisão.

## Avaliação das ideias

| Ideia | Origem | Viabilidade agora | Veredito |
|---|---|---|---|
| Escalas por grupo no VQ dim 4 | Converge 003/004/005 | Alta: sintético, testável, sem fixture, protocolo existente | **Implementada nesta rodada (Feature 006)** |
| Rate–distortion em tensor real | Converge 003/004/005; docs da linhagem Rust (real-checkpoint-evaluation) | Baixa agora: aproxima-se do bloqueio D-15 G0 sem especificação clara do tensor/fonte | Adiada até G0 ou especificação explícita do dono |
| Quantização aditiva treinada conjuntamente | Converge 003 | Média: sintético e testável, mas encode já custa 85–93 s e o ganho sobre INT4 é incerto | Próxima candidata após a 006 |
| Calibração ciente de ativações (momentos diagonais) | Branch v0.2 (`docs/activation-calibration.md`) | Média: na main dá para testar com ativações sintéticas correlacionadas; valor real exige ativações reais | Candidata futura; exige spec própria e cuidado para não virar claim real |
| Lookup por linhas (embedding) com leitura só dos blocos intersectados | Branch v0.2 (B2.1, medido em tabela real) | Média: portável para a main com dados sintéticos; relevante para agente local (embedding) | Candidata futura, depois de decisão sobre linhagens |
| Importador Safetensors / modelo real ponta a ponta | Branch v0.2 (roadmap v0.2, SmolLM2 T0) | Baixa agora: tensor real + decisão de linhagem | Adiada (ver `docs/vision-local-aurix.md`) |
| Codecs do formato (ZSTD_FRAME, HPSI_CODEBOOK_V1), manifest v3 | Branch v0.2 (roadmap/format-decoder-plan) | Baixa: mudança de formato exige versionamento/migração e decisão de linhagem | Adiada |
| Safe loader, lazy digest, fuzzing de parsers | Branch v0.2 (B2.5, B3.3, security plan) | Média: ideias de endurecimento portáveis ao container Python da main | Candidata futura de robustez, com spec |
| Layout de códigos transposto no artefato (evitar transpose por chamada) | Converge 004/005 (custo do transpose divulgado) | Alta: sintético, mesmo tamanho de artefato | Candidata futura de kernel |
| Escalas quantizadas (uint8 log) / grupo 512 como padrão | Derivada da Feature 006 | Alta, mas ganho medido das escalas foi pequeno | Só se tensor real justificar escalas |
| GPU, MoE, low-rank, outliers/resíduos seletivos | README (roadmap/direção) | Baixa agora: marcos posteriores do roadmap | Adiada conforme roadmap |

## Decisão desta rodada

A melhor próxima ideia implementável sem violar o G0, sem duplicar
trabalho mergeado e sem decidir sozinho o destino da linhagem Rust
era **escalas por grupo no VQ dim 4** — nomeada em três converge
reports, testável no protocolo existente e com veredito honesto
possível nos dois sentidos. Implementada como Feature 006
(`specs/006-group-scales-vq/`): erro cai pouco (−0,46% post-hoc,
−1,30% normalizado) por +6,25% de taxa em pesos sintéticos i.i.d. —
não paga a taxa aqui; valor em tensor real segue não medido.

Próximos passos recomendados, em ordem: (1) decisão do dono sobre a
relação main × linhagem Rust das branches; (2) quantização aditiva
conjunta ou layout transposto, ambos sintéticos; (3) tensor real só
com G0 resolvido ou especificação explícita.

## Atualização 2026-12-11 (continuação, branch do PR #7)

Implementadas a partir deste inventário, sem fixture G0, sem
decisão de linhagem e sem mudança de formato:

- **Layout de códigos transposto (metade em memória):** representação
  guarda buffer transposto contíguo; kernels lookup sem cópia por
  chamada, bytes do artefato idênticos. Layout *no artefato* segue
  decisão de formato/descritor (spec 007).
- **Quantização aditiva treinada conjuntamente (Feature 008):**
  descida por blocos centros+códigos com guarda de MSE; sintético
  512x512, MSE -3,03% (2 estágios) / -5,15% (4 estágios), mesma taxa.
- **Calibração ciente de ativações (Feature 009):** momentos
  diagonais, treino/encode VQ e aditivo ponderados, joint ponderado.
  Sintético com escalas heterogêneas: rel. L2 held-out cai muito na
  mesma taxa, MSE de pesos piora (troca reportada). Valor real segue
  exigindo ativações reais.
- **Fuzzing de parsers:** mutações estruturadas com CRC reparado +
  todas as truncagens como rede de regressão.
- **Safe loader (parte portável):** reader exige arquivo regular sem
  bloquear (FIFO/device rejeitados), `follow_symlinks=False`
  atômico, perfil `STRICT_LIMITS`, tetos opt-in de kernel
  (`KernelLimits`, Feature 010), writer com fsync de diretório,
  modos sãos e escrita em streaming. Lazy digest segue atrás de
  D1-D5 (spec 007).

Segue bloqueado/adiado, sem mudança: decisão main x linhagem Rust
(lookup por linhas, Safetensors, codecs/manifest do formato),
tensor real/rate-distortion real (G0), integridade/descritor
(D1-D5), CI/Workflows (permissão), escalas quantizadas (só se
tensor real justificar), GPU/MoE/low-rank/outliers (roadmap).

## Atualização 2026-12-11 (Feature 011)

- **Beam-search na codificação aditiva (Feature 011):** follow-up
  fora de escopo das specs 003/008, implementado sem fixture G0, sem
  decisão de linhagem e sem mudança de formato/taxa. Sintético
  512x512, mesma taxa: MSE -8,95% (2 estágios, beam 8) e -28,74%
  (4 estágios) vs guloso+refinamento, a 6,6x/8,3x o tempo de encode
  nesta VM; compõe com joint (008) e momentos (009). Detalhes e
  ressalvas em `specs/011-beam-additive-encode/converge.md`. Valor
  em tensor real e custo em 4096 seguem não medidos (G0).

## Atualização 2026-12-11 (Feature 012)

- **Beam no treino conjunto (Feature 012):** follow-up aberto do
  converge da 011, implementado sem fixture G0, sem decisão de
  linhagem e sem mudança de formato/taxa. Alternância beam ->
  reajuste de centroides para os códigos do beam -> beam, com guardas
  contra entrada e beam puro. Sintético 512x512, mesma taxa: MSE
  -4,96% (2 estágios) e -9,33% (4 estágios) vs beam puro, a ~3,0x/2,0x
  o tempo de encode do pipeline beam nesta VM; compõe com momentos
  (009). Benchmark em `benchmarks/feature012.py` +
  `benchmarks/results/feature012.md`; detalhes e ressalvas em
  `specs/012-beam-joint-additive/converge.md`. Valor em tensor real e
  custo em 4096 seguem não medidos (G0).

## Atualização 2026-12-11 (Feature 013)

- **Refinamento por pares / 2-opt (Feature 013):** lacuna das
  Features 003/008/011/012 (nenhuma reotimizava dois estágios ao
  mesmo tempo com centros fixos), implementado sem fixture G0, sem
  decisão de linhagem e sem mudança de formato/taxa. Sintético
  512x512, mesma taxa: MSE -0,14%/-0,71% sobre o beam e
  -0,18%/-0,48% sobre o beam-joint (2/4 estágios, shortlist 16),
  pelo passo mais barato da escada de encode; ponderado (009)
  -0,78%/-1,94%. Protótipos medidos e não escolhidos: beam no treino
  guloso por resíduo (pior em 512/4 estágios) e multi-restart de
  treino (ganho ~0,5-1% a 4x o treino, adiado). Benchmark em
  `benchmarks/feature013.py` + `benchmarks/results/feature013.md`;
  detalhes e ressalvas em `specs/013-pair-refinement/converge.md`.
  Valor em tensor real e custo em 4096 seguem não medidos (G0).

## Atualização 2026-12-11 (Feature 014)

- **Multi-restart de treino (Feature 014):** item aberto do converge
  da 013, implementado sem fixture G0, sem decisão de linhagem e sem
  mudança de formato/taxa. 4 restarts gulosos, finalista pela
  distorção gulosa, beam+par no baseline e no finalista com guarda
  (nunca pior que 1 restart). Sintético 512x512, mesma taxa: MSE
  -0,47% (2 estágios) e 0,00% (4 estágios, baseline venceu; seleção
  só gulosa teria piorado) a 2,2x/3,4x o encode; ponderado 256
  -1,37%/-0,57%. Como padrão não se paga nestes números; fica como
  opção guardada de encoder offline. Benchmark em
  `benchmarks/feature014.py` + `benchmarks/results/feature014.md`;
  detalhes e ressalvas em
  `specs/014-multirestart-training/converge.md`. Valor em tensor
  real e custo em 4096 seguem não medidos (G0).

## Atualização 2026-12-11 (Feature 015)

- **Refinamento triplo 3-opt (Feature 015):** item aberto dos
  converges 013/014, implementado sem fixture G0, sem decisão de
  linhagem e sem mudança de formato/taxa. Cada trinca de estágios
  reotimizada sobre shortlists (default 8) + incumbente, guarda por
  passe. Sintético 512x512, mesma taxa: MSE -0,11%/-0,38% sobre
  beam+par (3/4 estágios), onde um segundo passe de par ganha
  ≈0,00%/-0,01%; shortlist 12 prototipado -0,64% (4 estágios) a
  ~2,2x o tempo do passo; ponderado 256 -0,25%. Benchmark em
  `benchmarks/feature015.py` + `benchmarks/results/feature015.md`;
  detalhes e ressalvas em
  `specs/015-triple-refinement/converge.md`. Valor em tensor real e
  custo em 4096 seguem não medidos (G0).

## Atualização 2026-12-11 (Feature 016)

- **Triple-joint (Feature 016):** lacuna 012×015 — nenhum passo
  reajustava centros para códigos refinados por par/triplo.
  Alternância triplo → reajuste de centros → triplo, guardada,
  candidato só-reajuste avaliado, sem fixture G0, sem decisão de
  linhagem e sem mudança de formato/taxa. Sintético 512x512, mesma
  taxa: MSE -1,42%/-1,84% (3/4 estágios) sobre
  beam-joint+par+triplo8, onde triplo12 ganha -0,13%/-0,21%;
  só-reajuste prototipado -1,79% (4 estágios) em ~0,1 s; ponderado
  256 -4,60%. Shortlist adaptativa e 4-opt prototipados e não
  escolhidos (adaptativa ≈ triplo12 fixo; 4-opt abaixo do triplo8).
  Benchmark em `benchmarks/feature016.py` +
  `benchmarks/results/feature016.md`; detalhes e ressalvas em
  `specs/016-triple-joint/converge.md`. Valor em tensor real e
  custo em 4096 seguem não medidos (G0).

## Atualização 2026-12-11 (Features 017 e 018)

- **Shortlist adaptativa no triplo (Feature 017, PR #15):** item
  aberto do converge da 015; quartil de maior resíduo com shortlist
  larga pelo mesmo orçamento médio de candidatos. Sintético
  512x512, mesma taxa: MSE -0,19%/-0,57% sobre beam+par (3/4
  estágios) vs -0,11%/-0,38% do triplo fixo 8; adaptativo 6 empata
  o fixo 8 com ~30% dos candidatos. Detalhes em
  `specs/017-adaptive-shortlist/converge.md`.
- **Shortlist adaptativa no par (Feature 018):** item aberto do
  converge da 017, mesmo desenho no refinamento por pares (013).
  Sintético 512x512, mesma taxa: adaptativo 16 -0,03%/-0,08% de
  MSE sobre o par fixo 16 (3/4 estágios) pelo mesmo orçamento
  médio; adaptativo 12 fica a +0,02-0,04% do fixo 16 com ~57% dos
  candidatos. Benchmark em `benchmarks/feature018.py` +
  `benchmarks/results/feature018.md`; detalhes e ressalvas em
  `specs/018-adaptive-pair/converge.md`. Valor em tensor real e
  custo em 4096 seguem não medidos (G0).

## Atualização 2026-12-11 (Features 019 e 020)

- **Inicialização k-means++ (Feature 019, PR #17):** centros
  iniciais espalhados por D² sampling nos treinadores, default
  Forgy bit a bit. Sintético 512x512, mesma taxa: MSE
  -0,29%/-0,46% (2/4 estágios) nas mesmas iterações; metade das
  iterações não paga; held-out piora levemente. Detalhes em
  `specs/019-kmeanspp-init/converge.md`.
- **k-means++ no multi-restart (Feature 020):** item aberto do
  converge da 019; `init` repassado a todos os restarts da 014,
  guarda contra o mesmo init, default inalterado. Sintético
  512x512, mesma taxa: mr4 k-means++ -0,16%/-2,17% de MSE sobre
  mr4 Forgy (2/4 estágios); mr2 k-means++ empata mr4 nesta seed.
  Benchmark em `benchmarks/feature020.py` +
  `benchmarks/results/feature020.md`; detalhes e ressalvas em
  `specs/020-multirestart-kmeanspp/converge.md`. Valor em tensor
  real e custo em 4096 seguem não medidos (G0).

## Ideias pesquisadas 2026-12-11 (diretriz: pesquisar sem abrir mão do objetivo)

Objetivo que manda: runtime local verificável sobre dados
compactados, computação direta sem reconstrução densa oculta,
medição honesta. Ideias abaixo são candidatas subordinadas a isso;
nenhuma substitui o fixture do D-15 G0 nem autoriza claim real.

- **Inicialização ciente de saída / OA-EM:** literatura recente de
  quantização aditiva aponta a inicialização do codebook como
  gargalo dominante em taxa extrema e propõe EM ciente de saída com
  distância de Mahalanobis ponderada pela Hessiana das ativações
  (fonte: "Initialisation Determines the Basin: Efficient Codebook
  Optimisation for Extreme LLM Quantization",
  https://arxiv.org/pdf/2604.08118v1.pdf; base AQLM,
  https://arxiv.org/html/2401.06118). Para o HPSI: as Features
  019–021 atacam init com Forgy/k-means++/misto e momentos
  diagonais (009); o passo seguinte testável em sintético é
  covariância completa (não só diagonal) na atribuição/init, com
  ativações sintéticas correlacionadas rotuladas como sintéticas.
  Valor real exige ativações reais (G0/escopo do dono).
- **Diagnóstico de entropia de uso dos códigos:** VQ com restrição
  de entropia otimiza taxa junto da distorção (fonte: RDVQ,
  https://pith.science/paper/2604.10546). Para o HPSI, codificação
  entrópica dos códigos mudaria formato e acesso aleatório do
  kernel — decisão de formato, fora sem spec própria. O passo
  subordinado e seguro é só medir: entropia empírica e centros
  mortos por estágio nos benchmarks existentes, para saber se há
  taxa desperdiçada antes de propor qualquer formato.

## Atualização 2026-12-11 (Feature 021)

- **Init misto por restart (Feature 021):** item aberto do
  converge da 020; `init="mixed"` alterna Forgy/k-means++ entre
  restarts, guarda contra 1 restart Forgy, default inalterado.
  Sintético 512x512, mesma taxa: mr4 misto empata exatamente o mr4
  k-means++ (-0,16%/-2,17% de MSE sobre mr4 Forgy, 2/4 estágios),
  inclusive mr2 misto — nesta seed o vencedor já era k-means++
  entre os 2 primeiros restarts; diversidade não ganhou do puro
  aqui. Benchmark em `benchmarks/feature021.py` +
  `benchmarks/results/feature021.md`; detalhes e ressalvas em
  `specs/021-mixed-init-multirestart/converge.md`. Valor em tensor
  real e custo em 4096 seguem não medidos (G0).

## Atualização 2026-12-11 (Feature 022)

- **Beam-joint no pipeline final do multi-restart (Feature 022):**
  itens abertos dos converges 015–021 ("beam-joint por restart",
  "medir misto sob beam-joint"); `joint_passes` insere beam-joint
  (012) entre beam e par só em baseline+finalista, default 0
  reproduz a 021. Sintético 512x512, mesma taxa: mr4 misto joint1
  -3,26%/-5,44% de MSE sobre joint0 (2/4 estágios), held-out
  melhorando junto, encode maior; sob joint, misto empata Forgy
  em 2 estágios e fica -1,65% à frente em 4. Benchmark em
  `benchmarks/feature022.py` + `benchmarks/results/feature022.md`;
  detalhes e ressalvas em
  `specs/022-beam-joint-multirestart/converge.md`. Valor em tensor
  real e custo em 4096 seguem não medidos (G0).

## Atualização 2026-12-11 (Feature 023)

- **Diagnóstico de entropia de uso dos códigos (Feature 023):**
  ideia pesquisada acima executada como medição somente leitura
  (`code_usage_stats`), sem mudança de formato. Sintético
  512x512: uso quase uniforme (0 centros mortos, perplexidade
  222–253/256), desperdício 0,008 bits/peso em 2 estágios e
  0,046 em 4 (0,4–1,2% da taxa dos códigos), concentrado nos
  estágios tardios; codificação entrópica não paga formato com
  esta evidência. Benchmark em `benchmarks/feature023.py` +
  `benchmarks/results/feature023.md`; detalhes e ressalvas em
  `specs/023-code-usage-entropy/converge.md`. Entropia conjunta
  entre estágios e valor em tensor real seguem não medidos (G0).

## Atualização 2026-12-11 (Feature 024)

- **Fixture canônico D-15 G0 encontrado e tensor real medido
  (Feature 024):** a origem estava no D-15BE da branch
  `feat/hpsi-v0.2-p0-4-smollm2-t0` e no workflow da branch
  `audit/d15av-mobile-g0-cloud`: Pythia-70m-deduped @ `e93a9faa…`,
  166.029.852 bytes, SHA-256 `3da38833…`. Download verificado por
  tamanho+hash, manifesto regenerado byte-idêntico e 94 digests
  conferidos nesta VM; suítes Rust e G0-09 não executados aqui e
  **G0 segue não aprovado**. No tensor real
  `layers.3.mlp.dense_4h_to_h` (512×2048), aditivo vence INT na
  mesma taxa em MSE (−33,6% a ~2 bits/peso, −18,0% a ~4) com
  kernel sem denso (pico ~0,35 MB), mas kernel Python mais lento
  que INT/FP16 e encode de 55–138 s. Benchmark em
  `benchmarks/feature024.py` + `benchmarks/results/feature024.md`;
  detalhes em `specs/024-real-tensor-canonical-fixture/converge.md`.
  A afirmação anterior de fixture indisponível/sem origem vale só
  para o registro da `main` até esta feature.

## Atualização 2026-12-11 (Feature 025)

- **Triple-joint no pipeline final do multi-restart (Feature
  025):** item aberto do converge da 022; `triple_joint_passes`
  acrescenta triple-joint (016) depois do par só em
  baseline+finalista, default 0 reproduz a 022 bit a bit e, por
  ser último passo guardado, nunca piora vs triple0 (prometido).
  Sintético 512x512, mesma taxa: mr4 misto joint1 triple1
  −1,97%/−3,13% de MSE sobre triple0 (3/4 estágios), held-out
  melhorando junto; tempos de encode sob contenção, só ordem de
  grandeza. Benchmark em `benchmarks/feature025.py` +
  `benchmarks/results/feature025.md`; detalhes e ressalvas em
  `specs/025-triple-joint-multirestart/converge.md`. Valor no
  tensor real (024) e custo em 4096 seguem não medidos; G0 segue
  não aprovado.

## Atualização 2026-12-12 (Feature 026)

- **Entropia conjunta entre estágios adjacentes (Feature 026):**
  item aberto do converge da 023; `joint_code_usage_stats`
  somente leitura com MI plug-in, correção Miller–Madow sem clamp
  e baseline embaralhado no benchmark. Sintético 1024x1024: MI
  plug-in 0,44–0,51 bits/código é dominado pelo viés (baseline
  embaralhado 0,37–0,41; MM subcorrige no regime esparso);
  excesso crível 0,04–0,11 bits/código por par, ganho conjunto
  ~0,013/0,026 bits/peso (2/4 estágios, ~0,6% da taxa) antes de
  overhead — não paga formato nesta evidência. Benchmark em
  `benchmarks/feature026.py` + `benchmarks/results/feature026.md`;
  detalhes em `specs/026-joint-code-entropy/converge.md`.
  Triple-joint no tensor real (024), 4096 e G0 seguem abertos;
  G0 não aprovado.
