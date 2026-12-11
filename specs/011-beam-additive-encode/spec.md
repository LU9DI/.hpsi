# Feature 011 — Beam-search additive encoding

Origem: follow-up nomeado fora de escopo na Feature 008 ("Beam-search
AQ") e na Feature 003 ("beam-search AQ codebook learning"). Sem
fixture real (D-15 G0 continua bloqueado; nenhum fixture sintético
substitui esse gate), sem mudança de formato, sem decisão D1–D5
(Feature 007 intocada), sem decisão de linhagem: a representação é
exatamente a das Features 003/005 (`AdditiveRepresentation`, mesmos
stages/K/dim e contagem de bytes), os codebooks são os já treinados
pelos caminhos existentes e os kernels não mudam.

## Problema

A codificação aditiva atual é gulosa por estágio: o código do estágio
`s` é o centro mais próximo do resíduo dos estágios anteriores, e o
refinamento por coordenadas (2 passes) só troca um código por vez.
Um prefixo localmente ótimo pode bloquear combinações melhores dos
estágios seguintes, e o refinamento não sai de mínimos locais que
exigiriam trocar dois códigos ao mesmo tempo. Beam search mantém os
`beam_width` melhores prefixos parciais por subvetor a cada estágio,
expandindo todos os `K` centros do estágio seguinte e podando pelo
erro parcial — busca mais larga sobre a mesma taxa.

## Requisitos

- FR-001: `encode_additive_beam(w, codebooks16, dim=8, beam_width=8,
  refinement_passes=2, moments=None)` codifica cada subvetor por beam
  search estágio a estágio: expande cada estado do beam por todos os
  `K` centros do estágio, pontua pelo erro quadrático parcial do
  prefixo (ponderado por `moments` quando dado, critério da Feature
  009) e mantém os `beam_width` menores. Sobreviventes ordenados
  por (erro, estado pai, código); empates exatos de erro na fronteira
  da partição podem trocar sobreviventes de mesma distorção —
  determinístico na mesma plataforma, sem efeito na guarda FR-003.
- FR-002: Após o último estágio, o melhor estado passa pelo mesmo
  refinamento por coordenadas de `encode_additive` /
  `encode_additive_weighted` (`refinement_passes`, padrão 2), que
  nunca aumenta a distorção do objetivo escolhido.
- FR-003 (guarda): a distorção medida do candidato (MSE de pesos, ou
  distorção ponderada com `moments`) nunca é pior que a da
  codificação gulosa correspondente com os mesmos codebooks e
  passes: se for, retorna a gulosa. Beam com poda não garante por si
  só vencer o ótimo local guloso+refinamento; a guarda garante.
- FR-004: Taxa inalterada: mesmos `codes`/`codebooks` em shape e
  bytes; kernels 003/005 consomem sem mudança; nenhum byte de
  artefato muda de significado.
- FR-005: Determinístico, sem RNG; validação no padrão do codec
  (`beam_width` int em `1..1024`, `refinement_passes` int `>= 0`,
  codebooks fp16 `(stages, K, dim)` com `K` uniforme entre estágios,
  `moments` validado por `_check_moments`).
- FR-006 (divulgação de custo): encoder-side apenas. Trabalho
  `O(stages * (m*n/dim) * beam_width * K * dim)` de expansão/pontuação
  mais partição/seleção de `beam_width*K` candidatos por subvetor e
  estágio, além de uma codificação gulosa completa para a guarda
  (FR-003) e do refinamento. Memória de pontuação limitada por chunk
  adaptativo (~4M elementos fp32 no buffer `(chunk, beam, K)`,
  independente de `beam_width`/`K` dentro dos tetos validados;
  pontuação pela expansão quadrática de `_nearest_codes`, sem tensor
  `(beam, K, dim)`). Nenhum número
  de latência de kernel é alegado; tempo de encode medido em escala
  de teste vai ao converge com configuração exata. Medição em 4096
  e em tensor real seguem pendentes (custo/G0).

## Fora de escopo

Beam-search no *treino* de codebooks (aprendizado conjunto tipo AQ
com beam), escalas por grupo aditivas, Hessiana completa/off-diagonal,
tensor real/rate-distortion real (G0), mudança de formato/descritor
(Feature 007, D1–D5), linhagem Rust, lookup por linhas.

## Aceitação

- AC-001: Distorção do beam `<=` gulosa nos testes (2 e 4 estágios,
  com e sem `moments`), mesma contagem de bytes.
- AC-002: `beam_width=1` reproduz a distorção gulosa (busca degenera
  para o caminho guloso) a menos de empates numéricos de pontuação.
- AC-003: Determinismo bit a bit entre chamadas; kernel lookup
  confere com a referência decodificada; validação rejeita entradas
  inválidas sem exceção não tratada.
- AC-004: Suíte completa verde; nenhum artefato de
  `benchmarks/results/` tocado.
