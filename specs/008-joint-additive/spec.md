# Feature 008 — Jointly trained additive quantization

Origem: follow-up registrado no converge das Features 003 e 006
("jointly trained additive quantization ... remain the open follow-ups")
e item 2 de `docs/ideas-inventory-2026-12-11.md`. Sem fixture real
(G0 continua bloqueado), sem mudança de formato, sem decisão de
linhagem: a representação é exatamente a da Feature 003/005
(`AdditiveRepresentation`, mesmos stages/K/dim e contagem de bytes).

## Problema

O treino da Feature 003 é guloso: cada estágio ajusta o resíduo dos
anteriores e os codebooks congelam; só os códigos são refinados na
codificação. Os centros nunca são reajustados levando em conta os
outros estágios, embora o erro final dependa da soma de todos.

## Requisitos

- FR-001: `refine_additive_joint(w, rep, passes=3)` alterna, por
  estágio, (a) reajuste dos centros como média de
  `subvetor - contribuição dos outros estágios` sobre os subvetores
  atribuídos (cluster vazio mantém o centro) e (b) reatribuição dos
  códigos do estágio ao centro mais próximo desse alvo. Cada
  meio-passo é ótimo para o outro bloco (descida por blocos).
- FR-002: O MSE de pesos da representação retornada nunca é pior que
  o da entrada: após arredondar os centros para fp16 e recodificar,
  o candidato só é retornado se o MSE medido for `<=` o da entrada;
  caso contrário retorna a entrada.
- FR-003: Taxa inalterada: mesmos `codes`/`codebooks` em shape e
  bytes; kernels 003/005 consomem sem mudança.
- FR-004: Determinístico, sem RNG; validação de entrada no padrão do
  codec (passes int `>= 1`, shape de `w` igual à da representação,
  finitude).
- FR-005: `train_additive_joint(...)` = treino guloso + encode +
  refinamento conjunto, mesmos parâmetros de treino da Feature 003.
- FR-006 (divulgação de custo): encoder-side apenas; mantém cópias
  densas fp32 de subvetores/alvo de `w` e custa
  `O(passes * stages * (m*n/dim) * K * dim)` de trabalho de centro
  mais próximo, mesma forma de um `encode_additive` por passe.
  Nenhum número de latência/benchmark é alegado nesta feature;
  medição em escala de benchmark (4096) e em tensor real seguem
  pendentes (G0).

## Fora de escopo

Beam-search AQ, escalas por grupo aditivas, calibração por ativações,
tensor real/rate-distortion real, mudança de formato/descritor
(Feature 007, D1-D5), linhagem Rust.

## Aceitação

- AC-001: MSE conjunto `<=` MSE guloso nos testes (2 e 4 estágios),
  com melhora estrita no caso sintético 128x256.
- AC-002: Mesma contagem de bytes; kernel lookup confere com a
  referência decodificada; determinismo bit a bit entre chamadas.
- AC-003: Suíte completa verde.
