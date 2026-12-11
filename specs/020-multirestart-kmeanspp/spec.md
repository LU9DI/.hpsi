# Feature 020 — init k-means++ composto com multi-restart

Origem: item aberto do converge da Feature 019 ("compor `init` com
multi-restart (014)"). A 019 expôs `init="kmeans++"` nos treinadores
mas não no `train_additive_multirestart` (014), que é justamente o
pipeline que paga restarts inteiros contra ótimo local de
inicialização. Hipóteses a medir, não assumidas: (a) no mesmo número
de restarts, k-means++ entrega MSE menor que Forgy; (b) k-means++
com metade dos restarts empata ou vence Forgy com o dobro (init
melhor compraria restarts). Sem fixture real (D-15 G0 continua
bloqueado; nenhum fixture sintético substitui esse gate), sem
mudança de formato, sem decisão D1–D5 (Feature 007 intocada) e sem
decisão de linhagem: mesma representação, mesmos stages/K/dim e
bytes; kernels não mudam. Default segue Forgy, reproduzindo a 014
exatamente.

## Requisitos

- FR-001: `init` em `train_additive_multirestart`, repassado a
  todos os restarts (baseline incluído), nas variantes plain e
  ponderada por momentos (009). `init="forgy"` (default) reproduz a
  Feature 014 exatamente; `restarts=1` com qualquer `init` é
  exatamente o pipeline beam+par de 1 restart com esse `init`.
- FR-002: A guarda da 014 passa a comparar contra o baseline com o
  mesmo `init`: o resultado nunca é pior que o pipeline de 1
  restart com a mesma inicialização, na mesma taxa. Nenhuma guarda
  entre inits diferentes é prometida: k-means++ pode perder para
  Forgy (FR-002 da 019) e isso é medido, não escondido.
- FR-003: Determinístico dadas as seeds (mesma derivação
  `seed + r * 10007` da 014; só a escolha dos centros iniciais de
  cada restart muda com o `init`).
- FR-004: Validação antes de treinar: `init` fora de
  `{"forgy", "kmeans++"}` levanta `ValueError`; demais validações
  da 014 intactas.
- FR-005 (custo divulgado): encoder-only. Custo da 014 mais a
  inicialização `O(k * sample_size * dim)` por restart/estágio da
  019; nenhum pipeline final extra.
- FR-006: Medição honesta: benchmark sintético rotulado em
  `benchmarks/feature020.py`, mesma taxa, multi-restart 4 Forgy vs
  4 k-means++ vs 2 k-means++, 2 e 4 estágios. Nenhum claim de
  tensor real.

## Clarificações

- Trocar o default (de init ou de restarts) exigiria evidência em
  mais seeds/escalas e tensor real (G0); fora de escopo.
- Medir k-means++ sob beam-joint/triple-joint segue aberto (019).
