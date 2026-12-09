# D-15X — Revisão técnica adversarial do plano R-2

- **Data:** 2026-12-03 (America/Sao_Paulo)
- **Documento revisado:** docs/audits/2026-12-03-hpsi-d15w-r2-implementation-migration-plan.md
- **Status desta revisão:** REVIEW_ONLY
- **Implementação:** NOT_AUTHORIZED
- **R-2:** OPEN
- **B3.6:** BLOCKED
- **Veredito:** REVIEW_CHANGES_REQUIRED

> "Não fechar R-2 nem liberar B3.6 automaticamente. A decisão D1–D7 continua pertencendo ao proprietário e exige etapa própria."

---

## 1. Resumo executivo

O plano D-15W está materialmente íntegro — bytes, SHA-256 e estado do repositório conferem — e acerta o diagnóstico central: o v1 aceita colisão cross literal, o v2 já a rejeita e o v3 já rejeita self-alias com v3.schema.duplicate_alias. O ordenamento proposto para o v1 também é semanticamente correto para O1 e O2, e a reutilização do código v3 evita um código de erro novo.

A revisão adversarial, porém, encontrou três problemas altos e três médios que impedem tratar o plano como pronto sem correção:

1. A garantia de D1 é formulada como propriedade do documento, mas o código expõe ArchitectureFacts com campos públicos e apply_architecture_roles público; a D-15W reconhece o construtor público e o descarta como “teste”, sem provar essa fronteira. Em Python, ArchitectureOracle.__init__ também é público. O escopo “admissão em from_json/load_document” não está decidido.
2. A matriz D5 diz “T01–T20”, mas contém 19 IDs: T11 está ausente sem justificativa. O caso que falta é compatível com uma divergência real não tratada: alias duplicado dentro da mesma entrada é deduplicado e aceito no v1/v2 e rejeitado no v3.
3. A afirmação de que o caminho de conversão v2→v1 preserva aceitação é falsa em casos estáticos: o v2 aceita role_evidence com alias fora de aliases; build_v1_facts serializa esses dados e chama o from_json v1, que os rejeita. Com D2, um v2 aceito com alias derivado cross também pode virar v1 rejeitado. T15 não pode prometer “mesmo veredito” sem qualificar a versão de origem.

Além disso, a D-15W afirma que o v3 exige alias de evidência pertencente a aliases; o parser v3 não lê os campos internos de role_evidence, apenas valida que seja um array e respeite o limite. Também afirma que shared produz alias-alias em execução; no v3 ele produz cross O2, não alias-alias, porque o self derivado do v2/v3 não existe e o self da evidência é ignorado pelo v3.

O veredito é REVIEW_CHANGES_REQUIRED. As correções são documentais nesta etapa e não autorizam código, testes, fixtures, migração, B3.6 ou fechamento de R-2.

---

## 2. Integridade do plano revisado

### 2.1 Arquivo revisado

| Item | Medição | Situação |
|---|---:|---|
| Bytes | 52.817 | confere com a D-15W |
| Linhas de conteúdo | 782 (+1 posição vazia após o newline final) | contagem física; a convenção de 783 inclui a posição vazia |
| SHA-256 | 96cb41ccc4d4902782bcff699ce8c7e0797d161bde79c1f543991d95edd534a4 | confere |
| Caminho | docs/audits/2026-12-03-hpsi-d15w-r2-implementation-migration-plan.md | existe |

O hash e os bytes foram medidos diretamente no arquivo. O documento termina na linha 782 (*Fim do plano D-15W.*); a contagem de 783 corresponde à linha vazia produzida pela divisão pelo newline final.

### 2.2 Documentos normativos de origem

| Documento | Bytes | Linhas | SHA-256 | Situação |
|---|---:|---:|---|---|
| D-15V | 10.017 | 180 | 0f9232c6b48b213af9504271ef4de322045d53800925dd83749ce7b09066eefc | confere |
| D-15T revision-02 | 38.025 | 573 | df336826b4c94baaf12939a396b5d0189dacf3c220601190db4e89fd88fb64cb | confere |
| D-15U | 17.681 | 303 | 2d2dc5e7cc9c952830c49589fa82b0988148be1b049bcebae0dec7b74c3b6add | confere |
| D-15S | 29.157 | 363 | 5beb04bef0350a90139c1d1291fcbe6b20ce8b6654198fed4b315c4801f1a74c | confere |
| D-15R revision-01 | 22.073 | 309 | 3f58af1d7646dc9a4351d1cd3b87c992d89ff2c90d483cb0f8ae4c08d8ddd127 | confere |

A tabela da D-15W (linhas 52–62) reproduz esses valores. Não foi encontrada divergência de hash, bytes ou linhas nos documentos de origem. A D-15W não registra sua própria contagem no corpo do documento.

### 2.3 Estado do repositório na abertura

| Item | Valor |
|---|---|
| Branch | feat/hpsi-v0.2-p0-4-smollm2-t0 |
| HEAD | 7fefc8408efa9a7a2521c25b37b267f4a35f9936 |
| Índice | vazio (STAGED_COUNT=0) |
| Tracked modificados | 0 |
| Untracked | 87 |
| Stash | 0 |
| Alvo D-15X antes da escrita | ausente |

**Colisão de identificador:** a D-15W §8.3 propõe que o relatório D6 seja `docs/audits/<data>-hpsi-d15x-r2-local-impact-report.md`, usando o rótulo **D-15X**. Este documento também é D-15X (`2026-12-03-hpsi-d15x-adversarial-review.md`). Dois artefatos distintos não devem compartilhar o mesmo rótulo: o relatório de impacto D6 deve receber um rótulo novo (por exemplo D-15Y) ou um sufixo explícito que o distinga desta revisão. [X]

O plano D-15W é o 87º untracked esperado após sua entrega. Esta revisão não altera código, testes, fixtures, contratos, workflows, índice, stash ou histórico. O alvo desta revisão é o 88º untracked esperado ao final.

---

## 3. Baseline, escopo e metodologia

### 3.1 Baseline

A revisão parte do mesmo baseline da D-15W: branch feat/hpsi-v0.2-p0-4-smollm2-t0, HEAD 7fefc8408efa9a7a2521c25b37b267f4a35f9936, índice vazio, nenhum tracked modificado, stash vazio e 87 untracked. O diretório de trabalho da sessão é C:/Users/lucas/HPSI/docs/.hpsi; todos os comandos Git do repositório externo foram ancorados com git -C C:/Users/lucas/HPSI.

### 3.2 Escopo

Esta revisão examina exclusivamente o plano R-2 e suas relações com D1–D7, a matriz T01–T20, as alternativas R-2a, as lacunas de migração e os critérios de próxima decisão. Não implementa, não altera parsers, não cria testes ou fixtures, não executa migração, não abre B3.6 e não declara R-2 fechado.

### 3.3 Metodologia

- Leitura integral da D-15W, da D-15V, da D-15T revision-02, da D-15U, da D-15S e da D-15R revision-01.
- Inspeção estática do v1 Rust (crates/hpsi-ops/src/orientation.rs), do v1 Python (tools/audit_hpsi_container.py), do v2 Rust (crates/hpsi-ops/src/orientation/manifest_v2.rs), do v2 Python (_load_v2), do v3 Rust (crates/hpsi-ops/src/orientation/manifest_v3/) e do v3 Python (tools/manifest_v3.py).
- Leitura das fixtures tests/fixtures/identity_alias_cases.json, tests/fixtures/manifest_v3/suite/cases.json, fuzz/regressions/manifests e tests/fixtures/manifest_v3/inventory.json.
- Medição de bytes, linhas e SHA-256; inspeção de estado Git; nenhuma execução de cargo test, pytest, fuzz ou ferramenta de rede.
- Contraste das afirmações da D-15W com o código e com os documentos normativos; classificação por severidade e por tipo de evidência.

### 3.4 Rótulos de evidência

| Rótulo | Significado |
|---|---|
| [E] | Reproduzido ou medido diretamente nesta revisão (hash, bytes, linhas, estado Git, contagem de fixtures). |
| [C] | Análise estática do código; não é execução. |
| [I] | Inferência a partir do código/documentos; não executada. |
| [U] | Não verificado; não há evidência local suficiente. |
| [X] | Divergência documental confirmada entre a D-15W e a fonte. |
| [R] | Risco residual ou lacuna declarada. |
| [P] | Planejamento; não é comportamento executado. |

Severidade: **ALTO** para afirmação que pode invalidar D1/D2/D5 ou a rastreabilidade da decisão; **MÉDIO** para lacuna de cobertura, factual incorreto ou ambiguidade que pode gerar teste incorreto; **BAIXO** para imprecisão documental sem efeito de aceitação.

### 3.5 Limite de independência

Esta é uma revisão técnica adversarial interna, baseada em inspeção estática e medições locais. Não é uma auditoria externa independente, não reproduz o comportamento em runtime, não acessa rede e não possui inventário externo de consumidores. Nenhuma afirmação de cobertura universal é feita.

---

## 4. Achados por severidade

### 4.1 ALTO

#### A-01 — A D1 não é demonstrada como propriedade do documento; o construtor público permite bypass

**Tipo:** [C] / [X]

**Referências:** D-15W §5.2 (linhas 247–294) e §4.7 (linhas 206–217); crates/hpsi-ops/src/orientation.rs:689–710; crates/hpsi-ops/src/model_import.rs:342; crates/hpsi-ops/src/lib.rs:30–48; tools/audit_hpsi_container.py:486–501.

A D-15W formula a unicidade como propriedade da identidade do documento e propõe validá-la em um único ponto de from_json/_load_v1/_load_v2. O código, entretanto, expõe:

- pub struct ArchitectureFacts com model_type, expectations, role_policy, identity, rules e entry_names todos públicos;
- pub struct ArchitectureExpectation com name, aliases, role_evidence, roles e demais campos públicos;
- pub fn apply_architecture_roles(&mut self, facts: &ArchitectureFacts);
- reexportação pública de ArchitectureFacts, ArchitectureExpectation e ModelImportPlan em lib.rs;
- ArchitectureOracle.__init__ público, recebendo expectations sem validar unicidade.

Um consumidor externo — ou um teste que construa os structs diretamente — pode montar uma identidade com alias cross-entry e chamar apply_architecture_roles sem passar por from_json. A D-15W reconhece o construtor de teste na linha 215, mas o descarta com a frase “não são caminho de produção” sem demonstrar que a API pública é inacessível a consumidores de produção. A distinção entre “documento válido” e “fatos construídos” não está decidida.

**Impacto:** a aprovação de D1 como “nome pertence a um parâmetro” não fica provada se a única barreira é a admissão em from_json. O plano pode implementar a checagem correta no parser e ainda assim permitir que um consumidor use a API pública para obter um plano com colisão. Isso é uma lacuna de escopo, não uma prova de uso em produção.

**Correção exigida antes da decisão:** escolher explicitamente uma das fronteiras: (a) D1 vale apenas para documentos lidos por from_json/load_document, e a API pública é declarada fora da garantia; ou (b) D1 é invariante de construção e a validação precisa ocorrer também em apply_architecture_roles/construtor. A escolha deve aparecer na D-15W e nos critérios de aceitação. Nenhuma alteração de código é autorizada por esta revisão.

#### A-02 — D1 “plena” exclui intra-entrada, mas a divergência v1/v2 versus v3 fica sem residual e sem T11

**Tipo:** [C] / [X]

**Referências:** D-15W §5.1 (linhas 231–245), §7.4 (linhas 461–468), §7.2 (linhas 420–442); crates/hpsi-ops/src/orientation.rs:998–1021; tools/audit_hpsi_container.py:627–637; crates/hpsi-ops/src/orientation/manifest_v2.rs:443–470; tools/audit_hpsi_container.py:1073–1087; crates/hpsi-ops/src/orientation/manifest_v3/schema.rs:823–830; tools/manifest_v3.py:786–795.

A D-15W chama D1 de “unicidade plena”, mas a §5.1 declara que alias duplicado dentro da mesma entrada “já é tratado por versão e não muda”. O comportamento real é:

- v1 Rust: parsed.sort(); parsed.dedup() — aceita a repetição intra-entrada;
- v1 Python: sorted(set(...)) — idem;
- v2 Rust: parsed.sort(); parsed.dedup() — idem;
- v2 Python: sorted(set(...)) — idem;
- v3 Rust/Python: if alias == name || !local.insert(...) / if alias == name or alias in local — rejeita com v3.schema.duplicate_alias.

O resultado é uma divergência de aceitação v1/v2 versus v3 que não é self-alias (D3/R-2a), não é alias-alias cross-entry (categoria que a D-15U deduplica por entrada) e não tem ID na matriz T01–T20. A T11 ausente é compatível com esse caso, mas o plano não a define nem declara o residual. A D-15W ainda diz que a matriz é “T-FULL” e que a repetição intra-entrada “não muda” — o que é verdade para o código atual, mas não é uma decisão sobre a divergência.

**Impacto:** “D1 = A — unicidade plena” fica ambíguo: se “plena” inclui intra-entrada, a regra normativa não a implementa; se não inclui, o rótulo deve ser “cross-entry plena” e a divergência intra-entrada deve ser um residual nomeado (por exemplo R-2b), com teste e política de migração. Hoje o leitor pode concluir que não há resíduo quando há.

**Correção exigida antes da decisão:** definir T11 explicitamente (intra-entrada) ou declarar que intra-entrada está fora de D1 e registrar o residual com categoria própria. Se o proprietário quiser D1 realmente plena, a matriz precisa cobrir v1/v2/v3 e a decisão de aceitação precisa ser separada de D2.

#### A-03 — T15 “mesmo veredito” é falso no caminho v2→v1 e conflita com D2

**Tipo:** [C] / [X]

**Referências:** D-15W §4.7 (linha 212) e T15 (linha 437); crates/hpsi-ops/src/orientation/manifest_v2.rs:471–488; crates/hpsi-ops/src/orientation.rs:584–606 e 1062–1067; crates/hpsi-ops/src/orientation/manifest_v2.rs:921–988 (chamada a ArchitectureFacts::from_json em 987); tools/audit_hpsi_container.py:1088–1105.

A D-15W afirma que, na conversão v2→v1, “se a conversão ocorrer antes do check, nada muda (v2 já limpo); se depois, nada muda (aliases já filtrados)” e que T15 preserva o mesmo veredito. Isso não se sustenta estaticamente:

1. O v2 Rust e o v2 Python aceitam role_evidence cujo alias não pertence a aliases declarados. O v2 não faz a checagem de pertinência; RoleEvidence::from_json apenas valida campos e role. A Python _load_v2 também valida o papel, não a pertinência.
2. build_v1_facts serializa aliases e role_evidence e chama ArchitectureFacts::from_json (v1) na linha 987.
3. O v1, com aliases não vazio, rejeita role_evidence alias ... is not among aliases (orientation.rs:1062–1067). Logo, um v2 aceito pode falhar na conversão v1 sem qualquer relação com D2.
4. Com D2, o problema cresce: um v2 aceito com aliases vazio e evidência apontando para o nome canônico de outra entrada é aceito pelo v2 (evidência é metadado sem derivação), mas o v1 derivado efetivo passa a rejeitar cross. O caminho de conversão muda o veredito por desenho da D2, não por “nada muda”.

A D-15W também não inclui um caso de conversão com evidência em T15; o teste proposto não cobre a diferença. A frase “nenhuma mudança de aceitação” é válida para o parser v2, não para a conversão v2→v1.

**Impacto:** T15 é um critério de paridade de caminhos alternativos; se ele prometer veredito igual sem qualificar a versão de origem, o teste vai falhar ou será ajustado informalmente. A migração precisa declarar se a conversão v2→v1 é lossless, se aceita rejeição por D2 e o que fazer com evidência fora de aliases.

**Correção exigida antes da decisão:** substituir a promessa genérica de T15 por expectativas por caminho e por versão de origem: v2→v1 pode rejeitar por D2; evidência fora de aliases precisa de caso próprio; se o objetivo é paridade, normalizar a evidência antes da conversão. Nenhum código é autorizado agora.

### 4.2 MÉDIO

#### A-04 — A D-15W atribui ao v3 uma validação de evidência que o v3 não faz

**Tipo:** [X] / [C]

**Referências:** D-15W §5.4 (linha 314); crates/hpsi-ops/src/orientation/manifest_v3/schema.rs:1154–1172; tools/manifest_v3.py:983–990; crates/hpsi-ops/src/orientation/manifest_v3/schema.rs:823–848.

A D-15W afirma: “v3: não deriva; exige alias de evidência ∈ aliases; cross tratado por duplicate_alias”. O parser v3 não lê role_evidence[].alias: ele apenas exige que role_evidence seja um array e que o número de itens esteja dentro do limite. Não há verificação de pertinência, de role ou de layout dentro de cada linha de evidência.

A conclusão prática é que o v3 não rejeita uma linha de evidência por alias fora de aliases; a afirmação da D-15W pode levar a um teste v3 incorreto ou a uma falsa expectativa de paridade com o v1. A parte correta é que o v3 não deriva aliases e que cross é tratado por duplicate_alias no schema.

**Impacto:** o erro é documental e não altera o código v3, mas afeta o desenho de T10 e a análise de R-2a. Também enfraquece a afirmação de que a D-15W inventariou corretamente a semântica de evidência por versão.

**Correção exigida:** trocar a afirmação por “v3 valida apenas o formato/limite de role_evidence; não interpreta os aliases de evidência”, e ajustar qualquer teste que dependa de rejeição de evidência no v3.

#### A-05 — shared é um sexto caso de self derivado e o erro de execução não é o mesmo em v1, v2 e v3

**Tipo:** [X] / [C]

**Referências:** D-15W §9.2 (linhas 585–598) e §9.3 (linhas 600–608); tests/fixtures/identity_alias_cases.json (shared_alias_across_identities, lm_head.weight com role_evidence e sem aliases); crates/hpsi-ops/src/orientation/manifest_v3/schema.rs:842–848 e 1154–1172.

A D-15W conta “5 casos com self-alias, sendo 2 explícitos e 3 derivados”, e a nota da linha 598 acrescenta que “16 não apresentam self-alias” no universo local de 21. A contagem de 5 aceitos está correta; a inferência de que há 16 sem self não está. Além dos 5 aceitos, shared_alias_across_identities é um sexto caso com self derivado em e2 — lm_head.weight tem role_evidence com alias igual ao próprio nome e não declara aliases —, rejeitado no v1 por alias-alias. O correto é 15 sem self e 6 com self (5 aceitos + 1 rejeitado). A tabela (§9.2) menciona o caso e diz “não é self do e1”, mas não registra que é self do e2. A tabela de impacto de R-2a fica incompleta; a alternativa B quebra os 5 aceitos e não altera `shared`, que já é rejeitado.

A §9.3 também afirma que “em shared, o erro de execução é alias-alias”. Isso é verdade no v1 (o self derivado de e2 participa de alias-alias). No v2 o self de e2 é descartado; e1 declara lm_head.weight e e2 tem esse nome canônico, então a primeira passagem não vê colisão (o alias de e1 entra antes de o nome de e2 ser conhecido) e a segunda passagem emite alias-vs-nome (O1: alias ... names another manifest entry). No v3 a evidência de e2 é ignorada e, ao processar o nome de e2, o parser emite cross O2 (name ... collides with an alias). O v3 não tem self derivado nem alias-alias nesse caso.

**Impacto:** a análise de R-2a subestima um fixture e generaliza o comportamento de execução para uma versão em que ele não ocorre. Afeta a decisão sobre “manter v1”, a nota de migração e a expectativa de testes de paridade.

**Correção exigida:** declarar “5 aceitos + 1 rejeitado (shared, self derivado em e2)”; qualificar o erro de shared por versão (v1 alias-alias; v2 O1; v3 O2); e incluir o caso na análise de R-2a como fixture afetado, sem tratá-lo como aceito.

#### A-06 — A matriz D5 não é completa nem objetivamente verificável

**Tipo:** [C] / [X]

**Referências:** D-15W §7.2 (linhas 420–442), §7.3 (linhas 444–459), §7.5 (linhas 480–495); tests/fixtures/identity_alias_cases.json (19 casos); fuzz/regressions/manifests (15 seeds); tests/fixtures/manifest_v3/suite/cases.json (74 casos); tests/fixtures/manifest_v3/inventory.json (63 fixtures).

A matriz tem 19 IDs, não 20: T01–T10 e T12–T20. T11 não existe e não há justificativa para a lacuna. Isso é um defeito de rastreabilidade por si só, independentemente de o caso pretendido ser intra-entrada (A-02), payload ou outro.

Além da T11, a matriz não fixa resultados objetivos para os históricos:

- T16 tem “19 casos, 6 aceitos, 13 rejeitados”, o que é verificável e confere com a fixture; a série não nomeia os IDs de cada lado, então o plano deveria listar os 6 aceitos e os 13 rejeitados por ID;
- T17 diz apenas “15 seeds, inalterado”; não registra a contagem esperada de aceitos/rejeitados;
- T18 diz “74 casos, inalterado, exceto casos novos”; não registra quantos aceitos/rejeitados antes ou depois;
- T19 diz “21 manifestos locais, relatório de impacto, sem alteração”; não lista os caminhos da allowlist, nem a contagem esperada por versão/categoria.

Há também lacunas de cobertura:

- T04 cobre apenas um lado derivado (A omite aliases; B declara o alias), não o caso em que ambos derivam o mesmo literal; T20 cobre ambos declarados, não ambos derivados.
- T07 é um positivo de aliases disjuntos; ele não prova que “nenhum payload é consultado antes da validação” (critério 4 da §7.6). Para isso falta um caso com nomes válidos e payload inválido/duplicado, verificando que o erro de identidade vem primeiro.
- T12 espera 0/0/1 para “self-alias + cross literal”, mas não fixa a ausência de alias-alias; se o fixture tiver dois aliases iguais em entradas distintas, o resultado pode ser 1/1/1.
- T14 inclui T03, que é explicitamente v1 apenas; o preenchimento de v2/v3 para T03 não está definido.
- T15 não distingue o caminho v2→v1 (A-03) do caminho Python sem conversão.

**Impacto:** D5 = T-FULL não pode ser aceita como “matriz completa” enquanto T11 estiver ausente e T17/T18/T19 não tiverem contagens. A ausência de um caso de payload também permite que a ordem “identidade antes de payload” seja implementada de forma errada sem detecção.

**Correção exigida:** adicionar T11 com definição explícita; registrar contagens exatas em T16–T19; listar a allowlist de T19; adicionar caso de payload para T07; adicionar caso de alias derivado dos dois lados; fixar a composição literal de T12; qualificar T03/T14 por versão.

### 4.3 BAIXO

#### A-07 — O texto D4 e a inversão de ordem precisam de escopo e de igualdade de papéis

**Tipo:** [P] / [C]

**Referências:** D-15W §6.2 (linhas 347–362), §6.3 (linhas 364–376), §6.4 (linhas 378–382), T13/T14 (linhas 435–436); crates/hpsi-ops/src/orientation/manifest_v2.rs:521–540; tools/audit_hpsi_container.py:1121–1128.

O template de D4 nomeia alias, alias_entry e canonical_entry por papel semântico, o que é correto. O risco é de teste: T13 exige inversão de ordem para todo par negativo e T14 exige “mesmo texto” para T01–T13/T20. Se o teste comparar a renderização literal completa, uma implementação que ordene alias_entry/canonical_entry pela ordem de encontro pode produzir texto diferente na inversão, embora os papéis semânticos sejam iguais. A D-15W não fixa que o texto deve ser montado por papéis normalizados, nem fornece o texto exato esperado para cada um dos dois papéis.

No v2 Rust existem duas mensagens (alias ... is declared more than once na primeira passagem e alias ... names another manifest entry na segunda); no Python há uma mensagem final. A D-15W reconhece a necessidade de normalização, mas T14 não especifica se a igualdade é por fragmento, por template completo, por código ou por papéis. “Aspas normalizadas” também precisa de uma regra única (" versus ').

**Impacto:** baixo para aceitação, médio para falso negativo de teste. Pode gerar uma implementação correta que falha no teste por ordem de texto, ou um teste que aceita texto semanticamente errado por comparar só fragmento.

**Correção exigida:** fixar o template exato, a ordem canônica dos papéis, a normalização de aspas e o que T14 compara (texto completo ou papéis + literal). O v3 deve continuar comparando código, não texto.

#### A-08 — “B fecha R-2 totalmente” é falso; a alternativa B fecha apenas R-2a

**Tipo:** [X] / [P]

**Referências:** D-15W §9.4 (linhas 610–620), §3.2 (linhas 80–90), §9.3 (linhas 600–608).

A tabela de alternativas diz que a alternativa B — v1 rejeita self-alias — “fecha R-2 totalmente”. B altera apenas a política de self-alias; a colisão cross literal de D2 continua sendo uma mudança de aceitação do v1 e continua exigindo implementação, testes, inventário e auditoria. B pode fechar R-2a (self), mas não R-2 inteiro. A frase também conflita com a própria §3.2, que registra D2 = V1-IN como mudança separada.

**Impacto:** uma decisão do proprietário baseada nessa frase poderia subestimar o escopo de B e o residual de D2/D5/D6.

**Correção exigida:** trocar “fecha R-2 totalmente” por “fecha R-2a (self) no v1; R-2 continua dependendo de D2, D5, D6 e auditoria”. A tabela também deve registrar que B quebra 5 fixtures aceitos e exige migração, como já faz.

#### A-09 — Imprecisões menores de nomenclatura e de conversão

**Tipo:** [C] / [X]

**Referências:** D-15W §4.3 (linhas 143–156), §4.7 (linhas 206–217).

- “dedup implícito” no v2 Rust não é implícito: o código executa parsed.sort(); parsed.dedup() (linhas 465–466).
- A linha 153 chama a segunda passagem de “nome-vs-alias”, mas o código verifica alias in names (alias apontando para nome de outra entrada), que é a direção O1; a primeira passagem combina alias-alias e alias-vs-nome. A nomenclatura está invertida em relação ao texto.
- A linha 212 fala em “check antes/depois da conversão”; como A-03 mostra, a conversão real chama o from_json v1, então a frase precisa ser reescrita em termos de versão de origem e de evidência.

**Impacto:** baixo isoladamente, mas contribui para a ambiguidade de A-03 e A-06.

---

## 5. O que o plano acerta

Para evitar uma revisão apenas negativa, os pontos abaixo foram confirmados:

1. **D1/O1/O2:** o ordenamento da §5.2 — nome duplicado, alias-alias, cross O1, cross O2, inserção — detecta as duas direções e mantém o self no alias-alias do v1. O pseudo-código não usa name como chave sintética de alias_owner quando ele não está em A(e), o que evita classificar O1 como alias-alias.
2. **D2:** a mudança de aceitação do v1 está corretamente localizada; o v1 Rust e o v1 Python hoje aceitam cross literal, e o v2/v3 já rejeitam.
3. **D3:** a D-15W descreve corretamente v1 aceita/preserva self, v2 descarta e v3 rejeita (N31); não introduz uma mudança de v3.
4. **D4:** reutilizar v3.schema.duplicate_alias sem código novo é coerente; o catálogo v3 tem a entrada em crates/hpsi-ops/src/orientation/manifest_v3/codes.rs:87.
5. **D5 (núcleo):** T01/T02/T05/T06/T08/T09/T20 cobrem os pares centrais; T16 confere 19/6/13.
6. **D6:** o escopo local, somente leitura, sem rede e sem cobertura universal está corretamente declarado; a limitação de 21 manifestos é explícita.
7. **D7:** a barreira AUTH-LATER está correta e o verbatim obrigatório foi reproduzido sem alteração.
8. **Integridade:** os hashes dos documentos de origem e do plano conferem; não há alteração de tracked ou de índice.

---

## 6. Avaliação D1–D7

| Decisão | Determinação aprovada | Avaliação da D-15W | Achados | Situação |
|---|---|---|---|---|
| D1 | A — unicidade plena | Regra cross-entry e self bem descrita; propriedade não demonstrada para API pública; intra-entrada fora do escopo sem residual | A-01, A-02 | PARCIAL |
| D2 | V1-IN — v1 passa a rejeitar cross | Correto no parser v1; conversão v2→v1 não preserva veredito em todos os casos | A-03 | ATENDE_COM_RESSALVA |
| D3 | V3-TARGET — v1 self aceito; v2 descarta; v3 rejeita | Descrição correta; contagem de fixtures e erro de shared incompletos | A-05 | ATENDE_COM_RESSALVA |
| D4 | E-REUSE — sem código novo no catálogo | Reuso correto do v3.schema.duplicate_alias; template e igualdade de texto precisam de escopo | A-07 | ATENDE_COM_RESSALVA |
| D5 | T-FULL — matriz completa | Núcleo bom, mas T11 ausente, contagens históricas incompletas e casos de payload/derivados faltando | A-02, A-06 | NÃO_ATENDE |
| D6 | INV-LOCAL — inventário local | Escopo e limites corretos; não há execução, allowlist nomeada nem contagens no plano | A-06 | PARCIAL |
| D7 | AUTH-LATER — autorização adiada | Barreira e verbatim corretos; não implementa, não fecha R-2, não libera B3.6 | — | ATENDE |

A avaliação NÃO_ATENDE de D5 não significa que a matriz seja inútil: significa que ela não satisfaz o critério de “matriz completa e rastreável” enquanto T11 estiver ausente e os históricos não tiverem contagens verificáveis.

---

## 7. Avaliação T01–T20

| ID | Caso pretendido | Avaliação | Observação |
|---|---|---|---|
| T01 | O1 puro (alias → nome anterior) | ATENDE | Ordem O1 correta; exige texto estável exato. |
| T02 | O2 puro (nome atual → alias anterior) | ATENDE | O2 detectado no passo 4; mesmo template por papéis. |
| T03 | shared (alias-alias + cross) | ATENDE_COM_RESSALVA | v1 apenas; erro de shared por versão em A-05. |
| T04 | alias-alias derivado | PARCIAL | Só um lado derivado; não cobre ambos derivados. |
| T05 | self-alias explícito | ATENDE | v1 aceita, v2 descarta, v3 rejeita; fixture precisa ser inequívoca. |
| T06 | self-alias derivado | ATENDE | v1 aceita; v2/v3 n/a; coerente com a ausência de derivação. |
| T07 | aliases disjuntos válidos | PARCIAL | Não prova a ordem “identidade antes de payload”. |
| T08 | cross literal derivado | ATENDE | Cobre a lacuna do v1; conversão v2→v1 em A-03. |
| T09 | nome canônico duplicado | ATENDE | Veredito preservado; precedência multi-defeito não testada. |
| T10 | v3 alias cobre slot | ATENDE | Positivo v3 correto; a afirmação de evidência v3 é falsa (A-04). |
| T11 | não definido | NÃO_ATENDE | ID ausente; candidato natural é intra-entrada (A-02). |
| T12 | self-alias + cross literal | PARCIAL | Esperado 0/0/1 sem fixar ausência de alias-alias. |
| T13 | inversão de ordem | ATENDE_COM_RESSALVA | Depende da normalização de papéis em D4. |
| T14 | paridade Rust/Python | PARCIAL | Falta regra de texto/aspas; T03 não se aplica a v2/v3. |
| T15 | caminhos alternativos | NÃO_ATENDE | “Mesmo veredito” v2→v1 é falso (A-03). |
| T16 | corpus histórico v1 (19) | ATENDE_COM_RESSALVA | 6/13 confere; +7 casos altera o hash se não houver cópia imutável. |
| T17 | seeds históricos v2 (15) | PARCIAL | Sem contagem esperada de aceitos/rejeitados. |
| T18 | suite histórica v3 (74) | PARCIAL | Sem contagem antes/depois nem política de golden-lines. |
| T19 | manifestos locais v1 (21) | PARCIAL | Sem allowlist nomeada e sem contagens por categoria. |
| T20 | alias-alias declarado puro | ATENDE | v1 apenas; v2/v3 já rejeitam; DECLARED>0. |

A T11 ausente é o achado mais visível da matriz. Se o proprietário decidir que intra-entrada está fora de D1, T11 ainda deve existir como caso de não regressão ou como residual declarado; não pode simplesmente desaparecer da numeração.

---

## 8. Alternativas R-2a (A–E)

Nenhuma alternativa foi escolhida pela D-15W; esta revisão também não escolhe. A tabela abaixo avalia o efeito técnico e os riscos de cada uma.

| Alt. | Efeito | Prós | Contras / risco | Avaliação |
|---|---|---|---|---|
| A | Manter v1 aceitando self | Preserva 5 fixtures aceitos; alinhado a D3; nenhuma quebra nova | R-2a permanece aberto; divergência v1 versus v2/v3 continua | Viável como residual explícito; não fecha R-2. |
| B | v1 rejeita self | Alinha v1 ao v3; fecha R-2a | Quebra 5 fixtures aceitos; exige migração; não fecha R-2 inteiro (D2 cross continua) | Viável apenas com nota de quebra, migração e decisão específica; a D-15W deve corrigir “fecha R-2 totalmente”. |
| C | v2/v3 aceitam self | Alinharia ao v1 | Enfraquece o contrato v3 e reabre N31; v2 passaria a aceitar o que hoje descarta | Não recomendada; conflita com D3. |
| D | Gerador remove self antes de emitir | Sem mudança de leitor; reduz novos manifestos locais | Não corrige manifestos externos nem parser; não prova cobertura | Complemento possível, não solução de R-2a. |
| E | Adiar / declarar residual | Nenhuma decisão prematura; honesto sobre abertura | R-2 permanece aberto; exige monitoramento e comunicação | Aceitável como status quo documentado; não é fechamento. |

**Alternativa ausente:** não há alternativa para a divergência intra-entrada de A-02. Se o proprietário considerar que “um nome pertence a um parâmetro” inclui a repetição interna, é necessário um sexto caminho (ou uma extensão explícita de B) para v1/v2. Se não inclui, o residual deve ser nomeado. A D-15W não pode deixar essa lacuna implícita.

A recomendação técnica desta revisão é não selecionar A–E agora; primeiro corrigir o escopo de D1 e a matriz. A escolha continua sendo do proprietário, em etapa própria, conforme o verbatim.

---

## 9. Lacunas de migração

1. **Consumidores externos desconhecidos:** o inventário local de 21 manifestos v1 não é inventário universal. A D-15W declara isso corretamente, mas a nota de quebra e o guia de correção precisam existir antes da liberação; não podem prometer compatibilidade retroativa.
2. **Quebra real de v1:** manifestos v1 com cross literal hoje aceitos passarão a ser rejeitados. A comunicação deve nomear o alias, a entrada que o declarou e a entrada cujo nome canônico colide.
3. **Conversão v2→v1:** não é uma operação de paridade automática. Evidência fora de aliases e cross literal derivado podem fazer o v1 rejeitar o que o v2 aceitou. A D-15W precisa definir o resultado esperado por versão de origem (A-03).
4. **Intra-entrada:** v1/v2 deduplicam e aceitam; v3 rejeita. Se o objetivo for uma política uniforme, falta decisão, teste e migração; se não for, falta residual declarado (A-02).
5. **API pública:** a validação em from_json não cobre construções diretas de ArchitectureFacts/ArchitectureOracle. Sem decisão de fronteira, a migração pode produzir dois caminhos com semânticas diferentes (A-01).
6. **Texto estável:** v2 Rust tem duas mensagens e v1/v2 usam aspas diferentes; a migração de consumidores que comparam texto precisa de regra única e de normalização documentada (A-07).
7. **Fixtures e golden-lines:** T16 acrescenta 7 casos a uma fixture de 19; T18 acrescenta 2–3 casos a uma suite de 74 e altera golden-lines.json/inventory.json. O baseline original deve ser preservado por hash ou por cópia imutável; “inalterado” não pode significar “o mesmo arquivo foi editado”.
8. **Precedência multi-defeito:** a D-15W reconhece que a ordem v1 Rust/Python difere hoje e que a precedência relativa pode mudar. Isso é uma limitação declarada, mas não há teste de manifesto com mais de um defeito; se a precedência for requisito, precisa de decisão e caso próprio.
9. **Sem janela/flag de compatibilidade:** a D2 é uma quebra de aceitação. O plano prevê rollback por commit, mas não uma janela de transição ou opt-in. Isso pode ser aceitável, mas precisa ser explicitamente aceito pelo proprietário, não presumido.
10. **Sem prova de cobertura externa:** nenhum relatório local pode afirmar que todos os consumidores foram identificados. A declaração de limitação deve acompanhar qualquer nota de liberação.

---

## 10. Correções documentais recomendadas

As correções abaixo são de documentação/planejamento. Não autorizam código, testes, fixtures, migração, commit ou B3.6.

| # | Onde | Correção |
|---|---|---|
| C-01 | §5.4, linha 314 | Remover “v3 exige alias de evidência ∈ aliases”; registrar que o v3 só valida formato/limite de role_evidence e não interpreta os aliases. |
| C-02 | §9.2, linhas 585–598 | Declarar “5 aceitos + shared rejeitado com self derivado em e2”; não contar shared entre os 5 aceitos. |
| C-03 | §9.3, linha 604 | Qualificar o erro de shared por versão: v1/v2 alias-alias; v3 cross O2. |
| C-04 | §9.4, linha 615 | Trocar “fecha R-2 totalmente” por “fecha R-2a; R-2 continua dependendo de D2/D5/D6 e auditoria”. |
| C-05 | §7.2 (T01–T20) | Adicionar T11 com definição explícita; se intra-entrada, decidir se D1 a inclui ou se é residual R-2b. |
| C-06 | §7.2 T17/T18/T19 | Registrar contagens esperadas de aceitos/rejeitados e allowlist de T19; não usar apenas “medido” ou “inalterado”. |
| C-07 | §7.2 T07 | Adicionar caso com identidade válida e payload inválido/duplicado para provar a precedência “identidade antes de payload”. |
| C-08 | §7.2 T04/T12 | Adicionar alias-alias derivado dos dois lados; fixar a composição de T12 para não ativar alias-alias. |
| C-09 | §7.2 T14/T15 | Definir a comparação de texto (template completo ou papéis + literal), normalização de aspas e expectativas de conversão por versão de origem. |
| C-10 | §4.7 / T15 | Substituir “nada muda” por resultado esperado por caminho; cobrir v2→v1 com evidência fora de aliases e com cross derivado. |
| C-11 | §5.1 / D1 | Definir se “plena” inclui intra-entrada; se não, renomear para “cross-entry plena” e declarar o residual. |
| C-12 | §4.3, linhas 147–153 | Corrigir “dedup implícito” e a inversão “nome-vs-alias”; registrar a direção real de O1/O2. |
| C-13 | §4.7 / §5.2 | Declarar a fronteira de D1 para a API pública; se D1 for invariante, prever validação no consumo; se for admissão, declarar fora da garantia. |
| C-14 | §8.3, linha 533 | Renomear o rótulo do relatório D6: ele usa “d15x”, que pertence a esta revisão; propor rótulo próprio antes da execução. |
| C-15 | §9.3, linha 604 | Substituir “em shared, o erro de execução é alias-alias” pela classificação por versão (v1 alias-alias; v2 O1; v3 O2). |

---

## 11. Critérios objetivos para a próxima decisão do proprietário

A próxima decisão só deve ser considerada instruída quando todos os itens abaixo estiverem registrados. Nenhum item autoriza implementação por si.

| ID | Critério objetivo | Evidência exigida | Status atual |
|---|---|---|---|
| C1 | Escopo de D1 definido: cross-entry plena, ou cross-entry + intra-entrada | Texto normativo e residual R-2b (se aplicável) | PENDENTE — A-02 |
| C2 | Fronteira da API pública definida | Declaração na D-15W + teste de fronteira futuro | PENDENTE — A-01 |
| C3 | Matriz T01–T20 completa, com T11 e contagens exatas | Tabela D5 revisada; T16–T19 com números | PENDENTE — A-06 |
| C4 | Conversão v2→v1 com resultado esperado por versão | Casos de evidência fora de aliases e cross derivado | PENDENTE — A-03 |
| C5 | Texto D4 exato e normalizado | Template, ordem dos papéis, regra de aspas e comparação | PENDENTE — A-07 |
| C6 | D6 executado ou risco aceito por escrito | Allowlist, hashes, contagens e relatório local | PENDENTE — §8 |
| C7 | R-2a decidido (A–E) ou explicitamente adiado | Registro do proprietário; sem fechamento automático | PENDENTE — §9 |
| C8 | D7 e B3.6 mantidos separados | Autorização específica futura, nomeando arquivos e comportamentos; B3.6 bloqueado | PENDENTE |
| C9 | Nenhuma afirmação de cobertura externa | Nota de limitação e comunicação revisadas | PENDENTE |

**Regra de decisão:** se qualquer um dos critérios C1–C6 permanecer aberto, o proprietário pode escolher V1-FREEZE, adiar ou aceitar o risco explicitamente, mas não pode declarar R-2 fechado. A escolha de B sem C1/C3/C4 não é suficiente para fechar R-2; no máximo fecha R-2a.

---

## 12. Limitações desta revisão

- Revisão estática: nenhum cargo test, pytest, fuzz, benchmark, migração ou execução de CLI foi realizado. Comportamentos de código são [C], não [E].
- Sem rede, sem inventário externo, sem contato com consumidores e sem telemetria. A cobertura local de 21 manifestos v1 não é universal.
- A revisão não é independente nem substitui a D-15S ou uma auditoria externa; é uma revisão adversarial interna do plano.
- As referências de linha podem deslocar se os documentos forem editados; os hashes desta revisão fixam o baseline.
- A matriz T01–T20 não foi executada; os vereditos de teste são planejados, não reproduzidos.
- Não foi demonstrado que a API pública é usada em produção; A-01 é uma lacuna de escopo, não uma prova de exploração.
- Não foi demonstrado que todos os manifestos externos com cross literal existam; a ausência de inventário é o risco declarado.
- A D-15W permanece PLAN_ONLY_IMPLEMENTATION_NOT_AUTHORIZED; esta revisão não altera esse status.

---

## 13. Veredito final

**REVIEW_CHANGES_REQUIRED**

A D-15W é tecnicamente sólida no núcleo de D1/D2/D3/D4 e correta na barreira de D7, mas não está pronta para ser tratada como plano fechado: a matriz D5 tem T11 ausente e históricos sem contagens objetivas; a D1 não demonstra sua fronteira para a API pública e não resolve a divergência intra-entrada; e T15 faz uma promessa de paridade v2→v1 que o código não sustenta. As correções são documentais e devem ser feitas antes da próxima decisão do proprietário.

Esta revisão não declara R-2 fechado, não implementa D1–D7, não autoriza B3.6 e não presume autorização futura.

> "Não fechar R-2 nem liberar B3.6 automaticamente. A decisão D1–D7 continua pertencendo ao proprietário e exige etapa própria."

---

## 14. Evidência de fechamento

| Item | Valor |
|---|---|
| Branch | feat/hpsi-v0.2-p0-4-smollm2-t0 |
| HEAD | 7fefc8408efa9a7a2521c25b37b267f4a35f9936 |
| D-15W SHA-256 | 96cb41ccc4d4902782bcff699ce8c7e0797d161bde79c1f543991d95edd534a4 |
| D-15W bytes | 52.817 |
| Testes executados | nenhum |
| Código/testes/fixtures alterados | nenhum |
| R-2 | OPEN |
| B3.6 | BLOCKED |
| Implementação | NOT_AUTHORIZED |

*Fim da revisão D-15X.*