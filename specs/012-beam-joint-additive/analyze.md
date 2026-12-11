# Feature 012 — Analyze

- Consistência com a constituição: computação direta inalterada
  (princípio 1/2 — só o encoder/treino muda, kernels e representação
  são os mesmos); medição rotulada sintética, benchmark em pasta
  separada com configuração e ressalvas no relatório (princípio 3);
  erro declarado e guardado contra entrada e beam puro (princípio 4);
  referência CPU testada antes de qualquer otimização (princípio 5);
  entrada validada com tetos antes de alocar/encodar (princípio 6);
  nenhum formato novo, logo nenhuma questão de compatibilidade
  (princípio 7).
- Não duplica trabalho mergeado: 008 reajusta centros mas reatribui
  códigos um estágio por vez e recodifica guloso; 011 busca códigos
  sobre centros congelados. A alternância beam ↔ reajuste é o laço
  que faltava entre as duas e compõe com 009 (momentos) sem mudar
  contrato. Protótipo medido antes da spec: partindo do beam, a 008
  devolve a entrada sem ganho (a guarda rejeita o candidato guloso),
  enquanto beam→reajuste→beam melhora a cada passe em 512x512
  sintético (números no converge).
- Risco principal: custo de encoder. Cada passe é um beam completo
  (que já inclui o guloso da guarda da 011); `passes=2` custa até 3
  beams. Em 4096 isso é caro e não foi medido (T006). O ganho precisa
  ser lido junto do tempo, não isolado.
- Risco de leitura: ganho em pesos i.i.d. sintéticos não transfere
  automaticamente para tensor real; G0 segue bloqueando essa
  pergunta. Nada aqui é capacidade comprovada em modelo real.
- Alternativas consideradas e adiadas: lookup por linhas (atrás da
  decisão de linhagem no inventário), escalas quantizadas (só se
  tensor real justificar), Hessiana completa (spec própria, custo de
  calibração maior), integridade/descritor (D1–D5), beam no treino
  guloso por resíduo (fora de escopo nesta feature).
