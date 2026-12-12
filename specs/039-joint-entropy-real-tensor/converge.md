# Converge 039
- AC-001 ok: MSE 8,3317e-05 (2 estágios) e 8,5352e-06 (4),
  idênticos à Feature 024; encode 32,4 s / 84,4 s nesta VM.
- AC-002: excesso sobre shuffle 0,0165 bpw (2 estágios, 0,8% da
  taxa fixa) e 0,0349 bpw (4, 0,9%); MI por par excesso
  0,064–0,132 bits/código. Somado ao desperdício marginal da 024,
  piso crível ≈1,943 bpw (2) / 3,837 bpw (4) antes de overhead de
  modelo entrópico/acesso aleatório — não paga formato sozinho,
  mesma conclusão qualitativa do sintético (026).
- Testes: 9 ok (2 novos + 7 da 026) via unittest.
- Aberto: entropia em artefato dim2/escalado (027+), tensor maior,
  custo real de codificador entrópico com acesso aleatório.
  G0 segue NÃO aprovado (encode lento, modelo pesado não provado
  a memória muito baixa de ponta a ponta).
