# Relatório
Proposta adotada e implementada local CPU: controlador.py (ranking,
orçamento de erro inverso à sensibilidade, greedy dano/byte com teto de
bytes exato, perfis), experimentos.py (5 etapas+kill+orçamento Kaggle).
Sintético PASS: balanced 3,5501× com 191 componentes protegidos e gate/up
≥int4; compact 3,7621×; accuracy 3,5000× (fora do alvo, não candidato).
Nenhuma GPU queimada. Próximo: etapa1-2 na triagem Kaggle (paridade +
sensibilidade medida), só então controlador aloca de verdade.
