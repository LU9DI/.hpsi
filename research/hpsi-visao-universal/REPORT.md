# Relatório
Visão universal adotada e registrada: VISAO.md (regra de claim
representar≠carregar≠executar, 5 frentes iniciais, 20 capacidades,
módulos, o que não fazer), ROADMAP.md (P0–P10, G0–G4, diagnóstico 14B
primeiro), escala.py (estimador armazenamento/KV/previsão de memória).
Números de planejamento: 14B a 4,57 bpw = 8,0 GB; 70B = 40,0 GB (não cabe
residente em 32 GB → blocos sob demanda, velocidade a medir); 1,2T =
685,5 GB mesmo a 4,57 bpw — escala exige sharding/distribuição provados,
não conversão. KV Qwen14B ctx8192 ≈1,61 GB. Sintético PASS.
Nenhum suporte novo declarado; evidência real segue 7B aprovado,
14B reprovado no método atual. Próximo: P0 diagnóstico na triagem Kaggle.
