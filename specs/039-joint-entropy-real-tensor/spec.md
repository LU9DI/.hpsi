# Feature 039 — entropia conjunta no tensor real canônico
Origem: item aberto do converge da 026 ("valor em tensor real segue
não medido"); 023/026 sintéticos, 024 mediu só marginal no real.
Feature 034 (calibração) e frentes 037/038 paralelas — sem tocar.
## Escopo
- `benchmarks/feature039.py`: fixture canônica D-15 verificada
  (tamanho+SHA-256), tensor 512x2048 da 024, mesmo protocolo de
  encode (amostra 32768x10, k-means++, beam 8), 2/4 estágios.
- `joint_code_usage_stats` (026) + baseline embaralhado determinístico;
  ganho crível = MI plug-in − MI embaralhado. Diagnóstico somente
  leitura: sem formato/taxa/kernel novos, sem custo/deps.
## AC
- AC-001 MSE idêntico ao da 024 (protocolo determinístico).
- AC-002 ganho conjunto reportado com viés (shuffle/MM), honesto;
  se pequeno, declarar que não paga formato sozinho.
- G0 NÃO aprovado por esta feature.
