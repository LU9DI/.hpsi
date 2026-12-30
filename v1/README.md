# HPSI v1 (escopo travado ate 31/01)
Um comando local, stdlib, sem custo:
`python3 v1/hpsi_cli.py index <repo>` · `python3 v1/hpsi_cli.py query <repo> "<consulta>"` · `python3 v1/hpsi_cli.py redact "<texto>"` · `python3 v1/hpsi_cli.py proxy --upstream <url>`

O proxy redige o corpo e encaminha ao upstream configurado somente os
cabecalhos `Authorization` e `X-Api-Key` (quando presentes), sem nunca
logar, ecoar ou persistir esses valores. Outros cabecalhos nao sao
repassados. Respostas 30x so sao seguidas quando o destino tem a mesma
origem (esquema, host e porta) do upstream configurado; redirecionamentos
cross-origin sao recusados (HTTP 502) sem encaminhar credenciais.

Numeros limpos em evidence_manifest.json: medido vs sintetico/modelado vs aberto. Sem claim 100B+.
