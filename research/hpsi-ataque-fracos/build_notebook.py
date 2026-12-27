#!/usr/bin/env python3
"""Regenera hpsi_ataque_fracos.ipynb: celula unica com os modulos
testados embutidos. Padrao HPSI_FASE=alocacao (CPU, nao gasta GPU);
fases GPU exigem confirmacoes explicitas (celula_kaggle.py)."""
import json
import os

AQUI = os.path.dirname(os.path.abspath(__file__))
MODULOS = ["contabilidade", "quant_ataque", "calibracao", "triagem",
           "celula_kaggle"]

linhas = ["# HPSI ataque aos fracos — celula unica (NAO executada na geracao)\n",
          "# Ordem PREREG.md: alocacao -> paridade -> fatia -> subconjunto -> completo\n",
          "import os, sys\n"]
for nome in MODULOS:
    src = open(os.path.join(AQUI, nome + ".py")).read()
    linhas.append(f"open({nome + '.py'!r}, 'w').write({src!r})\n")
linhas.append("os.environ.setdefault('HPSI_FASE', 'alocacao')\n")
linhas.append("os.environ.setdefault('HPSI_ROOT', '/kaggle/working/hpsi-ataque-fracos')\n")
linhas.append("os.environ.setdefault('HPSI_CENARIO', 'S0_CAL')\n")
linhas.append("import celula_kaggle\n")
linhas.append("celula_kaggle.congelar_alocacoes()\n")
linhas.append("celula_kaggle.checar_paridade_cpu()\n")

nb = {"cells": [{"cell_type": "code", "execution_count": None,
                 "metadata": {}, "outputs": [],
                 "source": "".join(linhas)}],
      "metadata": {"kernelspec": {"display_name": "Python 3",
                                  "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3"}},
      "nbformat": 4, "nbformat_minor": 5}
with open(os.path.join(AQUI, "hpsi_ataque_fracos.ipynb"), "w") as f:
    json.dump(nb, f, indent=1)
print("hpsi_ataque_fracos.ipynb gerado")
