#!/usr/bin/env python3
"""Regenera hpsi_bits_mistos.ipynb: celula unica com os modulos
testados embutidos (alocador/sensibilidade/quant_misto/celula_gpu).
Padrao: HPSI_FASE=alocacao (CPU, nao gasta GPU)."""
import json
import os

AQUI = os.path.dirname(os.path.abspath(__file__))
MODULOS = ["alocador", "sensibilidade", "quant_misto", "celula_gpu"]

linhas = ["# HPSI bits mistos — celula unica (NAO executada na geracao)\n",
          "# Ordem PREREG.md: alocacao -> fatia -> subconjunto -> completo\n",
          "import os, sys\n"]
for nome in MODULOS:
    src = open(os.path.join(AQUI, nome + ".py")).read()
    linhas.append(f"open({nome + '.py'!r}, 'w').write({src!r})\n")
linhas.append("os.environ.setdefault('HPSI_FASE', 'alocacao')\n")
linhas.append("os.environ.setdefault('HPSI_ROOT', '/kaggle/working/hpsi-v5')\n")
linhas.append("import celula_gpu\n")
linhas.append("celula_gpu.congelar_alocacao()\n")

nb = {"cells": [{"cell_type": "code", "execution_count": None,
                 "metadata": {}, "outputs": [],
                 "source": "".join(linhas)}],
      "metadata": {"kernelspec": {"display_name": "Python 3",
                                  "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3"}},
      "nbformat": 4, "nbformat_minor": 5}
with open(os.path.join(AQUI, "hpsi_bits_mistos.ipynb"), "w") as f:
    json.dump(nb, f, indent=1)
print("hpsi_bits_mistos.ipynb gerado")
