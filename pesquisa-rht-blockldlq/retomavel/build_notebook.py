# Gera corrida_retomavel.ipynb a partir das fontes (fonte unica;
# notebook == .py). Celulas: pacotes, modelo, montar Drive,
# quant_core, retomada, corrida, baixar resultados.
import json
from pathlib import Path

HERE = Path(__file__).parent
core = (HERE / "quant_core.py").read_text()
retomada = (HERE / "retomada.py").read_text()
corrida = (HERE / "corrida_retomavel.py").read_text()


def md(src):
    return {"cell_type": "markdown", "metadata": {},
            "source": src.splitlines(keepends=True)}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


nb = {
    "cells": [
        md("# HPSI nova família RETOMÁVEL — RHT + BlockLDLQ INT4 "
           "(Colab T4)\n\n"
           "Gate inalterado: **≥3,50× em arquivo e PPL ≤+5% em cada "
           "janela e pooled**, teto 4,25 bpw, Qwen/Qwen2.5-14B. "
           "O snapshot (29,6 GB) baixa **local** a cada sessão e "
           "não vai para o Drive; no **Google Drive** "
           "(`MyDrive/hpsi_nova_familia/`) ficam só o artefato "
           "segmentado (~7,6 GB), manifest e resultados — cabem "
           "no Drive gratuito de 15 GB com **~8 GB livres**. Se "
           "o runtime gratuito desconectar, reabra este notebook "
           "e execute tudo de novo — ele pula o que já validou e "
           "retoma da camada seguinte (o snapshot baixa local de "
           "novo). Na primeira execução o Colab pede autorização "
           "para montar o Drive (clique em permitir/conectar)."),
        code("import importlib.util, subprocess, sys\n"
             "faltando = [m for m in ('datasets', 'safetensors', "
             "'transformers', 'huggingface_hub')\n"
             "            if importlib.util.find_spec(m) is None]\n"
             "if faltando:\n"
             "    subprocess.check_call([sys.executable, '-m', 'pip', "
             "'install', '-q', *faltando])\n"
             "print('pacotes ok')\n"),
        code("# Modelo desta sessao (um por corrida decisiva)\n"
             "import os\n"
             "MODEL = 'Qwen/Qwen2.5-14B'\n"
             "# MODEL = 'meta-llama/Llama-3.1-8B'   # gated: HF_TOKEN\n"
             "# MODEL = 'meta-llama/Llama-2-13b-hf' # gated: HF_TOKEN\n"
             "os.environ['HPSI_MODEL'] = MODEL\n"
             "print(MODEL)\n"),
        code("# Montar o Google Drive (checkpoint de retomada).\n"
             "# Na 1a vez o Colab abre um popup pedindo autorizacao:\n"
             "# clique em 'Conectar ao Google Drive' / permitir.\n"
             "from google.colab import drive\n"
             "drive.mount('/content/drive')\n"
             "import os\n"
             "assert os.path.exists('/content/drive/MyDrive'), \\\n"
             "    'Drive nao montou: autorize o popup e rode de novo'\n"
             "print('Drive montado')\n"),
        code("%%writefile /content/quant_core.py\n" + core),
        code("%%writefile /content/retomada.py\n" + retomada),
        code(corrida),
        code("# Baixar o veredito (Drive). Nao baixar o .packed.\n"
             "from google.colab import files\n"
             "import glob, os\n"
             "for caminho in sorted(glob.glob(\n"
             "        '/content/drive/MyDrive/hpsi_nova_familia/*/'\n"
             "        'results*.json')):\n"
             "    files.download(caminho)\n"),
    ],
    "metadata": {"accelerator": "GPU",
                 "colab": {"provenance": [], "gpuType": "T4"},
                 "kernelspec": {"display_name": "Python 3",
                                "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 0,
}
out = HERE / "corrida_retomavel.ipynb"
out.write_text(json.dumps(nb, indent=1))
print(out, out.stat().st_size, "bytes")
