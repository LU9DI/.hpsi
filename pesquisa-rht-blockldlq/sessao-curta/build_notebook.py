# Gera corrida_sessao_curta.ipynb a partir das fontes (fonte unica;
# notebook == .py). Celulas: pacotes, modelo/orcamento, montar
# Drive, quant_core, retomada, lazy_shards, corrida, baixar
# resultados.
import json
from pathlib import Path

HERE = Path(__file__).parent
core = (HERE / "quant_core.py").read_text()
retomada = (HERE / "retomada.py").read_text()
lazy = (HERE / "lazy_shards.py").read_text()
corrida = (HERE / "corrida_sessao_curta.py").read_text()


def md(src):
    return {"cell_type": "markdown", "metadata": {},
            "source": src.splitlines(keepends=True)}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


nb = {
    "cells": [
        md("# HPSI nova família SESSÃO-CURTA — RHT + BlockLDLQ INT4 "
           "(Colab T4)\n\n"
           "Gate inalterado: **≥3,50× em arquivo e PPL ≤+5% em cada "
           "janela e pooled**, teto 4,25 bpw, Qwen/Qwen2.5-14B. "
           "Variante p/ sessões gratuitas de 5–15 min: **não baixa o "
           "snapshot inteiro (29,6 GB)** — baixa só o shard de cada "
           "segmento, entrelaça passe base BF16 e quantizado por "
           "camada e grava segmento + checkpoint no **Google Drive** "
           "(`MyDrive/hpsi_nova_familia_sessao_curta/`, artefato "
           "~7,6 GB + hidden base 160 MiB; ~8 GB livres) a cada "
           "camada. Se desconectar, reabra e execute tudo de novo: "
           "retoma do último segmento válido sem rebaixar shards de "
           "camadas já gravadas. Na primeira execução o Colab pede "
           "autorização para montar o Drive (clique em "
           "permitir/conectar)."),
        code("import importlib.util, subprocess, sys\n"
             "faltando = [m for m in ('datasets', 'safetensors', "
             "'transformers', 'huggingface_hub')\n"
             "            if importlib.util.find_spec(m) is None]\n"
             "if faltando:\n"
             "    subprocess.check_call([sys.executable, '-m', 'pip', "
             "'install', '-q', *faltando])\n"
             "print('pacotes ok')\n"),
        code("# Modelo desta sessao (um por corrida decisiva) +\n"
             "# orcamento suave de sessao: nao comeca camada que\n"
             "# provavelmente nao termina (0 = sem parada suave).\n"
             "# Ajuste: sessao morrendo em ~5 min -> 240; estavel -> 0.\n"
             "import os\n"
             "MODEL = 'Qwen/Qwen2.5-14B'\n"
             "# MODEL = 'meta-llama/Llama-3.1-8B'   # gated: HF_TOKEN\n"
             "# MODEL = 'meta-llama/Llama-2-13b-hf' # gated: HF_TOKEN\n"
             "os.environ['HPSI_MODEL'] = MODEL\n"
             "os.environ['HPSI_SESSION_BUDGET_S'] = '480'\n"
             "print(MODEL, 'orcamento', "
             "os.environ['HPSI_SESSION_BUDGET_S'], 's')\n"),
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
        code("%%writefile /content/lazy_shards.py\n" + lazy),
        code(corrida),
        code("# Baixar o veredito (Drive). Nao baixar o .packed.\n"
             "from google.colab import files\n"
             "import glob, os\n"
             "for caminho in sorted(glob.glob(\n"
             "        '/content/drive/MyDrive/'\n"
             "        'hpsi_nova_familia_sessao_curta/*/results*.json')):\n"
             "    files.download(caminho)\n"),
    ],
    "metadata": {"accelerator": "GPU",
                 "colab": {"provenance": [], "gpuType": "T4"},
                 "kernelspec": {"display_name": "Python 3",
                                "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 0,
}
out = HERE / "corrida_sessao_curta.ipynb"
out.write_text(json.dumps(nb, indent=1))
print(out, out.stat().st_size, "bytes")
