"""Cobertura CI dos testes CPU da pesquisa gate-OWQ.

Os scripts sao funcoes puras com runner __main__ fora de tests/, logo o
`unittest discover -s tests` do workflow nunca os alcancava. Este wrapper
os executa via subprocesso; skip limpo onde a pasta nao existe (main),
falha real vira anotacao unittest de verdade. Cada script e um subTest
e a saida completa vai p/ o log do CI (sem isso, falha no runner so
aparecia como "exit code 1" sem causa reproduzivel).
"""
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = [
    "pesquisa-codebook-owq/test_smoke_codebook.py",
    "pesquisa-codebook-owq/gate-owq/test_gate_owq.py",
    "pesquisa-codebook-owq/gate-owq/test_kernel_direto.py",
]


class TestPesquisaGateOwq(unittest.TestCase):
    def test_scripts_pesquisa(self):
        presentes = [s for s in SCRIPTS
                     if os.path.exists(os.path.join(ROOT, s))]
        if not presentes:
            self.skipTest("pesquisa gate-owq ausente nesta branch")
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        for s in presentes:
            with self.subTest(script=s):
                r = subprocess.run([sys.executable, os.path.join(ROOT, s)],
                                   capture_output=True, text=True,
                                   timeout=900, cwd=ROOT, env=env)
                print(f"== {s} exit={r.returncode}\n{r.stdout}",
                      file=sys.stdout, flush=True)
                if r.stderr:
                    print(f"== {s} stderr\n{r.stderr}",
                          file=sys.stderr, flush=True)
                if r.returncode != 0:
                    # anotacao legivel via API de check-runs (log do job
                    # exige admin; sem isto a falha era so "exit code 1")
                    tail = (r.stdout[-1500:] + "\n" + r.stderr[-1500:])
                    esc = tail.replace("%", "%25").replace(
                        "\r", "%0D").replace("\n", "%0A")
                    print(f"::error title=pesquisa gate-owq {s} "
                          f"exit={r.returncode}::{esc}", flush=True)
                self.assertEqual(
                    r.returncode, 0,
                    f"{s} exit={r.returncode}\n"
                    f"stdout(tail):\n{r.stdout[-4000:]}\n"
                    f"stderr(tail):\n{r.stderr[-4000:]}")


if __name__ == "__main__":
    unittest.main()
