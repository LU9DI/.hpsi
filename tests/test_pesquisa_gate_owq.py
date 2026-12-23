"""Cobertura CI dos testes CPU da pesquisa gate-OWQ.

Os scripts sao funcoes puras com runner __main__ fora de tests/, logo o
`unittest discover -s tests` do workflow nunca os alcancava. Este wrapper
os executa via subprocesso; skip limpo onde a pasta nao existe (main),
falha real vira anotacao unittest de verdade.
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
        for s in presentes:
            r = subprocess.run([sys.executable, os.path.join(ROOT, s)],
                               capture_output=True, text=True,
                               timeout=900, cwd=ROOT)
            self.assertEqual(r.returncode, 0,
                             f"{s}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")


if __name__ == "__main__":
    unittest.main()
