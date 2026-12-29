"""Regressao runner: import llama_cpp antes do download do modelo."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestRunnerImportOrder(unittest.TestCase):
    def test_llama_import_before_model_download(self):
        src = (ROOT / "benchmarks" / "dnm-runner" /
               "run_hpsi.py").read_text()
        main = src.split("def main():", 1)[1]
        self.assertLess(main.index("from llama_cpp import Llama"),
                        main.index("baixar_modelo(a.model)"))


if __name__ == "__main__":
    unittest.main()
