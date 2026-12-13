import importlib.util, json, pathlib, tempfile, unittest
spec=importlib.util.spec_from_file_location("prep",pathlib.Path(__file__).parent.parent/"benchmarks/prepare_layer_error.py")
prep=importlib.util.module_from_spec(spec);spec.loader.exec_module(prep)
class TestPrepare(unittest.TestCase):
    def test_absent_fixture_fails_without_download(self):
        ok,rep=prep.check("/nonexistent/model.bin","/nonexistent/tok.json")
        self.assertFalse(ok); self.assertIn("absent",rep["error"])
        self.assertEqual(rep["expected_size"],166_029_852)
    def test_wrong_size_and_bad_tokenizer_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            m=pathlib.Path(d)/"m.bin"; m.write_bytes(b"x"*10)
            t=pathlib.Path(d)/"t.json"; t.write_text("{}")
            ok,rep=prep.check(m,t); self.assertFalse(ok); self.assertIn("size",rep["error"])
if __name__=="__main__": unittest.main()
