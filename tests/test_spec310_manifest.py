import importlib.util, pathlib, unittest
spec=importlib.util.spec_from_file_location("v",pathlib.Path(__file__).parent.parent/"tools/validate_minimal_artifact.py")
v=importlib.util.module_from_spec(spec); spec.loader.exec_module(v)
GOOD={"source_checkpoint_hash":"a"*64,"conversion_command":"convert x","container_hash":"b"*64,
"tensor_inventory":["w"],"baseline":"int4","hardware":"cpu","prompts":["p"],"seeds":[0],
"thresholds":{"perplexity_tolerance":0.1,"throughput_budget":1,"memory_budget":1}}
class TestSpec310(unittest.TestCase):
    def test_good_manifest_valid_but_g0_not_approved(self):
        self.assertEqual(v.validate(GOOD),[])
    def test_synthetic_and_missing_threshold_rejected(self):
        self.assertTrue(v.validate({**GOOD,"synthetic":True}))
        bad=dict(GOOD); bad["thresholds"]={}
        self.assertTrue(v.validate(bad))
        self.assertTrue(v.validate({**GOOD,"container_hash":"xyz"}))
if __name__=="__main__": unittest.main()
