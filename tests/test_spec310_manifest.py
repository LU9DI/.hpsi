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
    def test_strict_types_rejected(self):
        import math
        bads=[{**GOOD,"thresholds":{**GOOD["thresholds"],"perplexity_tolerance":math.nan}},
              {**GOOD,"thresholds":{**GOOD["thresholds"],"memory_budget":-1}},
              {**GOOD,"thresholds":{**GOOD["thresholds"],"throughput_budget":True}},
              {**GOOD,"seeds":[True]},{**GOOD,"tensor_inventory":"w"},
              {**GOOD,"prompts":[""]},{**GOOD,"syntetic":True}]
        for b in bads: self.assertTrue(v.validate(b),b)
    def test_strict_string_fields_and_duplicates_rejected(self):
        # Rodada 15 pre-registered: all accepted before the fix.
        bads=[{**GOOD,"baseline":123},{**GOOD,"hardware":True},
              {**GOOD,"conversion_command":"   "},
              {**GOOD,"container_hash":int("1"*64)},
              {**GOOD,"thresholds":{**GOOD["thresholds"],"perplexity_tolerence":999}},
              {**GOOD,"tensor_inventory":["w","w"]},
              {**GOOD,"prompts":["p"," p "]},{**GOOD,"seeds":[0,0]},
              {**GOOD,"synthetic":0},{**GOOD,"analytic":[]}]
        for b in bads: self.assertTrue(v.validate(b),b)
        self.assertEqual(v.validate({**GOOD,"synthetic":False,"analytic":False}),[])
    def test_container_identical_to_source_rejected(self):
        # Rodada 17 pre-registered: identical hash accepted before fix;
        # same bytes as source checkpoint means no .hpsi conversion happened.
        self.assertTrue(v.validate({**GOOD,"container_hash":GOOD["source_checkpoint_hash"]}))
if __name__=="__main__": unittest.main()
