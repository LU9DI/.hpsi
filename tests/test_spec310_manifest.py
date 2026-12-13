import importlib.util, json, pathlib, tempfile, unittest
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
    def test_duplicate_json_keys_and_constants_rejected(self):
        # Rodada 18 pre-registered: {"synthetic":true,"synthetic":false}
        # parsed last-wins and validate()==[] before the fix.
        raw=json.dumps(GOOD)[:-1]+',"synthetic":true,"synthetic":false}'
        self.assertEqual(v.validate(json.loads(raw)),[])  # the hole
        with self.assertRaises(ValueError): v.loads(raw)
        nested=json.dumps(GOOD).replace('"perplexity_tolerance": 0.1',
            '"perplexity_tolerance": 999, "perplexity_tolerance": 0.1')
        with self.assertRaises(ValueError): v.loads(nested)
        for const in ("NaN","Infinity","-Infinity"):
            with self.assertRaises(ValueError):
                v.loads(json.dumps(GOOD).replace("0.1",const))
        self.assertEqual(v.validate(v.loads(json.dumps(GOOD))),[])
        with tempfile.TemporaryDirectory() as d:
            f=pathlib.Path(d)/"m.json"; f.write_text(raw)
            self.assertEqual(v.main([str(f)]),1)
            f.write_text(json.dumps(GOOD)); self.assertEqual(v.main([str(f)]),0)
            self.assertEqual(v.main([str(pathlib.Path(d)/"nope.json")]),1)
            self.assertEqual(v.main([]),2)
    def test_manifest_symlink_and_oversized_rejected(self):
        # Rodada 19 pre-registered: symlink to a valid manifest and a
        # >1MB manifest were both accepted before the fix.
        import os
        with tempfile.TemporaryDirectory() as d:
            f=pathlib.Path(d)/"m.json"; f.write_text(json.dumps(GOOD))
            link=pathlib.Path(d)/"link.json"; os.symlink(f,link)
            self.assertEqual(v.main([str(link)]),1)
            big=pathlib.Path(d)/"big.json"
            big.write_text(json.dumps(GOOD)+" "*1_000_001)
            self.assertEqual(v.main([str(big)]),1)
            self.assertEqual(v.main([str(f)]),0)
    def test_control_chars_rejected(self):
        for b in ({**GOOD,"baseline":"int4\x1b[31m"},{**GOOD,"prompts":["p\nq"]},
                  {**GOOD,"tensor_inventory":["w\x00"]},{**GOOD,"hardware":"cpu\t"}):
            self.assertTrue(v.validate(b),b)
    def test_seed_range_rejected(self):
        for b in ({**GOOD,"seeds":[-1]},{**GOOD,"seeds":[2**31]}):
            self.assertTrue(v.validate(b),b)
        self.assertEqual(v.validate({**GOOD,"seeds":[0,2**31-1]}),[])
    def test_bidi_format_controls_rejected(self):
        for b in ({**GOOD,"baseline":"int4\u202e"}, {**GOOD,"prompts":["p\u2066q"]},
                  {**GOOD,"hardware":"\ufeffcpu"}, {**GOOD,"tensor_inventory":["w\u202a"]}):
            self.assertTrue(v.validate(b),b)
        self.assertEqual(v.validate(GOOD),[])
    def test_list_caps_rejected(self):
        for b in ({**GOOD,"prompts":[f"p{i}" for i in range(10001)]},
                  {**GOOD,"seeds":list(range(10001))},
                  {**GOOD,"tensor_inventory":[f"w{i}" for i in range(100001)]}):
            self.assertTrue(v.validate(b))
        self.assertEqual(v.validate(GOOD),[])
    def test_string_length_caps_rejected(self):
        for b in ({**GOOD,"baseline":"x"*10001},{**GOOD,"prompts":["p"*10001]},
                  {**GOOD,"tensor_inventory":["w"*1001]},{**GOOD,"hardware":"h"*10001}):
            self.assertTrue(v.validate(b))
        self.assertEqual(v.validate({**GOOD,"prompts":["p"*10000]}),[])
    def test_zero_width_controls_rejected(self):
        for b in ({**GOOD,"baseline":"int\u200b4"},{**GOOD,"prompts":["p\u2060q"]},
                  {**GOOD,"tensor_inventory":["w\u200d"]}):
            self.assertTrue(v.validate(b),b)
        self.assertEqual(v.validate(GOOD),[])
    def test_inventory_path_traversal_rejected(self):
        for b in ({**GOOD,"tensor_inventory":["../w"]},{**GOOD,"tensor_inventory":["/etc/w"]},
                  {**GOOD,"tensor_inventory":["a/../../w"]}):
            self.assertTrue(v.validate(b),b)
        self.assertEqual(v.validate({**GOOD,"tensor_inventory":["a/w.bin"]}),[])
    def test_nfc_duplicate_entries_rejected(self):
        for b in ({**GOOD,"prompts":["caf\u00e9","cafe\u0301"]},
                  {**GOOD,"tensor_inventory":["w\u00e9","we\u0301"]}):
            self.assertTrue(v.validate(b),b)
        self.assertEqual(v.validate(GOOD),[])
    def test_inventory_canonical_path_rejected(self):
        for bad in ("./w","a/./w","a//w","a/","C:/w","a\\w"," w"):
            self.assertTrue(v.validate({**GOOD,"tensor_inventory":[bad]}),bad)
        self.assertEqual(v.validate({**GOOD,"tensor_inventory":["a/w.bin"]}),[])
    def test_non_nfc_fields_rejected(self):
        for b in ({**GOOD,"baseline":"cafe\u0301"},{**GOOD,"prompts":["cafe\u0301"]},
                  {**GOOD,"tensor_inventory":["we\u0301"]}):
            self.assertTrue(v.validate(b),b)
        self.assertEqual(v.validate({**GOOD,"baseline":"caf\u00e9"}),[])
    def test_prompts_canonical_whitespace_rejected(self):
        for bad in (" p","p "," p "):
            self.assertTrue(v.validate({**GOOD,"prompts":[bad]}),bad)
        self.assertEqual(v.validate(GOOD),[])
    def test_string_fields_canonical_whitespace_rejected(self):
        for k in ("conversion_command","baseline","hardware"):
            self.assertTrue(v.validate({**GOOD,k:" "+GOOD[k]}),k)
        self.assertEqual(v.validate(GOOD),[])
    def test_lone_surrogates_rejected(self):
        for b in ({**GOOD,"baseline":"int\ud8004"},{**GOOD,"prompts":["p\udfff"]},
                  {**GOOD,"tensor_inventory":["w\ud800"]}):
            self.assertTrue(v.validate(b),b)
        self.assertEqual(v.validate(GOOD),[])
    def test_unicode_noncharacters_rejected(self):
        for b in ({**GOOD,"baseline":"int\ufffe4"},{**GOOD,"prompts":["p\ufdd0"]},
                  {**GOOD,"tensor_inventory":["w\uffff"]}):
            self.assertTrue(v.validate(b),b)
        self.assertEqual(v.validate(GOOD),[])
if __name__=="__main__": unittest.main()
