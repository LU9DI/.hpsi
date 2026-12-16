import copy, importlib.util, pathlib, unittest
ROOT=pathlib.Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("fr", ROOT/"tools/hpsi_final_readiness.py")
fr=importlib.util.module_from_spec(spec); spec.loader.exec_module(fr)
class TestReadiness(unittest.TestCase):
    def setUp(self): self.events=fr.load_events()
    def test_chain_and_projection(self):
        fr.verify_chain(self.events)
        s=fr.project(self.events)
        self.assertEqual(s["G0"],"PASS"); self.assertEqual(s["CI"],"PASS")
        self.assertEqual(s["FIXTURE_REPRODUCTION"],"PASS_WITH_RESTRICTIONS")
        self.assertEqual(s["FINAL_GO"],"BLOCKED")
    def test_verify(self): self.assertEqual(fr.verify()["G9"],"NOT_APPROVED")
    def test_mutation_tamper(self):
        e=copy.deepcopy(self.events); e[0]["payload"]["state"]="FAIL"
        with self.assertRaises(fr.ReadinessError): fr.verify_chain(e)
    def test_mutation_reorder(self):
        e=copy.deepcopy(self.events); e[1],e[2]=e[2],e[1]
        with self.assertRaises(fr.ReadinessError): fr.verify_chain(e)
    def test_mutation_delete(self):
        e=copy.deepcopy(self.events); del e[3]
        with self.assertRaises(fr.ReadinessError): fr.verify_chain(e)
    def test_mutation_duplicate(self):
        e=copy.deepcopy(self.events); e.insert(2,copy.deepcopy(e[2]))
        with self.assertRaises(fr.ReadinessError): fr.verify_chain(e)
    def test_mutation_final_go_flip(self):
        e=copy.deepcopy(self.events)
        for x in e:
            if x["type"]=="STATE_RECONCILED": x["payload"]["final_go"]=True
        with self.assertRaises(fr.ReadinessError): fr.project(e)
if __name__=="__main__": unittest.main()
