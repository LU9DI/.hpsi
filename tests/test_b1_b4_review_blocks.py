import importlib.util, json, struct, tempfile, unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location("hpsi_cli",Path(__file__).parents[1]/"v1/hpsi_cli.py")
cli=importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
from hpsi.memory.weights_stream import SafetensorsSource
from hpsi.memory.universal_format import UniversalSource
from hpsi.memory.memory_core import IntegrityError

class B1(unittest.TestCase):
 def test_json_arbitrary_secrets(self):
  payload={"api_key":"ordinary-secret-value","nested":{"password":"hunter2","OPENAI_API_KEY":"x1","GEMINI_API_KEY":"x2","client_secret":"x3","private_key":"x4"},"Authorization":"Bearer abcdefghijklmnop","items":[{"token":"zzz"}]}
  out=cli.redact(json.dumps(payload))
  for secret in ["ordinary-secret-value","hunter2","x1","x2","x3","x4","abcdefghijklmnop","zzz"]:
   self.assertNotIn(secret,out)
 def test_text_bearer(self):
  self.assertNotIn("abcdefghijklmnop",cli.redact("Authorization: Bearer abcdefghijklmnop"))
  self.assertNotIn("hunter2",cli.redact('{"password": "hunter2"}'))

def write_st(path,header,payload=b""):
 raw=json.dumps(header).encode(); path.write_bytes(struct.pack("<Q",len(raw))+raw+payload)

class B4(unittest.TestCase):
 def test_safetensors_header_limit(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/"x.safetensors"; p.write_bytes(struct.pack("<Q",10**12)+b"{}")
   with self.assertRaises(ValueError): SafetensorsSource(p)
 def test_safetensors_offsets_shape_dtype(self):
  cases=[{"w":{"dtype":"F16","shape":[2],"data_offsets":[0,99]}},
         {"w":{"dtype":"BAD","shape":[1],"data_offsets":[0,2]}},
         {"w":{"dtype":"F16","shape":[3],"data_offsets":[0,4]}},
         {"a":{"dtype":"F16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}]
  for h in cases:
   with tempfile.TemporaryDirectory() as d:
    p=Path(d)/"x.safetensors"; write_st(p,h,b"\0"*8)
    with self.assertRaises(ValueError): SafetensorsSource(p)
 def test_universal_manifest_limit_and_structure(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d); (root/"manifest.json").write_bytes(b" "*(65<<20)); (root/"payload.bin").write_bytes(b"")
   with self.assertRaises(IntegrityError): UniversalSource(root)
  with tempfile.TemporaryDirectory() as d:
   root=Path(d); (root/"manifest.json").write_text('{"magic":1,"magic":2}'); (root/"payload.bin").write_bytes(b"")
   with self.assertRaises(Exception): UniversalSource(root)
if __name__=="__main__": unittest.main()
