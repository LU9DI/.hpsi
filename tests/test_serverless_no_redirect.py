import importlib.util, pathlib, sys, threading, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
P=pathlib.Path(__file__).resolve().parents[1]/"serverless/hpsi_serverless.py"
spec=importlib.util.spec_from_file_location("srv",P); srv=importlib.util.module_from_spec(spec); sys.modules["srv"]=srv; spec.loader.exec_module(srv)
class H(BaseHTTPRequestHandler):
 def do_POST(self):
  code=int(self.path[1:4]); self.send_response(code); self.send_header("Location","/target"); self.end_headers()
 def log_message(self,*a): pass
class T(unittest.TestCase):
 def test_redirects_refused(self):
  s=HTTPServer(("127.0.0.1",0),H); threading.Thread(target=s.serve_forever,daemon=True).start()
  try:
   for code in (301,302,307,308):
    with self.assertRaises(Exception): srv._http_post(f"http://127.0.0.1:{s.server_port}/{code}",{}, "k",1)
  finally: s.shutdown()
 def test_per_token_not_redacted(self): self.assertIn("per_token",srv.redact("per_token = 4"))
if __name__=="__main__": unittest.main()
