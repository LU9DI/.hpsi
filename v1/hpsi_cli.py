#!/usr/bin/env python3
"""HPSI v1 local CLI: index/query/redact/proxy. Stdlib only, nothing leaves machine except proxy upstream user configures."""
import argparse, hashlib, json, os, re, sqlite3, sys, urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
MAX_BODY=1<<20; MAX_RESPONSE=4<<20; PROXY_TIMEOUT=30
_SENSITIVE=re.compile(r'(?i)(api[_-]?key|access[_-]?key|private[_-]?key|client[_-]?secret|token|secret|password|passwd|authorization|credential)')
SECRET=re.compile(r'(?i)("(?:[^"]*(?:api[_-]?key|access[_-]?key|private[_-]?key|client[_-]?secret|token|secret|password|passwd|authorization|credential)[^"]*)"\s*:\s*)"(?:[^"\\]|\\.)*"|\b([A-Za-z0-9_.-]*(?:api[_-]?key|access[_-]?key|private[_-]?key|client[_-]?secret|token|secret|password|passwd|authorization|credential)[A-Za-z0-9_.-]*)\s*[:=]\s*(?:"(?:[^"\\]|\\.)*"|\S+)|\bBearer\s+\S+|sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}')
def _redact_text(t):
 t=re.sub(r'(?i)\bBearer\s+\S+','Bearer [REDACTED]',t)
 return SECRET.sub(lambda m:(m.group(1)+'"[REDACTED]"') if m.group(1) else (m.group(2)+'=[REDACTED]') if m.group(2) else '[REDACTED]',t)
def _redact_obj(o):
 if isinstance(o,dict): return {k:('[REDACTED]' if _SENSITIVE.search(str(k)) else _redact_obj(v)) for k,v in o.items()}
 if isinstance(o,list): return [_redact_obj(v) for v in o]
 if isinstance(o,str): return _redact_text(o)
 return o
def redact(t):
 try: return json.dumps(_redact_obj(json.loads(t)),ensure_ascii=False)
 except Exception: return _redact_text(t)
def db(repo):
 p=os.path.join(repo,'.hpsi-v1'); os.makedirs(p,exist_ok=True)
 c=sqlite3.connect(os.path.join(p,'index.db')); c.execute('CREATE TABLE IF NOT EXISTS chunks(path TEXT,line INT,text TEXT,hash TEXT)'); return c
def index(repo):
 c=db(repo); c.execute('DELETE FROM chunks'); n=0
 for root,dirs,files in os.walk(repo):
  dirs[:]=[d for d in dirs if d not in {'.git','.hpsi-v1','__pycache__','node_modules'}]
  for f in files:
   if not f.endswith(('.py','.md','.txt','.js','.ts','.json','.toml')): continue
   p=os.path.join(root,f)
   try: lines=open(p,errors='ignore').read().splitlines()
   except: continue
   rel=os.path.relpath(p,repo)
   for i in range(0,len(lines),40):
    txt='\n'.join(lines[i:i+40]); c.execute('INSERT INTO chunks VALUES(?,?,?,?)',(rel,i+1,txt,hashlib.sha256(txt.encode()).hexdigest())); n+=1
 c.commit(); print(json.dumps({'indexed_chunks':n,'repo':repo}))
def query(repo,q,top=5):
 c=db(repo); terms=[t.lower() for t in re.findall(r'\w+',q) if len(t)>2]
 rows=c.execute('SELECT path,line,text FROM chunks').fetchall()
 scored=[]
 for path,line,text in rows:
  s=sum(text.lower().count(t)+ (3 if t in path.lower() else 0) for t in terms)
  if s: scored.append((s,path,line,text))
 scored.sort(reverse=True)
 print(json.dumps([{'path':p,'linha_inicio':l,'score':s,'trecho':redact(t[:800])} for s,p,l,t in scored[:top]],ensure_ascii=False))
def proxy(port,upstream):
 class H(BaseHTTPRequestHandler):
  def do_POST(self):
   try: length=int(self.headers.get('Content-Length',0))
   except ValueError: length=-1
   if length<0 or length>MAX_BODY:
    data=b'{"error":"body too large"}'; self.send_response(413); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data); return
   body=redact(self.rfile.read(length).decode(errors='ignore')).encode()
   req=urllib.request.Request(upstream+self.path,data=body,headers={'Content-Type':'application/json'})
   try:
    with urllib.request.urlopen(req,timeout=PROXY_TIMEOUT) as r:
     data=r.read(MAX_RESPONSE+1)
     if len(data)>MAX_RESPONSE: raise ValueError('upstream response too large')
     self.send_response(r.status)
   except Exception as e: data=json.dumps({'error':str(e)}).encode(); self.send_response(502)
   self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
  def log_message(self,*a): pass
 print(f'HPSI proxy localhost:{port} -> {upstream} (redaction on)'); HTTPServer(('127.0.0.1',port),H).serve_forever()
if __name__=='__main__':
 a=argparse.ArgumentParser(prog='hpsi'); s=a.add_subparsers(dest='cmd',required=True)
 for name in ('index','query'):
  p=s.add_parser(name); p.add_argument('repo'); 
  if name=='query': p.add_argument('q'); p.add_argument('--top-k',type=int,default=5)
 p=s.add_parser('redact'); p.add_argument('text')
 p=s.add_parser('proxy'); p.add_argument('--port',type=int,default=8787); p.add_argument('--upstream',required=True)
 x=a.parse_args()
 if x.cmd=='index': index(x.repo)
 elif x.cmd=='query': query(x.repo,x.q,x.top_k)
 elif x.cmd=='redact': print(redact(x.text))
 else: proxy(x.port,x.upstream)
