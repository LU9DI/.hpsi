#!/usr/bin/env python3
"""HPSI v1 local CLI: index/query/redact/proxy. Stdlib only, nothing leaves machine except proxy upstream user configures."""
import argparse, hashlib, json, os, re, sqlite3, sys, urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
SECRET=re.compile(r'(?i)(api[_-]?key|token|secret|password|passwd|authorization)\s*[:=]\s*\S+|sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}')
def redact(t): return SECRET.sub(lambda m:'[REDACTED]',t)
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
   body=redact(self.rfile.read(int(self.headers.get('Content-Length',0))).decode(errors='ignore')).encode()
   req=urllib.request.Request(upstream+self.path,data=body,headers={'Content-Type':'application/json'})
   try:
    with urllib.request.urlopen(req) as r: data=r.read(); self.send_response(r.status)
   except Exception as e: data=json.dumps({'error':str(e)}).encode(); self.send_response(502)
   self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(data)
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
