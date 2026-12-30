#!/usr/bin/env python3
"""HPSI v1 local CLI: index/query/redact/proxy. Stdlib only, nothing leaves machine except proxy upstream user configures."""
import argparse, hashlib, json, os, re, sqlite3, sys, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
MAX_BODY=1<<20; MAX_RESPONSE=4<<20; PROXY_TIMEOUT=30
# Sensitive key names: credential words anywhere in the key, `auth` as a
# name segment (auth, auth_token, x-auth; not `author`), and any key
# ending in the `_key` suffix (signing_key, custom_key; not `monkey`)
# or camelCase `Key` suffix (signingKey).
_SENSITIVE=re.compile(r'(?i)(api[_-]?key|access[_-]?key|private[_-]?key|client[_-]?secret|(?:^|[_-])token(?:$|[_-])|secret|password|passwd|authorization|credential|cookie|jwt|session|bearer|dsn|connection[_-]?string|(?:^|[_-])auth(?:$|[_-]))')
_KEYWORD=r'(?:api[_-]?key|access[_-]?key|private[_-]?key|client[_-]?secret|(?<![A-Za-z])token(?![A-Za-z])|(?<=[a-z])Token(?![A-Za-z])|secret|password|passwd|authorization|credential|cookie|jwt|session|bearer|dsn|connection[_-]?string|(?<![A-Za-z])auth(?![A-Za-z]))'
SECRET=re.compile(r'(?i)("(?:[^"]*(?:'+_KEYWORD+r')[^"]*|[^"]*_key)"\s*:\s*)"(?:[^"\\]|\\.)*"|\b([A-Za-z0-9_.-]*(?:'+_KEYWORD+r')[A-Za-z0-9_.-]*|[A-Za-z0-9_.-]*_key)\s*[:=]\s*(?:"(?:[^"\\]|\\.)*"|\S+)|\bBearer\s+\S+|eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+|sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}')
def _sensitive_key(k):
 s=str(k)
 return bool(_SENSITIVE.search(s) or s.lower().endswith('_key') or re.search(r'[a-z](?:Key|Token)$',s))
def _redact_text(t):
 # Cookie/Set-Cookie header values run to end of line (a=b; c=d).
 t=re.sub(r'(?im)^(\s*(?:set-)?cookie\s*:\s*).+$',r'\1[REDACTED]',t)
 t=re.sub(r'(?i)\bBearer\s+\S+','Bearer [REDACTED]',t)
 return SECRET.sub(lambda m:(m.group(1)+'"[REDACTED]"') if m.group(1) else (m.group(2)+'=[REDACTED]') if m.group(2) else '[REDACTED]',t)
def _redact_obj(o):
 if isinstance(o,dict): return {k:('[REDACTED]' if _sensitive_key(k) else _redact_obj(v)) for k,v in o.items()}
 if isinstance(o,list): return [_redact_obj(v) for v in o]
 if isinstance(o,str): return _redact_text(o)
 return o
def redact(t):
 try: return json.dumps(_redact_obj(json.loads(t)),ensure_ascii=False)
 except Exception: return _redact_text(t)
def _read_chunked(rfile,limit=MAX_BODY):
 """Decode a chunked request body, bounded by limit.

 Raises OverflowError past the limit and ValueError on malformed
 framing; callers must fail closed instead of forwarding an empty
 or partial body upstream.
 """
 body=bytearray()
 while True:
  line=rfile.readline(8192)
  if not line or (len(line)>=8192 and not line.endswith(b'\n')): raise ValueError('bad chunk size line')
  try: size=int(line.strip().split(b';',1)[0],16)
  except ValueError: raise ValueError('bad chunk size')
  if size<0: raise ValueError('bad chunk size')
  if size==0:
   for _ in range(100):
    trailer=rfile.readline(8192)
    if trailer in (b'\r\n',b'\n',b''): break
   else: raise ValueError('too many trailers')
   return bytes(body)
  if len(body)+size>limit: raise OverflowError('body too large')
  chunk=rfile.read(size)
  if len(chunk)!=size: raise ValueError('short chunk')
  body+=chunk
  if rfile.read(2)!=b'\r\n': raise ValueError('bad chunk terminator')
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
def _forward_auth_headers(headers):
 # Only Authorization and X-Api-Key go to the configured upstream.
 # Values are never logged, echoed or persisted; reject control chars.
 out={}
 for name in ('Authorization','X-Api-Key'):
  val=headers.get(name)
  if val and len(val)<=8192 and not any(ord(c)<32 or ord(c)==127 for c in val):
   out[name]=val
 return out
def _origin(url):
 p=urllib.parse.urlsplit(url)
 scheme=p.scheme.lower(); host=(p.hostname or '').lower()
 port=p.port or {'http':80,'https':443}.get(scheme)
 return scheme,host,port
class _OriginBoundRedirectHandler(urllib.request.HTTPRedirectHandler):
 # Never follow a 30x to a different origin: urllib copies Authorization
 # and X-Api-Key onto the redirected request by default. Same-origin
 # redirects keep normal urllib behaviour.
 def __init__(self,upstream):
  super().__init__(); self.allowed=_origin(upstream)
 def redirect_request(self,req,fp,code,msg,headers,newurl):
  target=urllib.parse.urljoin(req.full_url,newurl)
  if _origin(target)!=self.allowed:
   raise ValueError('cross-origin redirect refused')
  return super().redirect_request(req,fp,code,msg,headers,newurl)
def proxy(port,upstream,serve=True):
 opener=urllib.request.build_opener(_OriginBoundRedirectHandler(upstream))
 class H(BaseHTTPRequestHandler):
  def _send_json(self,status,data):
   self.send_response(status); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
  def _reject(self,status,data):
   # Refuse without forwarding; drain unread body briefly so the
   # error response is not lost to a RST on close.
   self._send_json(status,data)
   try:
    self.connection.shutdown(1)
    self.connection.settimeout(0.3)
    while self.connection.recv(4096): pass
   except OSError: pass
  def do_POST(self):
   if 'chunked' in self.headers.get('Transfer-Encoding','').lower():
    # Chunked bodies have no Content-Length: decode them (bounded)
    # or refuse. Never silently forward an empty body upstream, and
    # refuse Content-Length+chunked together (ambiguous framing).
    if self.headers.get('Content-Length') is not None:
     self._reject(400,b'{"error":"ambiguous body framing"}'); return
    try: raw=_read_chunked(self.rfile)
    except OverflowError:
     self._reject(413,b'{"error":"body too large"}'); return
    except Exception:
     self._reject(400,b'{"error":"bad chunked body"}'); return
   else:
    try: length=int(self.headers.get('Content-Length',0))
    except ValueError: length=-1
    if length<0 or length>MAX_BODY:
     self._reject(413,b'{"error":"body too large"}'); return
    raw=self.rfile.read(length)
   body=redact(raw.decode(errors='ignore')).encode()
   fwd={'Content-Type':'application/json'}; fwd.update(_forward_auth_headers(self.headers))
   req=urllib.request.Request(upstream+self.path,data=body,headers=fwd)
   try:
    with opener.open(req,timeout=PROXY_TIMEOUT) as r:
     data=r.read(MAX_RESPONSE+1)
     if len(data)>MAX_RESPONSE: raise ValueError('upstream response too large')
     status=r.status
   except Exception as e: data=json.dumps({'error':str(e)}).encode(); status=502
   self._send_json(status,data)
  def log_message(self,*a): pass
 server=HTTPServer(('127.0.0.1',port),H)
 print(f'HPSI proxy localhost:{server.server_port} -> {upstream} (redaction on)')
 if serve: server.serve_forever()
 return server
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
