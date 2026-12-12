"""Feature 027 benchmark: whole-model perplexity of scaled additive.

Pythia-70m (canonical fixture, size+SHA-256 verified, model and
tokenizer stay outside Git) with a NumPy GPT-NeoX forward and byte-level
BPE from the official tokenizer.json (roundtrip checked). Variants at
the same nominal rate: FP16 reference, INT2/INT4, plain additive
2/4 stages, scaled additive (group=128) 2/4, scaled+calibration
(diagonal moments from a calibration text disjoint from the eval text)
2/4, and linears+embeddings at 4 stages. bpw counts codes+codebooks+
scales (packed+scales for INT). Dense decode is used only to measure
quality here; kernel latency/memory are measured separately through
the lookup kernels with KernelStats/tracemalloc. This does not approve
D-15 G0: one 70M model on 512 eval tokens is a cause-isolation
measurement, not evidence for heavy models locally.

Usage: python3 benchmarks/feature027.py --model-file PATH
       --tokenizer-file PATH [--variants a,b] [--out-dir DIR]
       python3 benchmarks/feature027.py --smoke [--out-dir DIR]
"""
from __future__ import annotations
import argparse, hashlib, json, math, re, struct, sys, time, tracemalloc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from hpsi import codec

EXPECTED_SIZE = 166_029_852
EXPECTED_SHA256 = "3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd"
SAMPLE_SIZE, ITERATIONS = 32768, 10

def make_tokenizer(tok):
    vocab=tok['model']['vocab']; merges=[tuple(m.split(' ')) for m in tok['model']['merges']]
    rank={p:i for i,p in enumerate(merges)}
    def b2u_map():
        bs=list(range(33,127))+list(range(161,173))+list(range(174,256)); cs=bs[:]; n=0
        for b in range(256):
            if b not in bs: bs.append(b); cs.append(256+n); n+=1
        return dict(zip(bs,[chr(c) for c in cs]))
    b2u=b2u_map(); u2b={v:k for k,v in b2u.items()}
    pat=re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+")
    def encode_text(text):
        ids=[]
        for chunk in pat.findall(text):
            word=tuple(b2u[b] for b in chunk.encode('utf-8'))
            while len(word)>1:
                pairs=[(rank.get((word[i],word[i+1]),10**9),i) for i in range(len(word)-1)]
                r,i=min(pairs)
                if r==10**9: break
                word=word[:i]+(word[i]+word[i+1],)+word[i+2:]
            ids+=[vocab[w] for w in word]
        return ids
    inv={i:s for s,i in vocab.items()}
    def decode_ids(ids): return bytes(u2b[c] for i in ids for c in inv[i]).decode('utf-8',errors='replace')
    return encode_text, decode_ids

EVAL=("The history of the steam engine goes back to the first century AD, "
"but it was only in the eighteenth century that steam power became "
"practical for industry. Factories that had once depended on rivers "
"and water wheels could now be built near ports and coal mines, and "
"railways soon connected towns that had been days apart by road. "
"Engineers learned to measure pressure, temperature and efficiency, "
"and thermodynamics grew out of their attempts to understand why "
"some engines wasted less fuel than others. In the laboratory, "
"scientists discovered that heat and work are two forms of the same "
"thing, and that no machine can turn all of its heat into useful "
"work. These ideas changed physics, chemistry and engineering, and "
"they still govern every power station, refrigerator and jet engine "
"built today. When a modern turbine spins, it obeys the same laws "
"that governed the first pumping engines in the coal fields of "
"England, even though its materials and controls would have seemed "
"like magic to the men who built those early machines. ")*3
CAL=("Cooking rice well depends on the ratio of water to grain and on "
"letting the pot rest after the heat is turned off. A gardener in a dry "
"climate mulches the soil to slow evaporation and waters early in the "
"morning. The city council debated the new bus routes for three hours "
"before voting to add a night service for hospital workers. When she "
"opened the old wooden box she found letters, photographs and a small "
"brass key that fit no lock in the house. Farmers markets sell bread, "
"cheese, honey and vegetables picked the same morning. Learning a "
"musical instrument takes daily practice, patience and a good teacher "
"who corrects small mistakes before they become habits. ")*4
def ln(x,w,b):
    mu=x.mean(-1,keepdims=True); var=x.var(-1,keepdims=True)
    return (x-mu)/np.sqrt(var+1e-5)*w+b
erf=np.vectorize(math.erf)
def gelu(x): return 0.5*x*(1+erf(x/math.sqrt(2)))
def rotary(x,cos,sin):
    xr,xp=x[...,:16],x[...,16:]; half=8
    rot=np.concatenate([-xr[...,half:],xr[...,:half]],axis=-1)
    return np.concatenate([xr*cos+rot*sin,xp],axis=-1)
def forward(weights,ids,capture=None):
    seq=len(ids); h=weights['gpt_neox.embed_in.weight'][ids].copy()
    pos=np.arange(seq); inv_freq=1.0/(10000**(np.arange(0,16,2)/16))
    ang=np.outer(pos,inv_freq); emb=np.concatenate([ang,ang],axis=-1)
    cos,sin=np.cos(emb)[None],np.sin(emb)[None]
    mask=np.triu(np.ones((seq,seq),bool),1)
    for L in range(6):
        p=f'gpt_neox.layers.{L}.'
        a=ln(h,weights[p+'input_layernorm.weight'],weights[p+'input_layernorm.bias'])
        if capture is not None: capture[p+'attention.query_key_value.weight']=a
        qkv=a@weights[p+'attention.query_key_value.weight'].T+weights[p+'attention.query_key_value.bias']
        qkv=qkv.reshape(seq,8,3*64)
        q=qkv[:,:,:64].transpose(1,0,2); k=qkv[:,:,64:128].transpose(1,0,2); v=qkv[:,:,128:].transpose(1,0,2)
        q=rotary(q,cos,sin); k=rotary(k,cos,sin)
        att=q@k.transpose(0,2,1)/8.0; att=np.where(mask,-1e30,att)
        att-=att.max(-1,keepdims=True); att=np.exp(att); att/=att.sum(-1,keepdims=True)
        ao=(att@v).transpose(1,0,2).reshape(seq,512)
        if capture is not None: capture[p+'attention.dense.weight']=ao
        ao=ao@weights[p+'attention.dense.weight'].T+weights[p+'attention.dense.bias']
        m=ln(h,weights[p+'post_attention_layernorm.weight'],weights[p+'post_attention_layernorm.bias'])
        if capture is not None: capture[p+'mlp.dense_h_to_4h.weight']=m
        g=gelu(m@weights[p+'mlp.dense_h_to_4h.weight'].T+weights[p+'mlp.dense_h_to_4h.bias'])
        if capture is not None: capture[p+'mlp.dense_4h_to_h.weight']=g
        m=g@weights[p+'mlp.dense_4h_to_h.weight'].T+weights[p+'mlp.dense_4h_to_h.bias']
        h=h+ao+m
    h=ln(h,weights['gpt_neox.final_layer_norm.weight'],weights['gpt_neox.final_layer_norm.bias'])
    if capture is not None: capture['embed_out.weight']=h
    return h@weights['embed_out.weight'].T
def ppl(weights, ids):
    logits=forward(weights,ids)
    lp=logits[:-1]-logits[:-1].max(-1,keepdims=True)
    lp=lp-np.log(np.exp(lp).sum(-1,keepdims=True))
    nll=-lp[np.arange(len(ids)-1),ids[1:]].mean()
    return float(np.exp(nll)),float(nll)

LINEARS=[f'gpt_neox.layers.{L}.{s}.weight' for L in range(6) for s in
 ('attention.query_key_value','attention.dense','mlp.dense_h_to_4h','mlp.dense_4h_to_h')]
EMB=['gpt_neox.embed_in.weight','embed_out.weight']

def load_weights(path):
    data=open(path,'rb').read()
    if len(data)!=EXPECTED_SIZE: raise ValueError(f"fixture size {len(data)} != {EXPECTED_SIZE}")
    digest=hashlib.sha256(data).hexdigest()
    if digest!=EXPECTED_SHA256: raise ValueError(f"fixture sha256 {digest} != expected")
    hl=struct.unpack('<Q',data[:8])[0]; header=json.loads(data[8:8+hl]); base=8+hl
    W={}
    for k in header:
        if k=='__metadata__' or header[k]['dtype']!='F16' or not header[k]['shape']: continue
        s,en=header[k]['data_offsets']
        W[k]=np.frombuffer(data[base+s:base+en],dtype='<f2').reshape(header[k]['shape']).copy().astype(np.float32)
    return W

def decode_int(rep):
    m,n=rep.shape; per=8//rep.bits; u=np.empty((m,n),np.uint8)
    for i in range(per): u[:,i::per]=(rep.packed>>(i*rep.bits))&((1<<rep.bits)-1)
    q=u.astype(np.float32)-2**(rep.bits-1)
    return q*np.repeat(rep.scales.astype(np.float32),rep.group,axis=1)

def run_variant(W, ids, moments, label, kind, stages, scope):
    names=LINEARS+(EMB if scope=='linears+emb' else [])
    w2=dict(W); t=time.perf_counter(); art=0; mse=0.0; cnt=0
    for name in names:
        w=W[name]
        if kind=='int':
            rep=codec.quantize_int(w, stages); dec=decode_int(rep)
            art+=rep.packed.nbytes+rep.scales.nbytes
        elif kind=='plain':
            cb=codec.train_additive_codebooks(w,stages=stages,sample_size=SAMPLE_SIZE,iterations=ITERATIONS,init='kmeans++')
            rep=codec.encode_additive(w,cb); dec=codec.decode_additive_reference(rep)
            art+=rep.codes.nbytes+rep.codebooks.nbytes
        else:
            mom=moments.get(name) if kind=='scaled+calib' else None
            rep=codec.train_scaled_additive(w,stages,group=128,moments=mom,sample_size=SAMPLE_SIZE,iterations=ITERATIONS,init='kmeans++')
            dec=codec.decode_scaled_additive_reference(rep); art+=rep.artifact_bytes
        w2[name]=dec; mse+=float(((dec-w)**2).sum()); cnt+=w.size
    enc=time.perf_counter()-t; p,nll=ppl(w2,ids)
    row=dict(variant=label,ppl=p,nll=nll,encode_s=enc,artifact_mb=art/1e6,
             bpw=art*8/cnt,weight_mse=mse/cnt,scope=scope)
    print(label, {k:(round(v,4) if isinstance(v,float) else v) for k,v in row.items()}, flush=True)
    return row

def kernel_bench(shapes=((512,2048),(2048,512)),trials=7):
    rng=np.random.default_rng(27); rows=[]
    for shape in shapes:
        w=(rng.standard_normal(shape)*0.02).astype(np.float32)
        for batch in (1,64):
            x=rng.standard_normal((batch,shape[1])).astype(np.float32)
            reps={}
            cb=codec.train_additive_codebooks(w,stages=4,sample_size=16384,iterations=5,init='kmeans++')
            reps['additive4']=codec.encode_additive(w,cb)
            reps['scaled4']=codec.train_scaled_additive(w,4,sample_size=16384,iterations=5,init='kmeans++')
            reps['int4']=codec.quantize_int(w,4)
            fns={'additive4':codec.additive_lookup_kernel,
                 'scaled4':codec.scaled_additive_lookup_kernel,
                 'int4':codec.int_kernel}
            for name,rep in reps.items():
                times=[]; peak=0
                for _ in range(trials):
                    tracemalloc.start(); t=time.perf_counter()
                    fns[name](x,rep); times.append(time.perf_counter()-t)
                    peak=max(peak,tracemalloc.get_traced_memory()[1]); tracemalloc.stop()
                rows.append(dict(shape=list(shape),batch=batch,kernel=name,
                                 median_ms=float(np.median(times)*1000),
                                 peak_mb=peak/1e6))
            times=[]
            for _ in range(trials):
                t=time.perf_counter(); x@w.T; times.append(time.perf_counter()-t)
            rows.append(dict(shape=list(shape),batch=batch,kernel='fp32_dense',
                             median_ms=float(np.median(times)*1000),peak_mb=None))
    for r in rows: print('kernel',r,flush=True)
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model-file'); ap.add_argument('--tokenizer-file')
    ap.add_argument('--variants',default='all'); ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--out-dir',default=str(Path(__file__).parent/'results'))
    a=ap.parse_args(); out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    if a.smoke:
        rng=np.random.default_rng(0)
        w=(rng.standard_normal((128,512))*np.linspace(0.01,1,128)[:,None]).astype(np.float32)
        rep=codec.train_scaled_additive(w,2,sample_size=8192,iterations=5,init='kmeans++')
        result=dict(smoke=True,artifact_bytes=rep.artifact_bytes,
                    mse=float(((codec.decode_scaled_additive_reference(rep)-w)**2).mean()),
                    kernels=kernel_bench(shapes=((128,512),),trials=3))
    else:
        if not a.model_file or not a.tokenizer_file:
            ap.error('--model-file and --tokenizer-file required (outside Git)')
        W=load_weights(a.model_file)
        encode_text,decode_ids=make_tokenizer(json.load(open(a.tokenizer_file)))
        ids=np.array(encode_text(EVAL)[:512]); cal_ids=np.array(encode_text(CAL)[:512])
        assert decode_ids(list(ids))==EVAL[:len(decode_ids(list(ids)))]
        cap={}; forward(W,cal_ids,capture=cap)
        moments={k:codec.diagonal_moments(v) for k,v in cap.items()}; del cap
        p,nll=ppl(W,ids); print('FP16 ppl',p,'nll',nll,flush=True)
        plan=[('int2','int',2,'linears'),('int4','int',4,'linears'),
              ('plain2','plain',2,'linears'),('plain4','plain',4,'linears'),
              ('scaled2','scaled',2,'linears'),('scaled4','scaled',4,'linears'),
              ('scaled+calib2','scaled+calib',2,'linears'),
              ('scaled+calib4','scaled+calib',4,'linears'),
              ('int4+emb','int',4,'linears+emb'),
              ('scaled+calib4+emb','scaled+calib',4,'linears+emb')]
        want=None if a.variants=='all' else set(a.variants.split(','))
        rows=[dict(variant='fp16',ppl=p,nll=nll)]
        for label,kind,stages,scope in plan:
            if want is None or label in want:
                rows.append(run_variant(W,ids,moments,label,kind,stages,scope))
        result=dict(smoke=False,eval_tokens=int(len(ids)),cal_tokens=int(len(cal_ids)),
                    variants=rows,kernels=kernel_bench())
    (out/'feature027.json').write_text(json.dumps(result,indent=2))
    lines=['# Feature 027 results','']
    for r in result.get('variants',[]):
        lines.append(f"- {r['variant']}: PPL {r['ppl']:.3f} NLL {r['nll']:.4f}"
                     +(f" bpw {r['bpw']:.3f} artifact {r['artifact_mb']:.2f} MB encode {r['encode_s']:.1f} s" if 'bpw' in r else ''))
    for r in result.get('kernels',[]):
        lines.append(f"- kernel {r['kernel']} {r['shape']} batch {r['batch']}: {r['median_ms']:.2f} ms median, peak {r['peak_mb']} MB")
    (out/'feature027.md').write_text("\n".join(lines)+"\n")
    print('wrote',out/'feature027.json',out/'feature027.md')
    return 0

if __name__=='__main__':
    raise SystemExit(main())
