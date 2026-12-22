"""Local APeB development pilot. Run from docs/科研. No network or test data."""
from pathlib import Path
from collections import Counter
import hashlib, json, math, re, sys, time, platform
import numpy as np
from itertools import chain
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.deps'))
BUCKETS=['1016_1020','1021_1025','1026_1100']
SEED=20261221
def digest(b):
    return hashlib.sha256(b).hexdigest()
def load(p):
    return json.loads((ROOT/p).read_text('utf8'))
def save(p,obj):
    file=ROOT/p
    file.parent.mkdir(parents=True,exist_ok=True)
    tmp=file.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),'utf8')
    tmp.replace(file)
def tokens(s):
    return re.findall(r'\w+',s.casefold())
def norm(s):
    return ' '.join(tokens(s))
def parse(prompt):
    def block(tag):
        v=re.findall(f'<{tag}>(.*?)</{tag}>',prompt,re.S)
        assert len(v)==1
        return v[0].strip()
    def rows(tag):
        chunks=re.split(r'(?m)^(\d+)\. ',block(tag))
        assert not chunks[0] and list(map(int,chunks[1::2]))==list(range(1,len(chunks)//2+1))
        texts=[]
        for row in chunks[2::2]:
            if tag=='history':
                assert row.startswith('Action type:')
                row=row.split('; ',1)[1]
            k,t=row.split(':',1)
            assert k in ('Product name','Video title','Product introducted in this video'),k
            texts.append(t.rsplit('; Price: ',1)[0].strip())
        return texts
    return block('query'), rows('history'), rows('candidates')
def records():
    out={}
    for b,n in zip(BUCKETS,[94,87,93]):
        d=load('data/'+b+'.json')
        assert len(d)==n and not set(out)&set(d)
        for i,x in sorted(d.items()):
            q,h,c=parse(x['prompt'])
            assert q and len(h)>=5 and 9<=len(c)<=79
            out[i]=(b,q,h,c)
    return out
def bm25(query,docs):
    ds=[Counter(tokens(x)) for x in docs]
    df=Counter(t for d in ds for t in d)
    mean=max(1,sum(d.total() for d in ds)/len(ds))
    return np.array([sum(math.log((len(ds)+1)/(df[t]+.5))*2.2*d[t]/
        (d[t]+1.2*(.25+.75*d.total()/mean)) for t in sorted(set(tokens(query))) if d[t]) for d in ds])
def encode(texts,mode):
    vocab=sorted(set(texts))
    if mode=='bow':
        def encode_one(t):
            d=Counter(tokens(t))
            length=math.sqrt(sum(x*x for x in d.values())) or 1
            return {k:v/length for k,v in d.items()}
        return {t:encode_one(t) for t in vocab}
    import onnxruntime as ort
    from tokenizers import Tokenizer
    w=ROOT/'models/model.onnx'
    assert digest(w.read_bytes())=='b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21'
    tok=Tokenizer.from_file(str(ROOT/'models/tokenizer.json'))
    tok.enable_padding();tok.enable_truncation(max_length=256)
    opt=ort.SessionOptions();opt.intra_op_num_threads=4
    session=ort.InferenceSession(str(w),opt,providers=['CPUExecutionProvider'])
    vocab.sort(key=len)
    vectors={}
    for off in range(0,len(vocab),32):
        batch=vocab[off:off+32]
        enc=tok.encode_batch(batch)
        ids=np.asarray([e.ids for e in enc],dtype=np.int64)
        mask=np.asarray([e.attention_mask for e in enc],dtype=np.int64)
        features=dict(input_ids=ids,attention_mask=mask,token_type_ids=np.zeros_like(ids))
        y=session.run(None,{x.name:features[x.name] for x in session.get_inputs()})[0]
        assert y.ndim==3 and y.shape[-1]==384
        z=(y*mask[:,:,None]).sum(1)
        z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
        vectors.update(zip(batch,z))
    return vectors
def sim(vec,x,y):
    if isinstance(vec[x[0]],dict):
        return np.array([[sum(val*vec[b].get(k,0) for k,val in vec[a].items()) for b in y] for a in x],float)
    return np.vstack([vec[t] for t in x])@np.vstack([vec[t] for t in y]).T
def rank(vec,q,h,c,sham,mode):
    qc=sim(vec,[q],c)[0]
    qh=sim(vec,h,[q])[:,0]
    hc=sim(vec,h,c)
    cc=sim(vec,c,c)
    rand=np.random.default_rng(int(digest((str(SEED)+q).encode())[:12],16)).random(len(h))
    weights={'B1':bm25(q,h),'B2' if mode=='dense' else 'Q':qh,
             'MAX':qh+hc.max(1),'A1':qh+np.ptp(hc,axis=1),
             'MEAN':qh+hc.mean(1),'RAND':rand,'SHAM':qh+np.ptp(sim(vec,h,sham),axis=1)}
    picks={'B0':[],'ALL':list(range(len(h)))}
    for key,vals in weights.items():
        order=np.argsort(-np.round(vals,10),kind='stable')
        for k in [1,3,5]: picks[key+'_'+str(k)]=order[:k].tolist()
    preds={}
    for name,ix in picks.items():
        scores=qc+(hc[ix].mean(0) if ix else 0)
        order=sorted(range(len(c)),key=lambda i:(-round(float(scores[i]),9),norm(c[i]),c[i]))
        preds[name]=dict(order=[i+1 for i in order],history=[i+1 for i in ix],
                         margin=float(scores[order[0]]-scores[order[1]]))
    hn=set(map(norm,h)); cn=list(map(norm,c))
    diag=dict(group=digest(norm(q).encode()),n=len(c),length=len(h),
              dup=len(cn)!=len(set(cn)),overlap=bool(hn.intersection(cn)),
              sim=float(cc[np.triu_indices(len(c),1)].mean()),gap=preds['B0']['margin'],
              history_hash=digest('\n'.join(map(norm,h)).encode()),
              same_set=sorted(picks['A1_3'])==sorted(picks['MAX_3']))
    return dict(diag=diag,preds=preds)
def predict(mode):
    start=time.perf_counter()
    d=records()
    vec=encode(chain.from_iterable([q]+h+c for b,q,h,c in d.values()),mode)
    ids=list(d)
    result={}
    for k,i in enumerate(ids):
        b,q,h,c=d[i]
        sham=d[ids[(k+1)%len(ids)]][3]
        result[i]=dict(bucket=b,**rank(vec,q,h,c,sham,mode))
    meta=dict(mode=mode,seconds=time.perf_counter()-start,python=platform.python_version(),numpy=np.__version__,
              unique=len(vec),script=digest(Path(__file__).read_bytes()),seed=SEED,
              data={b:digest((ROOT/'data'/(b+'.json')).read_bytes()) for b in BUCKETS})
    save('results/'+mode+'/predictions.json',dict(meta=meta,rows=result))
    print(meta,flush=True)
if __name__=='__main__':
    assert sys.argv[1] in ('dense','bow')
    predict(sys.argv[1])
