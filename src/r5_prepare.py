"""Pre-score isolation and separate miniLM encoding of previously unopened buckets."""
from r5_audit import write,BASE,load,vocab,np,sha,digest,time,encode,records,norm,groups,audit
from r3_split import val_rows,parse_validation,component_map
from r3_common import ROOT
from collections import Counter,defaultdict
import json

REG='reports/29-模型冻结与同查询独立复验协议.md'
NEW={'1126_1200':(853,1331),'1201_1205':(1332,1857),'1206_1210':(1858,2461)}


def fresh():
    d={}
    for b,(lo,hi) in NEW.items():
        data=load('data/r5/'+b+'.json')
        assert sorted(data)==[str(i).zfill(19) for i in range(lo,hi+1)]
        for i in sorted(data):
            try:
                q,h,c=parse_validation(data[i]['prompt'])
                assert q and 29<=len(h)<=60 and 9<=len(c)<=79
            except Exception:
                print('parse issue',b,i,flush=True)
                raise
            d[i]=b,q,h,c
    return d


def partition():
    old=records()|val_rows()
    new=fresh()
    assert len(old)==852 and len(new)==1609 and not old.keys()&new.keys()
    group,keys=component_map(old|new)
    used={group[i] for i in old}
    trainkeys={k:{keys[i][k] for i in old} for k in ['query','history','candidates']}
    excluded=[i for i in new if group[i] in used]
    direct=Counter(k for i in excluded for k in trainkeys if keys[i][k] in trainkeys[k])
    d={i:r for i,r in new.items() if group[i] not in used}
    parts=defaultdict(list)
    for i in d:parts[group[i]].append(i)
    rejected=Counter()
    paired=[]
    for ids in parts.values():
        if len(ids)<2:continue
        if len({keys[i]['query'] for i in ids})>1:
            rejected['mixed_queries']+=1
        elif len({keys[i]['history'] for i in ids})<len(ids):
            rejected['identical_history']+=1
        elif any(not norm(t) for i in ids for t in d[i][3]):
            rejected['empty_title']+=1
        else:
            paired.extend(ids)
    stats=dict(n=len(new),excluded=len(excluded),direct=dict(direct),eligible=len(d),
               buckets=dict(Counter(r[0] for r in d.values())),components=len(parts),
               rejected=dict(rejected),eligible_pairs=audit({i:d[i] for i in paired}))
    return d,dict(stats=stats,excluded=excluded,group={i:group[i] for i in d},paired=paired)



def trusted():
    files={p:sha(p) for p in load('configs/replication_inputs.json')}
    assert files=={p:r['sha256'] for p,r in load('configs/replication_inputs.json').items()}
    z=load('results/r5/fit.json')
    values={m:[round(x,7) for x in model['weight']+model['scale']] for m,model in z['model'].items()}
    folds={k:v['test'] for k,v in z['folds'].items()}
    if digest(json.dumps([values,folds],sort_keys=True).encode())!='e7ce308c9717fec206cf8ad33453ab92efded5b47ea9e075eb041bdd633648a9':
        raise ValueError('Fitted parameters or fold assignments differ from the frozen study')
    return files


def read_new():
    p=load('results/r5/new_partition.json')
    assert p['files']==trusted() and p['protocol']==sha(REG)
    d={i:r for i,r in fresh().items() if i in p['group']}
    assert list(d)==list(p['group'])
    words=vocab(d)
    ref=load('results/r5/new_cache.json')
    assert ref['partition']==sha('results/r5/new_partition.json')
    assert ref['vocab']==digest('\0'.join(words).encode()) and ref['array']==sha('results/r5/new.npy')
    v=dict(zip(words,np.load(BASE/'new.npy',allow_pickle=False)))
    return d,p,{i:v for i in d}


if __name__=='__main__':
    files=trusted()
    d,p=partition()
    p.update(files=files,protocol=sha(REG),script=sha('src/r5_prepare.py'),fit=sha('results/r5/fit.json'))
    write('new_partition.json',p)
    print(p['stats'],flush=True)
    start=time.perf_counter()
    words=vocab(d)
    print('encoding',len(words),flush=True)
    v=encode(words,'dense')
    x=np.stack([v[t] for t in words])
    assert x.shape==(len(words),384) and np.isfinite(x).all()
    with (BASE/'new.npy').open('xb') as f:np.save(f,x,allow_pickle=False)
    meta=dict(seconds=time.perf_counter()-start,n=len(words),array=sha('results/r5/new.npy'),
              vocab=digest('\0'.join(words).encode()),encoder=sha('models/model.onnx'),
              tokenizer=sha('models/tokenizer.json'),partition=sha('results/r5/new_partition.json'))
    write('new_cache.json',meta)
    print(meta)
