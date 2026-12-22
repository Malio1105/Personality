"""Label-free overlap audit of the registered external buckets."""
from r3_common import *
def parse_validation(prompt):
    # Numbered prose inside a video caption must not start another interaction.
    history,tail=prompt.split('</history>',1)
    history=re.sub(r'\n(?=\d+\. (?!Action type:))',' ',history)
    return parse(history+'</history>'+tail)
def val_rows():
    out={}
    for b,(lo,hi) in VAL.items():
        raw=load('data/r3/'+b+'.json')
        assert sorted(raw)==[str(i).zfill(19) for i in range(lo,hi+1)]
        for i in sorted(raw):
            try:q,h,c=parse_validation(raw[i]['prompt'])
            except Exception:
                print('Parser issue',b,i);raise
            assert q and len(h)>=3 and 9<=len(c)<=79
            out[i]=b,q,h,c
    return out
def component_map(d):
    parent={i:i for i in d}
    def root(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    seen={};keys={}
    for i,(_,q,h,c) in d.items():
        keys[i]={'query':norm(q),'history':'\n'.join(map(norm,h)),'candidates':'\n'.join(sorted(map(norm,c)))}
        for v in keys[i].items():
            j=seen.setdefault(v,i)
            a,b=sorted((root(j),root(i)))
            parent[b]=a
    return {i:root(i) for i in d},keys

def catalog(train,valid):
    assert not set(train).intersection(valid)
    group,keys=component_map({**train,**valid})
    direct={k:{keys[i][k] for i in train} for k in ('query','history','candidates')}
    touched={group[i] for i in train}
    train_titles={norm(t) for *_,c in train.values() for t in c}
    rows={}
    for i,(b,q,h,c) in valid.items():
        same=[k for k,t in direct.items() if keys[i][k] in t]
        titles=list(map(norm,c))
        rows[i]=dict(bucket=b,n=len(c),g=group[i],exclude=group[i] in touched,
                     direct=same,dup=len(titles)!=len(set(titles)),blank=not all(titles),
                     shared=bool(train_titles.intersection(titles)))
    keep=[x for x in rows.values() if not x['exclude']]
    audit=dict(total=len(rows),excluded=len(rows)-len(keep),eligible=len(keep),
               groups=len({r['g'] for r in keep}),direct=Counter(k for r in rows.values() for k in r['direct']),
               indirect=sum(r['exclude'] and not r['direct'] for r in rows.values()),
               shared=sum(r['shared'] for r in keep),blank=sum(r['blank'] for r in keep),
               duplicates=sum(r['dup'] for r in keep),clean=sum(not(r['dup'] or r['blank']) for r in keep),
               buckets=Counter(r['bucket'] for r in keep),candidates=sum(r['n'] for r in keep))
    return dict(audit=audit,rows=rows)
if __name__=='__main__':
    split=catalog(records(),val_rows())
    split['meta']=dict(data=data_files(),script=sha('src/r3_split.py'),model=sha(OUT+'models.json'))
    archive('partition.json',split);print(split['audit'])
