"""Compute history-only scores for all candidate positions before evaluation."""
from r3_common import *
from r3_encode import validation,vectors

SIGNALS=['query3','all','buy_cart','buy','video','product','lex_all','matched3','matched_all','matched_buy_cart']
def action_tags(d):
    out={}
    for b in VAL:
        for i,row in load('data/r3/'+b+'.json').items():
            if i not in d:continue
            block=row['prompt'].split('</history>')[0]
            tags=re.findall(r'(?m)^\d+\. Action type: *([^;]+);',block)
            assert len(tags)==len(d[i][2])
            assert all(('video' in a) != ('product' in a) for a in tags)
            out[i]=tags
    return out
def sets(i,donor,d,v,tags):
    q=d[i][1];h=d[donor][2]
    simq=sim(v,h,[q])[:,0]
    order=np.argsort(-np.round(simq,10),kind='stable').tolist()
    a=tags[donor]
    return [order[:3],order,[j for j in order if a[j] in ('order product','add product to cart')],
            [j for j in order if a[j]=='order product'],[j for j in order if 'video' in a[j]],
            [j for j in order if 'product' in a[j]]]
def best(scores,idx):
    return scores[idx].max(0) if len(idx) else np.zeros(scores.shape[1])
def lexical_best(h,c,lex):
    idx={}
    for j,t in enumerate(c):
        for k,r in lex[t].items():idx.setdefault(k,[]).append((j,r))
    z=np.zeros((len(h),len(c)))
    for l,t in enumerate(h):
        for k,r in lex[t].items():
            for j,s in idx.get(k,()):z[l,j]+=r*s
    return z.max(0)
def main():
    start=time.perf_counter()
    d=validation();v,_=vectors(d);lex=encode(v.keys(),'bow')
    tags=action_tags(d)
    source=load(OUT+'swap_predictions.json')['rows']
    rows={};blocks=[];offset=0
    for i,(_,q,h,c) in d.items():
        r=source[i]
        donors=[i]+[r['donors'][k] for m in ['near','same'] for k in r['regimes'][m]]
        assert len(set(donors))==len(donors)
        refs=sets(i,i,d,v,tags);base=sim(v,h,c)
        parts=[];lengths=[]
        for t in donors:
            h2=d[t][2]
            s=sets(i,t,d,v,tags)
            mx=sim(v,h2,c)
            vals=[best(mx,index) for index in s]+[lexical_best(h2,c,lex)]
            counts=[len(index) for index in s]+[len(h2)]
            control=[]
            for j in range(3):
                n=min(len(refs[j]),len(s[j]))
                vals.append(best(mx,s[j][:n]))
                control.append(best(base,refs[j][:n]))
                counts.append(n)
            parts.append(np.stack(vals+control));lengths.append(counts)
        block=np.stack(parts)
        assert np.isfinite(block).all()
        blocks.append(block.flatten())
        rows[i]=dict(offset=offset,n=block.size,shape=list(block.shape),donors=donors,lengths=lengths)
        offset+=block.size
    target=ROOT/OUT/'signal.npy'
    if target.exists():raise FileExistsError(target)
    temp=target.with_suffix('.tmp')
    with temp.open('wb') as f:np.save(f,np.concatenate(blocks),allow_pickle=False)
    temp.rename(target)
    meta=dict(seconds=time.perf_counter()-start,source=sha(OUT+'swap_predictions.json'),
              script=sha('src/r4_signal.py'),array=sha(target),protocol=sha('reports/23-历史信号诊断方案.md'),
              channels=SIGNALS,actions=Counter(a for aa in tags.values() for a in aa))
    archive('signal_index.json',dict(meta=meta,rows=rows));print(meta)
if __name__=='__main__':main()
