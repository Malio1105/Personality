"""Exhaustive donor exchange. Store all predictions before joining any labels."""
from r3_common import *
from r3_encode import validation,vectors
from r2_features import features
from r4_pool import order
def donors(d,part,v):
    ids=list(d)
    q=np.stack([v[d[i][1]] for i in ids])
    dots=q@q.T
    result={}
    for j,i in enumerate(ids):
        b,query,h,c=d[i]
        diff=[k for k,t in enumerate(ids) if part[t]['g']!=part[i]['g']]
        result[i]=dict(bucket=[ids[k] for k in diff if d[ids[k]][0]==b],
             near=[ids[k] for k in sorted(diff,key=lambda k:(-round(dots[j,k],10),ids[k]))[:10]],
             same=[t for t in ids if t!=i and norm(d[t][1])==norm(query) and
                   list(map(norm,d[t][2]))!=list(map(norm,h))])
    return result
def main():
    start=time.perf_counter();d=validation();v,_=vectors(d)
    part=load(OUT+'partition.json')['rows']
    models=load(OUT+'models.json')['models']
    old=load(OUT+'predictions.json')['rows']
    lex=encode(v.keys(),'bow')
    pairs=donors(d,part,v)
    ids=list(d);pos={i:j for j,i in enumerate(ids)}
    hist=[np.stack([v[t] for t in d[i][2]]) for i in ids]
    queries=np.stack([v[d[i][1]] for i in ids])
    # Compute top-3 indices once per recipient/donor, using score ties in file order.
    lookup=[]
    for h in hist:
        lookup.append(np.argsort(-np.round(queries@h.T,10),axis=1,kind='stable')[:,:3])
    weight=models['HIST']
    coef=np.asarray(weight['weight'])/np.asarray(weight['scale'])
    result={}
    for i,(_,q,h,c) in d.items():
        tie=[digest(norm(t).encode()) for t in c]
        x,hsel=features(q,h,c,['unused']*len(h),v,lex)
        assert predict(models['SET'],x,tie)==old[i]['base']['SET']
        common=x[:,:6]@coef[:6]
        candidates=np.vstack([v[t] for t in c])
        off=order(common[None,:],tie)[0].tolist()
        unique=[i]+sorted(set(chain.from_iterable(pairs[i].values())))
        by_donor={t:j for j,t in enumerate(unique)}
        pick=[lookup[pos[t]][pos[i]] for t in unique]
        assert (pick[0]+1).tolist()==hsel['B2']
        picks=[[d[t][2][j] for j in js] for t,js in zip(unique,pick)]
        matrix=np.vstack([v[t] for triple in picks for t in triple])
        dense=(matrix@candidates.T).reshape(len(unique),3,len(c))
        # Exploit a sparse inverted index for term cosines, not a global IDF fit.
        inv={}
        for j,t in enumerate(c):
            for token,value in lex[t].items():
                inv.setdefault(token,[]).append((j,value))
        scores=np.zeros_like(dense)
        for a,triple in enumerate(picks):
            for b,t in enumerate(triple):
                for token,value in lex[t].items():
                    for j,mag in inv.get(token,()):scores[a,b,j]+=mag*value
        raw=common+coef[6]*dense.mean(1)+coef[7]*dense.max(1)+coef[8]*scores.max(1)
        ranks=order(raw,tie)
        assert ranks[0].tolist()==old[i]['base']['HIST']
        result[i]=dict(off=off,donors=unique,orders=ranks.tolist(),
                       regimes={k:[by_donor[t] for t in pool] for k,pool in pairs[i].items()})
    file=ROOT/OUT/'swap_predictions.json'
    if file.exists():raise FileExistsError(file)
    meta=dict(seconds=time.perf_counter()-start,source=sha(OUT+'predictions.json'),script=sha('src/r4_swap.py'),
              protocol=sha('reports/21-历史配对负对照协议.md'))
    temp=file.with_suffix('.tmp')
    import json
    temp.write_text(json.dumps(dict(meta=meta,rows=result),separators=(',',':')),'utf8')
    temp.rename(file);print(meta)
if __name__=='__main__':main()
