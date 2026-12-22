"""No label access. Emit all matrix entries and frozen rankings before the scoring stage."""
from r5_audit import write,load,sha,time,np,norm
from r5_prepare import read_new, REG
from r5_train import design,rank
from r5_cross import compute


if __name__=='__main__':
    start=time.perf_counter()
    d,p,vec=read_new()
    fits=load('results/r5/fit.json')
    assert fits['script']==sha('src/r5_train.py')
    assert p['script']==sha('src/r5_prepare.py')
    assert sha('src/r5_cross.py')=='ee0868fc9cc8d04061e4d39fcd7be11e9acd6c2a7f935852c7730709e1dc1063'
    assert sha('src/r5_cross_score.py')=='9013abd460afa597118635a1cb8e546da35d4ee243c398593c9c7df1c21feb1b'
    paired={i:d[i] for i in p['paired']}
    blocks=compute(paired,vec)
    assert len(blocks)==p['stats']['eligible_pairs']['queries']
    x=design(d,vec)
    pred={}
    for i,(_,_,_,c) in d.items():
        assert x[i].shape==(len(c),11) and np.isfinite(x[i]).all()
        order=rank(x[i],c,fits['model'])
        assert all(sorted(v)==list(range(len(c))) for v in order.values())
        if len(set(map(norm,c)))==len(c):
            rev=rank(x[i][::-1],c[::-1],fits['model'])
            for m in order:
                assert order[m]==[len(c)-1-j for j in rev[m]]
        pred[i]=order
    meta=dict(script=sha('src/r5_predict.py'),protocol=sha(REG),fit=sha('results/r5/fit.json'),
              partition=sha('results/r5/new_partition.json'),cache=sha('results/r5/new_cache.json'),
              seconds=time.perf_counter()-start)
    write('new_predictions.json',dict(meta=meta,blocks=blocks,pred=pred))
    print(len(pred),len(blocks),meta)
