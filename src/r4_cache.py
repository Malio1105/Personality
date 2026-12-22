"""Cache training-side candidate geometry separately. No validation text."""
from r3_common import *
def main():
    start=time.perf_counter()
    d=records()
    old=load('results/r2/features.json')
    v=encode(chain.from_iterable([q]+h+c for b,q,h,c in d.values()),'dense')
    rows={}
    for i,(_,q,h,c) in d.items():
        cc=sim(v,c,c);x=np.array(old['rows'][i]['x'])
        np.testing.assert_allclose(set_columns(cc),x[:,4:6],atol=1e-10,rtol=0)
        np.testing.assert_allclose(sim(v,[q],c)[0],x[:,0],atol=1e-10,rtol=0)
        rows[i]=cc.tolist()
    meta=dict(seconds=time.perf_counter()-start,source=sha('results/r2/features.json'),script=sha('src/r4_cache.py'))
    archive('training_geometry.json',dict(meta=meta,rows=rows));print(meta)
if __name__=='__main__':main()
