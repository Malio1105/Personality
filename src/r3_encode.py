"""Versioned numeric cache, local and label-free. No pickled objects."""
from r3_common import *
from r3_split import val_rows

def validation():
    z=load(OUT+'partition.json')
    assert data_files()==z['meta']['data']
    return {i:t for i,t in val_rows().items() if not z['rows'][i]['exclude']}
def vocabs(d):
    return (sorted(set(chain.from_iterable([q]+h+c for b,q,h,c in d.values()))),
            sorted({'Product: '+t for b,q,h,c in d.values() for t in c}))
def make():
    d=validation()
    meta={'encoder':sha('models/model.onnx'),'tokenizer':sha('models/tokenizer.json'),
          'partition':sha(OUT+'partition.json'),'script':sha('src/r3_encode.py')}
    for name,vocab in zip(('base','prefix'),vocabs(d)):
        t=time.perf_counter()
        file=ROOT/OUT/(name+'.npy')
        if file.exists():raise FileExistsError(file)
        vec=encode(vocab,'dense')
        x=np.stack([vec[s] for s in vocab])
        assert x.shape==(len(vocab),384) and np.isfinite(x).all()
        temp=file.with_suffix('.tmp')
        with temp.open('wb') as f:np.save(f,x,allow_pickle=False)
        temp.rename(file)
        meta[name]=dict(seconds=time.perf_counter()-t,n=len(vocab),sha=sha(file),
                        vocab=digest('\0'.join(vocab).encode()),bytes=file.stat().st_size)
        print(name,meta[name],flush=True)
    archive('vectors.json',meta)
def vectors(d):
    meta=load(OUT+'vectors.json')
    assert meta['partition']==sha(OUT+'partition.json')
    out=[]
    for name,words in zip(('base','prefix'),vocabs(d)):
        file=ROOT/OUT/(name+'.npy')
        assert sha(file)==meta[name]['sha'] and digest('\0'.join(words).encode())==meta[name]['vocab']
        out.append(dict(zip(words,np.load(file,allow_pickle=False))))
    return out
if __name__=='__main__':make()
