"""Label-free audit on the already observed 274 + 534 lists. Never open new buckets."""
import json
from itertools import combinations
from collections import defaultdict, Counter
from r3_common import ROOT, records, norm, encode, chain, np, sha, time, load, digest
from r3_encode import validation, vectors

BASE = ROOT / 'results/r5'
PROTOCOL = 'reports/26-重启与同查询审计协议.md'


def write(name, obj):
    BASE.mkdir(parents=True, exist_ok=True)
    file = BASE / name
    if file.exists():
        raise FileExistsError(file)
    tmp = file.with_suffix('.tmp')
    with tmp.open('x', encoding='utf8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
    tmp.rename(file)


def observed():
    train, val = records(), validation()
    assert len(train) == 274 and len(val) == 534 and not train.keys() & val.keys()
    assert not {norm(x[1]) for x in train.values()} & {norm(x[1]) for x in val.values()}
    return train, val


def groups(rows):
    by_q = defaultdict(list)
    for i, (_, q, _, _) in rows.items():
        by_q[norm(q)].append(i)
    return list(by_q.values())


def pairs(rows):
    for ids in groups(rows):
        for i, j in combinations(sorted(ids), 2):
            if tuple(map(norm, rows[i][2])) != tuple(map(norm, rows[j][2])):
                yield i, j


def audit(rows):
    dist = Counter(len(g) for g in groups(rows))
    per = Counter()
    keys = defaultdict(set)
    overlap = []
    for i, j in pairs(rows):
        q = norm(rows[i][1])
        a, b = [Counter(map(norm, rows[k][3])) for k in (i, j)]
        n = len(a.keys() & b.keys())
        both_clean = max(max(a.values()), max(b.values())) == 1
        overlap.append(n / len(a.keys() | b.keys()))
        for name, flag in dict(any_pair=True, identical=a==b, one=n>=1, two=n>=2,
                               clean=both_clean, clean_two=both_clean and n>=2,
                               disjoint=n==0).items():
            if flag:
                per[name] += 1
                keys[name].add(q)
    return dict(n=len(rows), queries=sum(dist.values()), multiplicity=dict(sorted(dist.items())),
                pairs={k:dict(pairs=per[k], queries=len(keys[k])) for k in
                       ('any_pair','identical','one','two','clean','clean_two','disjoint')},
                jaccard_quantiles=np.quantile(overlap,[0,.25,.5,.75,1]).tolist() if overlap else [])


def vocab(train):
    return sorted(set(chain.from_iterable([q]+h+c for b,q,h,c in train.values())))


def lookup(train, val):
    files = load('results/r5/cache.json')
    names = vocab(train)
    assert files['vocab'] == digest('\0'.join(names).encode())
    assert files['array'] == sha('results/r5/train.npy')
    x = np.load(BASE / 'train.npy', allow_pickle=False)
    vt, vv = dict(zip(names, x)), vectors(val)[0]
    return {i:vt if i in train else vv for i in [*train,*val]}


def main():
    train, val = observed()
    result = dict(protocol=sha(PROTOCOL), script=sha('src/r5_audit.py'),
                  development=audit(train), validation=audit(val), combined=audit(train | val))
    write('audit.json', result)
    print(result, flush=True)
    start = time.perf_counter()
    names = vocab(train)
    v = encode(names,'dense')
    x = np.stack([v[t] for t in names])
    assert x.shape == (20068,384) and np.isfinite(x).all()
    old = load('results/r2/features.json')['rows']
    for i, (_,q,h,c) in train.items():
        qc = np.stack([v[t] for t in c]) @ v[q]
        np.testing.assert_allclose(qc, np.asarray(old[i]['x'])[:,0], atol=1e-10, rtol=0)
    with (BASE / 'train.npy').open('xb') as f:
        np.save(f, x, allow_pickle=False)
    meta = dict(vocab=digest('\0'.join(names).encode()),array=sha('results/r5/train.npy'),
                seconds=time.perf_counter()-start,encoder=sha('models/model.onnx'),
                tokenizer=sha('models/tokenizer.json'),script=sha('src/r5_audit.py'),
                train={b:sha('data/'+b+'.json') for b in sorted({r[0] for r in train.values()})})
    write('cache.json',meta)
    print(meta,flush=True)


if __name__ == '__main__':
    main()
