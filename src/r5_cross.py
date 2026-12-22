"""Build every within-query donor assignment without labels."""
from r5_audit import observed, groups, lookup, write, sha, np, norm, encode, time
from r3_common import sim

PROTOCOL = 'reports/27-同查询审计与交叉配对设计.md'


def compute(rows, vec):
    repeated = [sorted(g) for g in groups(rows) if len(g) > 1]
    lex = encode((t for g in repeated for i in g for t in rows[i][2]+rows[i][3]), 'bow')
    out = []
    for ids in repeated:
        assert len(set(tuple(map(norm,rows[k][2])) for k in ids)) == len(ids)
        block = []
        for i in ids:
            _, q, _, c = rows[i]
            scores = {k:[] for k in ('full','top3','lexical')}
            for j in ids:
                h = rows[j][2]
                assert vec[i] is vec[j]
                dense = sim(vec[i], h, c)
                top = np.argsort(-sim(vec[i],h,[q])[:,0].round(10),kind='stable')[:3]
                scores['full'].append(dense.max(0).tolist())
                scores['top3'].append(dense[top].max(0).tolist())
                scores['lexical'].append(sim(lex,h,c).max(0).tolist())
            block.append(dict(clean=len(set(map(norm,c)))==len(c), scores=scores))
        out.append(dict(ids=ids,rows=block))
    return out


if __name__ == '__main__':
    start = time.perf_counter()
    a,b = observed()
    out = compute(a|b, lookup(a,b))
    meta = dict(protocol=sha(PROTOCOL), script=sha('src/r5_cross.py'),
                train=sha('results/r5/cache.json'), val=sha('results/r3/vectors.json'),
                seconds=time.perf_counter()-start)
    write('cross.json',dict(meta=meta,groups=out))
    print(len(out),meta)
