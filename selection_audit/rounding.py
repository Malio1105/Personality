"""Sharp two-sided amplification for rounded observations on separated points."""
from fee_identification import minimum_records, _summary


def amplification(d, edges):
    """Compute the least uniform K such that diameter(epsilon) <= K*epsilon.

    Each recorded directed maximum has the same two-sided additive tolerance.
    The diameter concerns the set of compatible summaries in maximum norm.
    Computation is cubic, with integers or fractions required for exact ties.
    """
    d = _summary(d)
    n = len(d)
    r = range(n)
    edges = set(edges)
    if any(i not in r or j not in r or i == j for i,j in edges):
        raise ValueError("Expected distinct endpoints in the index set")
    basis = minimum_records(d)
    if len(basis['classes']) != n:
        raise ValueError("Fixed-difference duplicates require separate treatment")
    if not set(basis['records']) <= edges:
        raise ValueError("Evidence is ambiguous even at zero tolerance")
    # Dynamic program restricted to paths attaining the exact distance.
    p = [[0 if i == j else (1 if (i,j) in edges else n) for j in r] for i in r]
    for k in r:
        for i in r:
            for j in r:
                if d[i][k]+d[k][j] == d[i][j]:
                    p[i][j] = min(p[i][j], p[i][k]+p[k][j])
    # A witness u->v must pass through i at exact cost, then h must
    # lie on a shortest u->i path. Factor the two minimizations.
    tail = [[2*n]*n for _ in r]
    for u,v in edges:
        for i in r:
            if d[u][v] == d[u][i]+d[i][v]:
                tail[u][i] = min(tail[u][i],1+p[i][v])
    q = [[0 if h == i else min(p[u][h]+tail[u][i] for u in r
          if d[u][i] == d[u][h]+d[h][i]) for i in r] for h in r]
    total, h, i = max((p[h][i]+q[h][i],h,i) for h in r for i in r)
    if total > n:
        raise ArithmeticError("Path certificate exceeds point count")
    return dict(factor=total, pair=(h,i), upper=p, lower=q)


def line_design(n):
    """Bidirectional two-hop paths plus both endpoint stars, sorted indices."""
    if not isinstance(n,int) or n < 1:
        raise ValueError("Use a positive integer")
    edges = set()

    def star(i, lo, hi):
        for j in range(lo,hi):
            if i != j:
                edges.update(((i,j),(j,i)))

    def split(lo, hi):
        if hi-lo > 1:
            mid = (lo+hi)//2
            star(mid, lo, hi)
            split(lo, mid)
            split(mid+1, hi)

    split(0,n)
    star(0,0,n)
    star(n-1,0,n)
    return sorted(edges)
