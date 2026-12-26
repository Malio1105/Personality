"""Exact arithmetic for directed cost summaries. None denotes a missing bound.

Finite inputs must be integers or fractions. Scale decimals before use.
Endpoints describe each entry separately. A joint lower table need not exist.
"""
from fractions import Fraction
from math import inf
from numbers import Integral


def _table(a, missing):
    n = len(a)
    if not n or any(len(row) != n for row in a):
        raise ValueError("Expected a nonempty square array")

    def scalar(x):
        if x is None:
            return missing
        if isinstance(x, Integral):
            return int(x)
        if isinstance(x, Fraction):
            return x
        raise ValueError("Use integers, fractions or None")
    return [[scalar(x) for x in row] for row in a]


def bounds(lower, upper):
    """Return componentwise extrema B,U. Missing finite extrema are +/-inf.

    Time O(n^3), memory O(n^2). No LP solver required.
    """
    d, b = _table(upper, inf), _table(lower, -inf)
    r = range(len(d))
    if len(b) != len(d):
        raise ValueError("Inconsistent dimensions")
    for i in r:
        if d[i][i] < 0 or b[i][i] > 0:
            raise ValueError("Infeasible diagonal")
        d[i][i] = b[i][i] = 0
    for k in r:
        for i in r:
            if d[i][k] == inf:
                continue
            for j in r:
                if d[k][j] != inf:
                    d[i][j] = min(d[i][j], d[i][k]+d[k][j])
        if any(d[i][i] < 0 for i in r):
            raise ValueError("Negative cycle")
    if any(b[i][j] > d[i][j] for i in r for j in r):
        raise ValueError("Inconsistent evidence")
    # max_u (lower[u,v]-U[u,h]), followed by max_v (...-U[i,v]).
    tmp = [[max((b[u][v]-d[u][h] for u in r if b[u][v] != -inf
                 and d[u][h] != inf), default=-inf) for v in r] for h in r]
    minimum = [[max((tmp[h][v]-d[i][v] for v in r if tmp[h][v] != -inf
                     and d[i][v] != inf), default=-inf) for i in r] for h in r]
    return minimum, d


def _summary(d):
    d = _table(d, None)
    if any(x is None for row in d for x in row):
        raise ValueError("A complete table is required")
    bounds(d, d)
    return d


def minimum_records(d):
    """One minimum set of directed exact entries sufficient for all fees.

    Tied representatives are resolved in index order. The decoder receives
    only the selected values. It is not told the equivalence classes.
    """
    d = _summary(d)
    r = range(len(d))
    classes = []
    assigned = set()
    records = set()
    for i in r:
        if i in assigned:
            continue
        block = [j for j in r if d[i][j]+d[j][i] == 0]
        assigned.update(block)
        classes.append(block)
        if len(block) > 1:
            records.update(zip(block, block[1:]+block[:1]))
    reps = [block[0] for block in classes]
    indivisible, maximal = set(), set()
    for h in reps:
        for i in reps:
            if h == i:
                continue
            others = [k for k in reps if k != h and k != i]
            if all(d[h][i] < d[h][k]+d[k][i] for k in others):
                indivisible.add((h, i))
            if all(d[k][i] < d[k][h]+d[h][i] and d[h][k] < d[h][i]+d[i][k]
                   for k in others):
                maximal.add((h, i))
    return dict(records=sorted(records | indivisible | maximal), classes=classes,
                indivisible=sorted(indivisible), maximal=sorted(maximal))


def restrict(d, records):
    """Erase all but the given directed observations."""
    r = range(len(d))
    obs = [[None for _ in r] for _ in r]
    for h, i in records:
        if h not in r or i not in r:
            raise ValueError("Index out of range")
        obs[h][i] = d[h][i]
    return obs


def probe(d, lower, upper):
    """Construct fees certifying expansion relative to d when U is finite.

    The witness uses rational fees. It attains at least (sqrt(5)-1)/8
    times the diameter, without approximating that irrational constant.
    """
    d = _summary(d)
    b, u = bounds(lower, upper)
    r = range(len(d))
    if len(u) != len(d) or any(not b[h][i] <= d[h][i] <= u[h][i]
                               for h in r for i in r):
        raise ValueError("Reference table violates evidence")
    width, h, i = max((u[h][i]-b[h][i], h, i) for i in r for h in r)
    if width == inf:
        raise ValueError("Unbounded diameter. Use a finite cap to construct a probe.")
    if width == 0:
        return None
    left = u[h][i]-d[h][i]
    right = u[h][i]+d[i][h]
    span = u[h][i]+u[i][h]
    mid = Fraction(width, 2)
    # At x = left or right the reference is zero. At mid the lower
    # evidence endpoint is zero. Clip boundaries to the probe interval.
    candidates = []
    for x in [mid, min(left, width), min(right, width)]:
        ref = (Fraction((x-left)*(right-x), right-left)
               if left < x < right else 0)
        high = Fraction(x*(span-x), span)
        candidates.append((max(ref, high-ref), x, ref, high))
    gap, x, ref, high = max(candidates)
    # The zero-fee action weakly dominates every outside action.
    cap = max(map(max,u))
    fees = [cap]*len(d)
    fees[h], fees[i] = max(0,u[h][i]-x), max(0,x-u[h][i])
    return dict(pair=(h,i), diameter=width, fees=fees,
                reference=ref, observed=(0,high), expansion=gap)
