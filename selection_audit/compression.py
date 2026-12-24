"""Uniform regret underestimation by two retained utility scenarios."""
import numpy as np
from scipy.optimize import linprog


def gap(u, p, q):
    """Explicit finite uncertainty set, including the two retained rows."""
    u, p, q = (np.asarray(a, float) for a in (u, p, q))
    if (u.ndim != 2 or not u.size or p.shape != (u.shape[1],) or q.shape != p.shape
            or not np.isfinite(u).all() or not any(np.array_equal(p, v) for v in u)
            or not any(np.array_equal(q, v) for v in u)):
        raise ValueError("Expected a finite table containing both retained rows")
    best = (-1., 0, 0)
    for j in range(len(p)):
        missed = (u-u[:, j:j+1]).max(axis=0)-np.maximum(p-p[j], q-q[j])
        h = int(np.argmax(missed))
        best = max(best, (float(missed[h]), h, j))
    eps, h, j = best
    shift = -np.maximum(p-p[j], q-q[j])
    return eps, h, j, shift


def edges(v):
    """v has one row per action and one half-difference per group, weights included."""
    v = np.asarray(v, float)
    if v.ndim != 2 or not v.size or not np.isfinite(v).all():
        raise ValueError("Expected nonempty finite action vectors")
    i, j = np.triu_indices(len(v), 1)
    return v[j]-v[i]


def loss(g, a):
    return float((np.abs(g).sum(1)-np.abs(g@a)).max(initial=0.))


def directed(g, tol=1e-10, rounds=300):
    """Solve the signed relaxation by generating best-response columns.

    For a fixed sign convention, the primal minimizes max_i d_i - g_i @ a.
    An arbitrary nonnegative simplex vector gives a rigorous dual expression.
    The returned primal and dual values are recomputed from feasible weights.
    """
    g = np.asarray(g, float)
    if not len(g) or not np.any(g):
        return np.zeros(g.shape[1]), 0., 0., 0
    scale = np.abs(g).sum(1).max()
    g = g/scale
    d = np.abs(g).sum(1)
    cols = [np.sign(g.sum(0)), np.sign(g[d.argmax()])]
    rows = [d-g@v for v in cols]
    low = 0.
    for step in range(1, rounds+1):
        mat = np.column_stack(rows)
        n = mat.shape[1]
        lp = linprog(np.r_[np.zeros(n), 1.], A_ub=np.c_[mat, -np.ones(len(g))],
                     b_ub=np.zeros(len(g)), A_eq=[np.r_[np.ones(n), 0.]], b_eq=[1.],
                     bounds=[(0, None)]*n+[(None, None)], method="highs",
                     options={"dual_feasibility_tolerance": 1e-10,
                              "primal_feasibility_tolerance": 1e-10})
        if not lp.success:
            raise ArithmeticError(lp.message)
        prob = np.maximum(lp.x[:-1], 0.)
        prob /= prob.sum()
        lam = np.maximum(-lp.ineqlin.marginals, 0.)
        lam /= lam.sum()
        price = lam@g
        low = max(low, float(lam@d-abs(price).sum()))
        if (mat@prob).max()-low <= tol/scale or step == rounds:
            break
        v = np.sign(price)
        cols.append(v)
        rows.append(d-g@v)
    a = np.clip(prob@np.asarray(cols), -1., 1.)
    return a, low*scale, float((d-g@a).max()*scale), step


def compress(v, tol=1e-10):
    """Return a feasible antipodal pair and a lower bound for ANY retained pair.

    No general guarantee that the bounds coincide. Accepts a single action.
    """
    v = np.asarray(v, float)
    g = edges(v)
    ones = np.ones(v.shape[1])
    if not len(g) or not np.any(g):
        return ones, dict(upper=0., lower=0., forced=0, edges=len(g), rounds=[])
    d = abs(g).sum(1)
    down = (np.maximum.accumulate(v, axis=0)-v).max(0)
    up = (v-np.minimum.accumulate(v, axis=0)).max(0)
    flip = np.where(down <= up, 1., -1.)
    candidates = [ones, flip]
    steps = []
    for sign in [np.ones(len(g)), np.where(g@flip >= 0, 1., -1.)]:
        a, _, _, n = directed(sign[:, None]*g, tol)
        candidates.append(a)
        steps.append(n)
    best = min(candidates, key=lambda z: loss(g, z))
    upper = loss(g, best)
    k = int(np.argmax(d))
    bound = 2*upper+tol
    same = (d[k]+d-abs(g[k]-g).sum(1) > bound) & (d > upper+tol)
    opposite = (d[k]+d-abs(g[k]+g).sum(1) > bound) & (d > upper+tol)
    use = same | opposite
    if (same & opposite).any():
        raise ArithmeticError("Contradictory anchor signs")
    oriented = np.where(same[use, None], 1., -1.)*g[use]
    a, lower, _, n = directed(oriented, tol)
    steps.append(n)
    if loss(g, a) < upper:
        best, upper = a, loss(g, a)
    if lower > upper+tol:
        raise ArithmeticError("Inverted certificate")
    return best, dict(upper=upper, lower=lower, forced=int(use.sum()),
                      edges=len(g), rounds=steps)
