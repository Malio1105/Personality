"""Approximate ordered differences, with a check on the original utility table."""
import numpy as np
from regret import Path


def full_regret(t, pi):
    """t has shape (equally weighted group, two endpoints, ordered action)."""
    delta = t - (t@pi)[:, :, None]
    return float(delta.max(axis=1).mean(axis=0).max())


def repair(t, symmetric=True):
    t = np.asarray(t, float)
    if (t.ndim != 3 or t.shape[1] != 2 or not t.size or not np.isfinite(t).all()):
        raise ValueError("Expected a finite nonempty E x 2 x L array")
    first, second = t[:, 0], t[:, 1]
    d = first-second
    drop = np.maximum.accumulate(d, axis=1)-d
    rise = d-np.minimum.accumulate(d, axis=1)
    forward = drop.max(1, keepdims=True) <= rise.max(1, keepdims=True)
    p = np.where(forward, first, second)
    q = np.where(forward, second, first)
    c = np.where(forward, drop, rise)
    distance = c.max(1)
    epsilon = float(distance.mean())
    shift = .5 if symmetric else 1.
    # Aggregate the repaired curves before constructing the hull.
    # Summing the oriented D increments directly avoids cancellation at ties.
    dq = np.diff(q-(1-shift)*c, axis=1).mean(axis=0)
    dd = np.diff(np.maximum.accumulate(p-q, axis=1), axis=1).mean(axis=0)
    n = t.shape[2]
    path = Path(np.arange(n), 1, np.zeros(n-1, int), np.arange(1, n), dq+dd, dq)
    pi, cert = path.hull()
    actual = full_regret(t, pi)
    lam = cert["dual_p"]
    a, b = p.mean(axis=0), q.mean(axis=0)
    dual = float(lam*a.max()+(1-lam)*b.max()-(lam*a+(1-lam)*b).max())
    lower = max(0., dual, cert["lower"]-shift*epsilon)
    if lower > actual+1e-8 or actual-lower > 2*shift*epsilon+1e-8:
        raise ArithmeticError("Certificate check failed")
    return pi, dict(nonmonotone=int((distance > 1e-12).sum()), groups=len(t),
                    mean_defect=epsilon, worst_defect=float(distance.max()),
                    repaired=cert["value"], original=actual, lower=lower,
                    excess_bound=2*shift*epsilon, dual_original=dual)
