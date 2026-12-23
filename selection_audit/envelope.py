"""Certificates for any unknown utility with bounded ordered increments."""
import numpy as np


def ordered(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    if p.ndim != 1 or not len(p) or p.shape != q.shape or not np.isfinite(p-q).all():
        raise ValueError("Expected finite endpoint curves")
    order = np.argsort(p-q, kind="stable")
    return p[order], q[order], order


def violation(p, q, utilities):
    """Smallest uniform pairwise additive error for the listed utilities."""
    p, q, order = ordered(p, q)
    u = np.atleast_2d(np.asarray(utilities, float))
    if u.ndim != 2 or u.shape[1] != len(order) or not np.isfinite(u).all():
        raise ValueError("Expected one finite row per scenario")
    a = u[:, order]-q
    b = u[:, order]-p
    fall = np.maximum.accumulate(a, axis=1)-a
    rise = b-np.minimum.accumulate(b, axis=1)
    return float(max(fall.max(initial=0.), rise.max(initial=0.)))


def certificate(p, q, pi):
    """Return two-scenario loss, maximal envelope loss and chord defect."""
    p, q, order = ordered(p, q)
    pi = np.asarray(pi, float)
    if (pi.shape != p.shape or (pi < 0).any() or
            not np.isclose(pi.sum(), 1., rtol=0., atol=1e-10)):
        raise ValueError("Invalid probabilities")
    pi = pi[order]/pi.sum()
    x = p-q
    eq = q@pi
    two = max(p.max()-p@pi, q.max()-eq)
    # At each h, f(x) = min(x,x_h) is a worst permissible perturbation.
    g = x*np.cumsum(pi)-np.cumsum(pi*x)
    regret = q-eq+g
    h = int(regret.argmax())
    support = np.flatnonzero(pi)
    a, b = x[support[0]], x[support[-1]]
    inside = (a < x) & (x < b)
    defect = 0.
    if inside.any():
        left = q[support[x[support] == a]].max()
        right = q[support[x[support] == b]].max()
        chord = left+(right-left)*((x[inside]-a)/(b-a))
        defect = float((q[inside]-chord).max(initial=0.))
    return dict(two=float(two), envelope=float(regret[h]), defect=defect,
                comparator=int(order[h]))
