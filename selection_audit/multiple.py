"""Sharp pairwise-coverage bound for any number of retained scenarios.

Inputs are COST matrices. Each row is one scenario, each column one action.
The full problem comprises the retained and additional rows together.
"""
import numpy as np
from scipy.optimize import linprog


def sharp_example(k, eta=0.):
    if k < 3 or eta < 0:
        raise ValueError("Expected k >= 3 and nonnegative slack")
    m = k-1
    retained = np.zeros((k, m+2))
    retained[:m, :m] = np.eye(m)
    retained[:m, -1] = 1.
    retained[m, :m] = 1/m
    retained[m, -2] = 2.
    extra = np.full((1, m+2), 1.+eta)
    extra[0, -2] = 0.
    return retained, extra


def regret_rows(cost):
    c = np.asarray(cost, float)
    if c.ndim != 2 or not c.size or not np.isfinite(c).all():
        raise ValueError("Expected a nonempty finite cost matrix")
    return c-c.min(axis=1, keepdims=True)


def evaluate(retained, extra):
    """Maximize full regret on the entire retained optimal face by separate LPs."""
    a, b = regret_rows(retained), regret_rows(extra)
    k, n = a.shape
    if len(a) < 2 or b.shape[1] != n:
        raise ValueError("Need two retained rows and matching action sets")
    eps = max(0., max(float(((b-b[:, h:h+1]).max(0)-(a-a[:, h:h+1]).max(0)).max())
                      for h in range(n)))
    lp = linprog(np.r_[np.zeros(n), 1.], A_ub=np.c_[a, -np.ones(k)], b_ub=np.zeros(k),
                 A_eq=[np.r_[np.ones(n), 0.]], b_eq=[1.], method="highs")
    if not lp.success:
        raise ArithmeticError(lp.message)
    value = float(lp.fun)
    worst = value
    witness = lp.x[:n]
    for row in b:
        audit = linprog(-row, A_ub=a, b_ub=np.full(k, value),
                        A_eq=[np.ones(n)], b_eq=[1.], method="highs")
        if not audit.success:
            raise ArithmeticError(audit.message)
        if -audit.fun > worst:
            worst = float(-audit.fun)
            witness = audit.x
    return dict(value=value, epsilon=eps, worst=worst,
                bound=(k-1)*value+eps, witness=witness.tolist())
