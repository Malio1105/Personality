"""Sharp risk bounds from partially observed intervals on maximum cost differences."""
import numpy as np
from scipy.optimize import linprog
from completion import solve_rows


def envelopes(lower, upper, tol=1e-10):
    """Return the least risk table L and the extended upper coefficients U.

    Entry (i,j) bounds max(c[j]-c[i]). Missing observations are -inf / +inf.
    L is a finite compatible cost matrix. Infinite U entries are limits only.
    """
    lo = np.asarray(lower, float)
    d = np.array(upper, dtype=float, copy=True)
    if (d.ndim != 2 or d.shape != lo.shape or not d.size or
            d.shape[0] != d.shape[1] or not np.isfinite(tol) or tol < 0 or
            np.isnan(d).any() or np.isnan(lo).any() or
            np.isneginf(d).any() or np.isposinf(lo).any()):
        raise ValueError("Expected square arrays with valid one-sided limits")
    if np.min(d.diagonal()) < -tol:
        raise ValueError("Negative self-loop")
    np.fill_diagonal(d, 0.)
    with np.errstate(over='raise', invalid='raise'):
        for k in range(len(d)):
            d = np.minimum(d, d[:, k:k+1]+d[k:k+1])
            if np.min(d.diagonal()) < -tol:
                raise ValueError("Negative cycle")
            np.fill_diagonal(d, 0.)
        if np.any(lo > d+tol):
            raise ValueError("Lower evidence exceeds a path upper bound")
        floor = -d.min(axis=1)
        beta = np.maximum(floor, (floor[:, None]+lo).max(axis=0))
        table = np.maximum(floor[None, :], beta[:, None]-d.T)
    if np.max(table.min(axis=1)) > 5*tol:
        raise ArithmeticError("Normalization error")
    return table, d


def attainment(d, value, tol=1e-9):
    """Decide finite endpoint attainment numerically by shrinking a dual polytope.

    d is the closed upper matrix. value is the game value on universal columns.
    Positive masses below tol may be classified as zero. Use exact arithmetic
    for borderline decisions. Return a dual distribution, or None for an open end.
    """
    n = len(d)
    finite = np.isfinite(d)
    active = finite.all(axis=0)
    pending = set(np.flatnonzero(~active))
    a = np.where(finite, d, 0.)

    def optimize(objective):
        res = linprog(-objective, A_ub=-a[:, active].T,
                      b_ub=np.full(active.sum(), -value),
                      A_eq=np.ones((1, n)), b_eq=[1.], method='highs',
                      options=dict(primal_feasibility_tolerance=1e-10,
                                   dual_feasibility_tolerance=1e-10))
        if res.status == 2:
            return None
        if not res.success:
            raise ArithmeticError(res.message)
        return res.x

    while pending:
        forced, witnesses = set(), []
        for j in sorted(pending):
            mask = (~finite[:, j]).astype(float)
            y = optimize(mask)
            if y is None:
                return None
            if mask @ y <= tol:
                forced.add(j)
            else:
                witnesses.append(y)
        if not forced:
            return np.mean(witnesses, axis=0)
        active[list(forced)] = True
        pending -= forced
    return optimize(np.zeros(n))


def interval(lower, upper):
    """Return both strategies and value bounds. None denotes unbounded above.

    The upper strategy minimizes the supremum risk over compatible sets.
    The upper value of a compatible game may only approach that supremum.
    """
    table, d = envelopes(lower, upper)
    low = solve_rows(table)
    keep = np.isfinite(d).all(axis=0)
    if not keep.any():
        return low, None, None
    p, _, bounds = solve_rows(d[:, keep])
    full = np.zeros(len(d))
    full[keep] = p
    attained = True
    if not keep.all():
        attained = attainment(d, bounds['lower']) is not None
    return low, (full, d, bounds), attained


def upper_risk(d, policy):
    """Evaluate an extended upper envelope without multiplying zero by infinity."""
    p = np.asarray(policy, float)
    if (p.shape != (len(d),) or not np.isfinite(p).all() or
            (p < 0).any() or abs(p.sum()-1) > 1e-9):
        raise ValueError("Expected a policy")
    positive = p > 0
    return float(np.max(d[:, positive] @ p[positive]))
