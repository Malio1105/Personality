"""Worst completion of a pairwise cost summary, including negative entries."""
import numpy as np
from scipy.optimize import linprog


def differences(cost):
    """D[h,i] is the largest cost of action i relative to h in any row."""
    c = np.asarray(cost, float)
    if c.ndim != 2 or not c.size or not np.isfinite(c).all():
        raise ValueError("Expected a finite nonempty matrix")
    return np.stack([(c-c[:, h:h+1]).max(0) for h in range(c.shape[1])])


def complete(d, slack=0.):
    """Return one coefficient row per comparator and an optimal policy."""
    d = np.asarray(d, float)
    if (d.ndim != 2 or d.shape[0] != d.shape[1] or not d.size or
            not np.isfinite(d).all() or not np.isfinite(slack) or slack < 0):
        raise ValueError("Invalid pairwise summary or tolerance")
    n = len(d)
    if np.max(abs(np.diag(d))) > 1e-10:
        raise ValueError("Diagonal must vanish")
    for h in range(n):
        if (d-d[:, h:h+1]-d[h:h+1]).max() > 1e-10:
            raise ValueError("Directed triangle inequality violated")
    a = d+slack*(1.-np.eye(n))
    return solve_rows(a)


def solve_rows(a):
    """Solve the zero-sum game whose rows are payoff coefficients."""
    n = a.shape[1]
    lp = linprog(np.r_[np.zeros(n), 1.], A_ub=np.c_[a, -np.ones(n)],
                 b_ub=np.zeros(n), A_eq=[np.r_[np.ones(n), 0.]], b_eq=[1.],
                 bounds=[(0, None)]*n+[(None, None)], method="highs",
                 options={"dual_feasibility_tolerance": 1e-10,
                          "primal_feasibility_tolerance": 1e-10})
    if not lp.success:
        raise ArithmeticError(lp.message)
    pi = np.maximum(0., lp.x[:-1])
    pi /= pi.sum()
    dual = np.maximum(0., -lp.ineqlin.marginals)
    dual /= dual.sum()
    lower, upper = float((dual@a).min()), float((a@pi).max())
    if upper-lower > 1e-8 or lower-upper > 1e-8:
        raise ArithmeticError("Gap exceeds tolerance")
    return pi, a, dict(lower=lower, upper=upper)


def identify(d):
    """Return lower and upper games, each as policy, payoff matrix and bounds.

    No extra restrictions on scenario count or provenance are imposed.
    """
    high = complete(d)
    a = high[1]
    low = solve_rows(a.max(axis=0)[:, None]-a.T)
    return low, high


def max_width(d, *, variable_cost=False):
    """Largest pointwise risk ambiguity over policies, optionally over costs too.

    Returns a maximizing policy, an attaining common cost and both LP bounds.
    This is a difference at the SAME policy, not a difference of optimized values.
    """
    a = complete(d)[1]
    best = None
    for h in range(len(a)):
        reference = a[h] if variable_cost else a.max(0)
        # Rows j are policy actions; columns i index witnesses for the lower end.
        slack = a[h, :, None]+a-reference[None, :]
        pi, _, cert = solve_rows(-slack.T)
        offset = (a-a[h]).max(1) if variable_cost else np.zeros(len(a))
        offset -= offset.min()
        lower, upper = -cert["upper"], -cert["lower"]
        if best is None or lower > best["lower"]:
            best = dict(pi=pi, offset=offset, lower=lower, upper=max(
                upper, best["upper"] if best is not None else upper))
        else:
            best["upper"] = max(best["upper"], upper)
    return best
