"""Small exact checks for the self-exclusion minimax bound."""
from itertools import combinations
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import eye, kron, hstack, vstack, csr_matrix


def balanced(n):
    if n < 2 or n % 2:
        raise ValueError("Expected a positive even size")
    subsets = list(combinations(range(n), n//2))
    s = -np.ones((len(subsets), n))
    for row, pos in zip(s, subsets):
        row[list(pos)] = 1
    return s


def optimize(n, rho):
    """LP over all off-diagonal row-stochastic designs, including asymmetric ones."""
    s = balanced(n)
    m = len(s)
    # Variables are vec(W) in row order, one absolute value per sign and
    # column, and a common epigraph variable in path-defect units.
    left = rho*kron(s, eye(n))
    center = (1-rho)*s.ravel()
    z = csr_matrix((m*n, 1))
    cap = kron(eye(m), np.ones((1, n)))
    inequalities = vstack([hstack([left, -eye(m*n), z]),
                           hstack([-left, -eye(m*n), z]),
                           hstack([csr_matrix((m, n*n)), cap, -2*n*np.ones((m, 1))])])
    sums = hstack([kron(eye(n), np.ones((1, n))), csr_matrix((n, m*n+1))])
    bounds = [(0, 0 if i == j else 1) for i in range(n) for j in range(n)]
    lp = linprog(np.r_[np.zeros(n*n+m*n), 1.], A_ub=inequalities,
                 b_ub=np.r_[-center, center, np.zeros(m)], A_eq=sums,
                 b_eq=np.ones(n), bounds=bounds+[(0, None)]*(m*n+1), method="highs")
    if not lp.success:
        raise ArithmeticError(lp.message)
    return lp.fun, lp.x[:n*n].reshape(n, n)


def check():
    rng = np.random.default_rng(127)
    max_error = 0.
    cases = samples = 0
    for n in (2, 4, 6, 8):
        s = balanced(n)
        uniform = (np.ones((n, n))-np.eye(n))/(n-1)
        for rho in (0., .25, (n-1)/n, 1., 1.25):
            target = abs(1-rho*n/(n-1))/2
            value, w = optimize(n, rho)
            cases += 1
            max_error = max(max_error, abs(value-target))
            if target == 0:
                np.testing.assert_allclose(w, uniform, atol=1e-8)
            for _ in range(20):
                w = rng.random((n, n))
                np.fill_diagonal(w, 0)
                w /= w.sum(axis=1, keepdims=True)
                b = s @ ((1-rho)*np.eye(n)+rho*w)
                mass = abs(b).sum(axis=1)/(2*n)
                if mass.max() < target-1e-10:
                    raise AssertionError("Lower bound failed")
                # All positive votes switch first, then the remaining votes.
                votes = np.stack([np.zeros_like(b), (b > 0).astype(float), np.ones_like(b)])
                curve = (votes*b).sum(axis=2)/n
                rise = (curve-np.minimum.accumulate(curve, axis=0)).max(axis=0)
                fall = (np.maximum.accumulate(curve, axis=0)-curve).max(axis=0)
                np.testing.assert_allclose(np.minimum(rise, fall), mass, atol=1e-10)
                samples += 1
    if max_error > 1e-8:
        raise AssertionError("LP disagreement")
    return dict(linear_programs=cases, random_designs=samples, max_error=float(max_error))


if __name__ == "__main__":
    print(check())
