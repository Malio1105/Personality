"""Sparse minimax regret for one ordered family and independent utility intervals."""
import numpy as np
from scipy.optimize import linprog


class Path:
    """Increments at state k relative to k-1. P-Q must be nondecreasing.

    Inputs include group weights. State-independent constants cancel. Duplicate
    (group, state) increments are allowed. alpha lists representatives in order.
    """
    def __init__(self, alpha, groups, group, state, dp, dq):
        self.alpha = np.asarray(alpha, float)
        self.E, self.L = groups, len(self.alpha)
        if (self.E < 1 or self.L < 1 or self.alpha.ndim != 1 or
                not np.isfinite(self.alpha).all() or (np.diff(self.alpha) <= 0).any()):
            raise ValueError("Expected nonempty, strictly ordered states and groups")
        e, k = np.asarray(group, int), np.asarray(state, int)
        p, q = np.asarray(dp, float), np.asarray(dq, float)
        if (e.ndim != 1 or not e.shape == k.shape == p.shape == q.shape or
                (e < 0).any() or (e >= groups).any() or (k < 1).any() or
                (k >= self.L).any() or not np.isfinite(p+q).all()):
            raise ValueError("Invalid increment")
        order = np.lexsort((k, e))
        self.e, self.k, self.q = e[order], k[order], q[order]
        self.d = (p-q)[order]
        if (self.d < -1e-13).any():
            raise ValueError("Orient the endpoints so that P-Q is nondecreasing")
        self.before = np.empty(len(e))
        offsets = np.r_[0, np.bincount(e, minlength=groups).cumsum()]
        for start, stop in zip(offsets, offsets[1:]):
            self.before[start:stop] = self.d[start:stop].cumsum()-self.d[start:stop]
        self.Q = self.scan(self.q)
        self.P = self.Q + self.scan(self.d)

    @classmethod
    def from_table(cls, table, alpha=None):
        """Equal weights, array of shape (group, endpoint, decision)."""
        t = np.asarray(table, float)
        if t.ndim != 3 or t.shape[1] != 2 or not np.isfinite(t).all():
            raise ValueError("Expected finite E x 2 x L table")
        n, _, length = t.shape
        a, b = t[:, 0]/n, t[:, 1]/n
        up = (a-b)[:, -1:] >= (a-b)[:, :1]
        p, q = np.where(up, a, b), np.where(up, b, a)
        e, k = np.indices((n, length-1))
        return cls(np.arange(length) if alpha is None else alpha, n, e.ravel(),
                   k.ravel()+1, np.diff(p).ravel(), np.diff(q).ravel())

    @classmethod
    def affine(cls, group, label, intercept, slope, lo=0., hi=2.):
        """One record per non-tied comparison, true sign ±1, groups 0..E-1.

        The score difference is intercept + alpha*slope. The slope is fixed
        within each group. Both labels must occur. All groups have equal weight.
        """
        e, y = np.asarray(group, int), np.asarray(label, float)
        a, b = np.asarray(intercept, float), np.asarray(slope, float)
        if (not e.size or e.ndim != 1 or not e.shape == y.shape == a.shape == b.shape
                or (e < 0).any() or (abs(y) != 1).any() or not lo < hi
                or not np.isfinite(a+b).all()):
            raise ValueError("Invalid affine comparisons")
        n = np.bincount(e)
        E = len(n)
        pos = np.bincount(e[y > 0], minlength=E)
        if (pos == 0).any() or (pos == n).any():
            raise ValueError("Both signs required in each group")
        ref = np.empty(E)
        ref[e] = b
        if not np.array_equal(ref[e], b):
            raise ValueError("Slopes must be constant within a group")
        root = np.divide(-a, b, out=np.full_like(a, np.inf), where=b != 0)
        ok = (root >= lo) & (root <= hi)
        root, e, y, b = root[ok], e[ok], y[ok], b[ok]
        cuts = np.unique(np.r_[lo, root, hi])
        alpha = np.empty(2*len(cuts)-1)
        alpha[::2], alpha[1::2] = cuts, cuts[:-1]+.5*np.diff(cuts)
        state = 2*np.searchsorted(cuts, root)
        natural = y*np.sign(b)/(E*n[e])
        balanced = y*np.sign(b)/(2*E*np.where(y > 0, pos[e], n[e]-pos[e]))
        up = b*(2*pos[e]-n[e]) >= 0
        p = np.where(up, natural, balanced)
        q = np.where(up, balanced, natural)
        k = np.r_[state, state+1]
        use = (k > 0) & (k < len(alpha))
        return cls(alpha, E, np.tile(e, 2)[use], k[use],
                   .5*np.tile(p, 2)[use], .5*np.tile(q, 2)[use])

    def scan(self, increments):
        return np.bincount(self.k, weights=increments, minlength=self.L).astype(float).cumsum()

    def pure(self):
        return np.maximum(self.P.max()-self.P, self.Q.max()-self.Q)

    def hull(self):
        """Linear scan for an optimal policy and a dual lower bound.

        x=P-Q is already ordered. Use an upper hull in (x,Q). Work with
        increments for x to avoid cancellation at plateaus.
        """
        x = self.scan(self.d)
        y = self.Q
        peak_p, peak_q = self.P.max(), y.max()
        target = np.clip(peak_p-peak_q, x[0], x[-1])
        stack = []
        for k, (u, v) in enumerate(zip(x.tolist(), y.tolist())):
            if stack and u == stack[-1][0]:
                if v <= stack[-1][1]:
                    continue
                stack.pop()
            while len(stack) >= 2:
                a, b, _ = stack[-2]
                c, d, _ = stack[-1]
                if (d-b)*(u-c) > (v-d)*(c-a):
                    break
                stack.pop()
            stack.append((u, v, k))
        pi = np.zeros(self.L)
        if len(stack) == 1:
            pi[stack[0][2]] = 1.
            lam = .5
        else:
            right = next(i for i in range(1, len(stack)) if stack[i][0] >= target)
            a, b, j = stack[right-1]
            c, d, k = stack[right]
            w = (target-a)/(c-a)
            pi[j], pi[k] = 1.-w, w
            lam = np.clip((b-d)/(c-a), 0., 1.)
        lower = lam*peak_p + (1-lam)*peak_q - (y + lam*x).max()
        value = max(peak_p-self.P@pi, peak_q-self.Q@pi)
        return pi, dict(value=float(value), lower=float(lower), dual_p=float(lam))

    def adjacent(self):
        """Best mixture of two consecutive states, including pure actions."""
        a, b = self.P.max()-self.P, self.Q.max()-self.Q
        if self.L == 1:
            return 0., 0, 0.
        diff = a-b
        den = -np.diff(diff)
        t = np.clip(np.divide(diff[:-1], den, out=np.zeros_like(den), where=den != 0), 0, 1)
        costs = np.maximum(a[:-1]+t*np.diff(a), b[:-1]+t*np.diff(b))
        i, j = int(costs.argmin()), int(self.pure().argmin())
        if self.pure()[j] <= costs[i]:
            return float(self.pure()[j]), min(j, self.L-2), float(j == self.L-1)
        return float(costs[i]), i, float(t[i])

    def respond(self, pi):
        """Worst regret, comparator index, and endpoint bits for a distribution."""
        pi = np.asarray(pi, float)
        if (pi.shape != (self.L,) or (pi < 0).any() or
                not np.isclose(pi.sum(), 1., atol=1e-10, rtol=0)):
            raise ValueError("Invalid policy probabilities")
        tail = pi[::-1].cumsum()[::-1]
        mean = np.bincount(self.e, weights=self.d*tail[self.k], minlength=self.E)
        before = self.before - mean[self.e]
        correction = np.maximum(0., before+self.d) - np.maximum(0., before)
        payoff = self.Q - self.Q@pi + np.maximum(-mean, 0).sum() + self.scan(correction)
        h = int(payoff.argmax())
        active = np.bincount(self.e, weights=self.d*(self.k <= h), minlength=self.E)
        return float(payoff[h]), h, (active >= mean).astype(float)

    def utility(self, bits):
        return self.Q + self.scan(self.d*bits[self.e])

    def solve(self, tol=1e-9, rounds=300):
        """Restricted games plus full best responses. Returns numerical bounds."""
        bits = [np.ones(self.E), np.zeros(self.E)]
        base = [self.P.max(), self.Q.max()]
        cols = list(dict.fromkeys(map(int, [self.pure().argmin(),
                                           self.P.argmax(), self.Q.argmax()])))
        matrix = np.array([base[0]-self.P[cols], base[1]-self.Q[cols]])
        relaxed = None
        for step in range(1, rounds+1):
            n = len(cols)
            lp = linprog(np.r_[np.zeros(n), 1.],
                         A_ub=np.column_stack((matrix, -np.ones(len(bits)))),
                         b_ub=np.zeros(len(bits)), A_eq=[np.r_[np.ones(n), 0.]],
                         b_eq=[1.], bounds=[(0, None)]*n+[(None, None)], method="highs",
                         options={"dual_feasibility_tolerance": 1e-10,
                                  "primal_feasibility_tolerance": 1e-10})
            if not lp.success:
                raise ArithmeticError(lp.message)
            pi = np.zeros(self.L)
            pi[cols] = np.maximum(0, lp.x[:-1])
            pi /= pi.sum()
            dual = np.maximum(0., -lp.ineqlin.marginals)
            dual /= dual.sum()
            losses = dual@base - self.utility(dual@np.asarray(bits))
            j = int(losses.argmin())
            lower = float(losses[j])
            if lower < lp.fun - tol/3 and j not in cols:
                more = []
                for v, c in zip(bits, base):
                    more.append(c-self.utility(v)[j])
                matrix = np.column_stack((matrix, more))
                cols.append(j)
                continue
            upper, h, v = self.respond(pi)
            if relaxed is None:
                relaxed = dict(lower=lower, restricted=float(lp.fun), upper=upper)
            if lower > upper + tol:
                raise ArithmeticError("Inverted bounds")
            if upper-lower <= tol:
                return pi, dict(lower=lower, upper=upper, two=relaxed, rounds=step,
                                rows=len(bits), columns=len(cols))
            u = self.utility(v)
            if abs(u[h]-u@pi-upper) > tol:
                raise ArithmeticError("Endpoint witness failed")
            bits.append(v)
            base.append(u[h])
            matrix = np.vstack((matrix, u[h]-u[cols]))
        raise ArithmeticError("Optimality gap remains open")
