# How much regret can two representative scenarios hide?

A model may face an additional cost after evaluation. For example, a latency penalty can vary by model while remaining the same across preference scenarios. Can two utility curves be kept for later decisions, and how far could they understate the resulting risk? This note gives an exact worst-case diagnostic. Priority remains under review.

## A sharp uniform guarantee

Let U be a nonempty compact set of utility vectors on a finite action set. Retain P,Q in U. A common offset b changes each scenario u to u+b. Offsets are unrestricted across actions. Adding the same scalar everywhere changes no regret, so offsets can also be expressed as nonnegative costs. A policy π is a probability distribution over actions. The adversary knows the distribution but cannot observe its draw.

Write R_b(π) for the largest difference between a single comparator's utility and the policy's expected utility, maximizing over scenarios and comparators. Write B_b for the corresponding two-scenario risk and W_b for its minimum. Define

    ε = max over h,j of
        [ max over u in U of (u_h − u_j) − max(P_h − P_j, Q_h − Q_j) ].

**Claim.** The maximum of R_b(π) − W_b over all offsets and all two-scenario minimizers is exactly ε. Its supremum remains ε when restricted to unique deterministic minimizers. In particular, ε=0 is necessary and sufficient for equality of the two optimal values at every offset.

**Upper bound.** Put x=P−Q and X=x_j with j drawn from π. Write Q'=Q+b. For each comparator h the loss is at most

    Q'_h − Eπ Q' + Eπ[(x_h − X)₊] + ε.

This follows by taking the defining pairwise inequality against each action before averaging. Every two-row minimizer is supported on maximizers of Q'+λx for an optimal dual probability λ in [0,1]. Outside the open span of the supported coordinates the expression without ε reduces to the P or Q loss. Inside, bound Q'_h by its supporting line. The resulting expression without ε is convex in x_h, hence no larger than its maximum at the two ends. At both ends the supporting line is attained and the loss is at most W_b. This includes a singleton support, for which there is no interior.

**Attainment and necessity.** Pick a maximizing pair (h,j) and set

    b_i = −max(P_i−P_j, Q_i−Q_j).

Action j is best under both retained rows, so W_b=0. Its full regret is exactly ε. Lower every other action by τ>0 and j becomes the unique two-row optimizer with full risk max(0, ε−τ). If 0<τ<ε, the full optimum is strictly positive. A zero-risk distribution would have to use only j because P and Q strictly favor it, yet j loses in a witness scenario. This proves necessity.

**What the number means.** The risk shortfall splits into policy suboptimality plus the difference between the two optimal values. Either part can vanish. For P=Q=(0,0) and the additional scenario (1,0), at zero offset action two has full regret one while the full optimum is zero. Also include (−1,0) and the full optimum becomes one half. In both cases ε=1. A fixed arbitrary mixture need not satisfy the bound for two-row optimizers. See the [counterexample](THEORY.md).

## Choosing two representatives for a box

Suppose u_j = c_j + z·v_j for a common z in [−1,1]^E. For independently interpolated endpoint rows, c_j is the weighted mean of the endpoint midpoints and v_j collects their weighted half differences. For representatives z₁,z₂ let a=(z₁−z₂)/2 and m=(z₁+z₂)/2. Taking both directions of each action pair gives

    ε = max over g = v_j−v_i, i<j, of
        [ ‖g‖₁ − |a·g| + |m·g| ].

Replacing the pair by ±a is feasible and can only reduce the bound. Consequently one seeks a linear projection to the line minimizing the largest additive distance loss. Zero error is possible exactly when the action vectors can be ordered coordinatewise after independent coordinate flips. Equality in the ℓ₁ bound requires every varying coordinate to have unit-magnitude projection coefficient and all nonzero contributions for each pair to agree in sign. Sorting by projection then gives the order.

### An upper bound and a global certificate

For oriented differences g_e put d_e=‖g_e‖₁. Dropping the absolute value on the projection gives a signed problem. Its optimum is

    min over ‖a‖∞≤1 of max_e (d_e−a·g_e)
      = max over simplex λ of [ λ·d − ‖Σ_e λ_e g_e‖₁ ].

The equality follows from finite linear programming duality. Iteratively add the sign of the dual-weighted sum as a candidate projection. Every feasible direction yields an upper bound for the original absolute-value objective.

Given such an upper bound H, take a longest edge g₀. If d₀>H, flip the projection globally so its dot product with g₀ is positive. For any edge with d_e>H, the inequality

    d₀+d_e−‖g₀−g_e‖₁ > 2H

forces a positive dot product. A negative one would require a·(g₀−g_e) ≥ d₀+d_e−2H, which is impossible. Replace the minus by a plus inside the norm to force a negative sign. The dual on forced edges alone lower-bounds the unrestricted optimum. When the bounds disagree the program reports an interval. It does not assume a global solution for every data set.

## Checks and scope

Run `python -B selection_audit/test_compression.py` from the repository root with NumPy and SciPy. [Code](compression.py) and [tests](test_compression.py) cover 240 finite utility tables, 60 box instances checked against all action orders, and 120 independent LP checks of the [repair distance](REPAIR.md). For an explicit table, call `gap(U, P, Q)` for the bound, witness pair and attaining offset. For weighted half-differences with shape (actions, groups), `compress(v)` returns a direction and lower and upper bounds.

A separate local integer enumeration checked all 531,441 three-scenario, four-action tables with entries in {−1,0,1} and 81 offsets per table. No upper-bound violation occurred. An attaining offset was also checked for every table. These finite calculations check the implementation. The mathematical guarantee comes from the proof above.

In the [ranked-list stress test](REPAIR.md), each history can interpolate independently between matched NDCG@3 and the swap gap. The 21 actions are common intercept multipliers. Results below are in **millionths of a normalized score**. All 210 edge signs were forced on each panel.

|Panel|Common endpoints ε|Row-oriented ε|Optimized ε interval|Original risk, common|Original risk, optimized|Original risk, symmetric repair|
|---|---:|---:|---:|---:|---:|---:|
|Jester 1|0.18170|0.16616|0.16577–0.16586|5558.804|5558.832|5558.827|
|Jester 2|69.7264|66.1056|55.80123–55.80133|7366.830|7360.062|7357.467|

The optimized pair reduces worst-case underreporting by about 20% on the second panel, an absolute change of about 0.000014. At zero offset the earlier symmetric correction attains a slightly smaller actual regret on both panels. These are within-panel audits. No deployment costs were observed. No improvement in predictive accuracy is inferred.

**Related result.** [Becker, Halffmann and Schöbel](https://arxiv.org/abs/2612.05257) study transformations of uncertainty sets, including reduction to generating points under affine uncertainty. A box can have exponentially many generating vertices. The question here concerns a prescribed pair, its optimizers under every common offset, and the maximum shortfall when those vertices are omitted.
