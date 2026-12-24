# What can be certified from missing or imprecise comparisons?

Suppose only some maximum cost differences are recorded. We have intervals

    ℓ_uv ≤ max over c in C of (c_v − c_u) ≤ u_uv.

A missing lower or upper bound is −∞ or +∞ respectively. C is any nonempty compact set of real cost scenarios on n actions. Each lower bound requires a witness, possibly a different scenario for each edge. Each upper bound applies to every scenario. We use the [same regret as for complete summaries](IDENTIFICATION.md), where nature sees a policy π before its random draw.

## The two envelopes

Let U be the directed shortest-path closure of the upper bounds, including empty paths. Evidence is feasible exactly when there is no negative cycle and ℓ ≤ U entrywise. Define

    m_j = −min_t U_jt
    β_v = max(m_v, max_u (m_u + ℓ_uv))
    L_vj = max(m_j, β_v − U_jv).

For every compatible C and every policy π,

    max_v L_v π ≤ R_C(π) ≤ max_h Σ_{j:π_j>0} π_j U_hj.

L itself is a compatible cost table attaining all lower bounds simultaneously. The upper expression is the exact supremum. A single finite table attains it simultaneously wherever it is finite. This includes signed differences. With a complete exact summary D, the formulas reduce to the [two complete tables](IDENTIFICATION.md). For instance, m_u + D_uv ≤ max_t D_tv by taking t minimizing D_ut and applying the triangle inequality. Also m_j ≤ max_t D_tv − D_jv by the same argument.

**Feasibility and upper bound.** Every cost row must satisfy the path bounds, giving necessity and the upper bound. Replace missing upper edges by a large finite M and take the closure U(M). For large M there is no negative cycle, all finite distances stay fixed and all formerly infinite distances diverge. This follows by considering simple cycles and simple paths. The rows of U(M) have maximum differences exactly U(M) by the directed triangle inequalities. They satisfy every lower bound for sufficiently large M. They attain the upper expression on every finite-risk policy, and their risks diverge on every other fixed policy.

**Lower bound.** Every regret row r, normalized to minimum zero, satisfies r_j ≥ m_j. For every v there is a row with r_v ≥ β_v by the incoming lower evidence and compactness. That row dominates L_v coordinatewise. Thus each L row has minimum zero, using the feasibility just proved and L ≥ 0. Both m and the vector with entries β_v − U_jv obey every finite upper difference constraint by triangle inequalities. Their coordinatewise maximum does too. Finally L_vv = β_v and L_vu ≤ β_v − ℓ_uv. Row v witnesses every incoming lower constraint at once. This proves compatibility and simultaneous attainment.

## Finite optima can have an open endpoint

Let J contain the actions reachable from every node. The smallest possible optimal value is the game value of L. When J is empty, the largest value is unbounded in the sense of a supremum. Otherwise the supremum A is the value of the rectangular matrix game U[:,J]. To see this, mix an optimal dual distribution over rows with an arbitrarily small positive fraction of the uniform distribution. Against this mixture all columns outside J diverge in U(M), and the loss on J can be made arbitrarily small. The restricted optimal policy supplies the reverse bound. With J empty use the uniform row distribution alone. All intermediate values occur by taking weighted Minkowski sums of compatible sets, which preserve the intervals and give continuous game values.

For two actions observe only max(c₂−c₁)=1. Then J={2} and A=1. For any finite reverse maximum q≥−1 the value is zero for q≤0 and q/(1+q) otherwise. Every such q is feasible. The exact optimal-value interval is [0,1).

**Attainment test.** A finite A is attained precisely when a restricted optimal dual distribution y has the following property for every j outside J. Either some h with y_h>0 has U_hj infinite, or the y-weighted average of the finite entries on its support is at least A. Sufficiency follows by taking M large. Necessity follows because all differences in any compact attaining set are bounded by some M. The corresponding U(M) has value A and its optimal dual works.

To test this, start with the restricted optimal dual polytope. For each pending column maximize the mass on rows with an infinite entry there. If the maximum is zero, impose its finite average constraint, filling unused infinite entries with zero, and remove the column from consideration. Repeat. An empty polytope means that A is excluded. If every remaining column can receive positive mass on infinite entries, averaging its individual witnesses satisfies all of them at once. This takes at most n−|J| rounds of adding constraints. Floating-point tolerances can obscure a very small positive mass.

## Illustration with the 21 ranked-list decisions

The same two [Jester panels](IDENTIFICATION.md) give a retrospective illustration. Chain stores both directions between neighboring grid points. Star stores both directions to the central point. Band stores both directions up to distance two in grid indices. The error row allows ±0.0001 per recorded maximum. Entries below give the possible optimal-value interval over arbitrary compatible scenario sets.

|Design|Directed edges|Panel 1|Panel 2|
|---|---:|---|---|
|Chain|40|[0.00023633, 0.00555912]|[0.00017554, 0.00743824]|
|Star|40|[0.00230526, 0.01072028]|[0.00252853, 0.01140245]|
|Band|78|[0.00077886, 0.00555899]|[0.00063458, 0.00742185]|
|Complete|420|[0.00555876, 0.00555880]|[0.00732500, 0.00735695]|
|Complete with error|420|[0.00537030, 0.00565880]|[0.00714104, 0.00745695]|

At equal storage the chain preserves the upper bound better in both panels. The star retains a higher lower bound. The intervals describe information loss, with no statistical coverage claim.

## Reproduction and scope

Run `python -m unittest discover -s selection_audit -p test_partial.py -v` from the repository root. In [partial.py](partial.py), `envelopes(lower, upper)` returns L and U. `interval(lower, upper)` returns the two games and a finite-end attainment flag. An unbounded upper endpoint returns None for the last two outputs. The [tests](test_partial.py) use LPs for separate witnesses, comparator LPs and independent enumeration of dual supports.

[Benabbou and Perny](https://ijcai.org/Proceedings/2017/0637.pdf) study lottery regret with partial preferences. Shortest paths and least feasible potentials are standard difference-constraint tools. Our question concerns the range over **sets** of scenarios satisfying observations about their maxima. A single common utility satisfying all lower constraints would be a different model. Priority review remains open.
