# When two scenarios suffice for minimax regret

*Research note and reproducible implementation. Priority remains under review.*

## Setup

A decision is a single index in a finite ordered set. In the application it is a common multiplier of the item intercept. A policy π draws one decision. The adversary sees π before the draw and selects utilities and a **single** comparator h from the same set. Each group e has a utility interval between two endpoints P_e and Q_e, which may be interpolated independently. Incorporate fixed nonnegative group weights in the endpoints. Write P and Q for their sums. Assume the endpoints can be oriented separately in each group so that

    D_e(j) = P_e(j) − Q_e(j) is nondecreasing in j.

There is no monotonicity requirement on either utility itself. Consider a pairwise classifier whose score margin is a_i + α b, with the same slope b for everyone facing this pair. Orient the label so the slope is nonnegative. If prevalence is p and the two recalls are r and s, natural accuracy M and balanced accuracy H satisfy M−H = (p−1/2)(r−s). Since r increases weakly and s decreases weakly, take P_e = M and Q_e = H when p ≥ 1/2, reversing them otherwise. Both labels must occur. The two aggregate scenarios may mix natural and balanced accuracy across groups.

## Result

For a given distribution, the worst regret is

    R(π) = max_h Σ_e max{ P_e(h) − Eπ P_e, Q_e(h) − Eπ Q_e }.

For every pure policy this equals the maximum of the two aggregate regrets. Against a later comparator all groups select P, and against an earlier one all select Q. For a general mixture the equality can fail. Nevertheless,

    min_π R(π) = min_π max{ max P − Eπ P, max Q − Eπ Q }.

An optimal policy exists with support at most two. In fact every optimizer of the two-scenario problem is optimal for the full interval problem.

### Proof

The right side is a lower bound B. Its epigraph LP has a simplex constraint, nonnegativity and two regret inequalities. Any optimal extreme point has at most two positive probabilities. Indeed, k positive probabilities and the epigraph variable require k+1 independent active constraints on those coordinates, and at most three are available.

For a pure extreme point the earlier argument applies. Otherwise let its support be l < r with probability t on r. By finite LP duality there is a weight λ in [0,1] on scenario P such that both support points maximize F = λ P + (1−λ) Q. Set Δ_e = D_e(r)−D_e(l) ≥ 0 and Δ = Σ Δ_e. The tie in F implies P(r)−P(l) = (1−λ)Δ and Q(l)−Q(r) = λΔ. Evaluating the two aggregate scenarios at r and l respectively gives

    B ≥ max{ (1−λ)(1−t), λt } Δ.

For h outside the open support interval all D_e(h)−Eπ D_e have the same weak sign, so one aggregate scenario attains the worst loss. Inside it, put x_e = D_e(h)−Eπ D_e. Then −tΔ_e ≤ x_e ≤ (1−t)Δ_e. At this h the full adversarial loss is

    F(h) − Eπ F + Σ_e max{ (1−λ)x_e, −λx_e }
      ≤ Σ_e max{ (1−λ)(1−t), λt } Δ_e ≤ B.

Every optimal extreme point therefore attains B. The optimal face is bounded and full regret is convex in π, so the conclusion extends to the entire optimal face.

### Linear scan

Let x = P−Q and y = Q. The points already arrive sorted by x. At x* = max P−max Q the two aggregate regrets are equal. This point lies between the x coordinates of a Q maximizer and a P maximizer. Left of x* one may mix toward a P maximizer until x* without increasing the active regret. Right of x* use a Q maximizer. Hence the upper hull at x* gives an optimal action or mixture along a hull edge. Each point enters and leaves the stack at most once. With aggregate curves supplied this takes O(L) time for L states. A dense E by L table first costs O(EL) to aggregate.

For affine margins the only changes occur at roots. Sort the roots and include half votes at ties, endpoints, and representatives of the open intervals. Each changing comparison creates at most two increments. [The code](regret.py) stores these events, without materializing the group by state table. With N inputs it takes O(N log N) time including sorting and O(N+E+L) space. It rejects invalid orientations, and requires distinct representable interval midpoints. It uses floating-point arithmetic.

### Independent certificate

At any h the exact loss is Q(h)−Eπ Q plus the sum of the positive parts of D_e(h)−Eπ D_e. A jump at state k contributes its size times Pr(j≥k) to the expected value. Accumulate changes in those positive parts at each jump to check all comparators in a linear scan. This also checks policies that are suboptimal. A lower bound comes from any λ in [0,1] via

    λ max P + (1−λ) max Q − max_j [λ P(j) + (1−λ) Q(j)].

The implementation also includes a restricted-game solver with best responses as a separate numerical check. Double-oracle optimization and minimax regret under interval data have established precedents, including [Mastin et al.](https://arxiv.org/abs/1401.7043) and [A double oracle approach to minmax regret optimization problems with interval data](https://arxiv.org/abs/1602.01764). This note focuses on the ordered-difference condition and the equality of optimal values.

## Two different failure cases

1. **Evaluating a suboptimal mixture.** For two equally weighted groups let M have rows (.25,1,1) and (1,1,.75), H have rows (.5,1,1) and (1,1,.5). Both M−H rows are nondecreasing. A half-half mixture of the first and last actions has aggregate regret 1/4, but choosing M for group one and H for group two gives 5/16. The middle action has zero regret.
2. **Removing the order assumption.** Take three equally weighted groups, P equal to the identity matrix and Q zero, before weighting. Both aggregate curves are constant. Full regret is (1−min_j π_j)/3. Only the uniform distribution attains 2/9 and it requires three actions. Under any ordering one row has an isolated middle peak, or a valley after flipping its endpoints.

## Reproduce the checks

With NumPy and SciPy installed, run from the repository root

```sh
python -B selection_audit/test_regret.py
```

The tests include 500 ordered tables with varying weights and degeneracies, 40 affine examples with ties, and explicit finite games that enumerate all endpoint assignments. The table API takes an array with axes (group, endpoint, policy). Use Path.from_table(table).hull() to obtain probabilities and the two-scenario certificate. Path.respond(pi) checks full regret.

|Existing panel|Decision states|Best pure regret (pp)|Best randomized regret (pp)|
|---|---:|---:|---:|
|MovieLens 100K|10,327|2.07903|1.92148|
|MovieLens 1M|45,627|0.88213|0.83308|
|Jester 1|324,311|0.60635|0.60506|
|Jester 2|628,023|0.62436|0.62123|

These are exploratory, within-panel optima on the interval [0,2]. They quantify the best achievable tradeoff given the evaluation labels. They do not measure generalization of a choice learned on other users. The hull and full best-response calculations agreed within 2×10⁻¹⁴ on these paths. The pure-to-mixed difference on Jester 2 was only about 0.0031 percentage points. See the [Jester transfer study](README.md) for a separate fixed-policy test and [Harper and Konstan](https://doi.org/10.1145/2827872) for the MovieLens datasets.
