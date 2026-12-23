# Beyond independent group weights

## A sufficient condition on the unknown utility

Let the finite action set have endpoint utilities P and Q, both admissible. Set x = P−Q, ordering actions by x. Require every possible utility U to satisfy, whenever x_i ≤ x_j,

    Q(j)−Q(i) ≤ U(j)−U(i) ≤ P(j)−P(i).

Equivalently, U = Q + f(x) where f is nondecreasing and 1-Lipschitz on the action coordinates. At repeated coordinates f is single valued. The [independent group model](THEORY.md) satisfies this inequality by summing group increments. This larger class allows dependent objectives and slopes that vary from interval to interval.

## A certificate for any policy

Let X be the coordinate of a random decision drawn from π. For comparator h the largest possible loss is bounded by

    Q(h) − Eπ Q + g(x_h),     g(z) = E[(z−X)₊].

The bound is attained over the maximal admissible class by f(x) = min(x,x_h). Sorting actions and maintaining prefix probability and first moment gives all comparator bounds in one scan. For a smaller utility class they remain upper bounds.

Write B for the larger of the two aggregate regrets under P and Q. Let a and b be the smallest and largest supported coordinates. At each of these coordinates choose the largest supported Q. Let C be the chord joining those two values. Define δ as the largest positive part of Q(h)−C(x_h) strictly inside (a,b), or zero if there is no interior point. Then

    B ≤ full regret ≤ B + δ.

For comparators outside the open interval the bound reduces to a single endpoint scenario. For interior comparators, g is convex and lies below its chord. Replacing Q by its chord plus δ therefore gives at most the larger endpoint loss plus δ. The lower bound follows from admissibility of P and Q.

Every optimizer of the two-scenario LP is supported on maximizers of Q+λx for some dual weight λ in [0,1]. Those support points lie on an upper supporting line, so δ vanishes. Thus the equality of optimal values and two-action solution extend to this entire class, even though two scenarios may underestimate regret for an arbitrary mixture.

## Departures from the condition

If the increment inequalities hold with uniform pairwise additive error ε, then the upper bound increases by at most ε by taking expectations. The hull policy is therefore within ε of the full optimum. For finitely many utilities, compute ε by scanning the maximum drawdown of U−Q and maximum rise of U−P in the sorted order. Bounds only on adjacent increments may accumulate over multiple intervals. The quantities are deterministic diagnostics conditional on the supplied curves.

[Implementation](envelope.py) · [Tests](test_envelope.py). The checks include 300 small games with full enumeration of interval slopes and separate comparisons against irregular utility curves. From the repository root run

```sh
python -B -m unittest discover -s selection_audit -q
```

## How much of the theoretical gain transfers?

This exploratory comparison used 21 internal splits each for MovieLens 100K, MovieLens 1M and Jester. The two Jester panels reused the same choices. The item-intercept multiplier ranges from 0 to 2. Each policy was chosen internally, then evaluated on the outer panel against the same continuous comparator set and with independently uncertain pair weights. The first split gave the following worst expected regrets in percentage points. Smaller values are better.

|Panel|Continuous mixture|Continuous pure|Maximize mean of M and H, continuous|Pure minimax on 21-point grid|Fixed α=1|
|---|---:|---:|---:|---:|---:|
|100K|4.635|4.493|5.124|4.369|7.560|
|1M|1.189|1.150|0.922|1.066|2.641|
|Jester 1|0.739|0.763|0.650|0.718|1.341|
|Jester 2|0.714|0.738|0.696|0.693|1.327|

The continuous mixture lost to the pure grid rule on all four first splits. Over 20 additional splits, the mixture beat the continuous equal-weight objective 12, 14, 16 and 14 times respectively. Against continuous pure minimax it won only 9, 5, 11 and 6 times. These splits share observations and evaluation panels. They provide a sensitivity analysis, with no claim of independent replication or a general advantage from randomization.

The maximal increment class gave a larger regret than independent pair weights on one of the 84 transferred mixtures, by 0.01424 percentage points on 100K. That count is descriptive. Tests in this folder reproduce the theoretical checks. The full training-split experiment is summarized here and requires upstream fitted models beyond the fixed-policy Jester replay.
