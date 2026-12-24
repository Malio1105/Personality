# What do pairwise worst-case comparisons identify?

Suppose that the underlying scenarios are unavailable. We have only the largest cost differences between every ordered pair of actions. This is enough to recover the worst regret of a pure action. For a randomized policy it generally gives an interval. Two explicit cost tables realize both ends simultaneously for all policies, and two small matrix games give the sharp range of the optimal value.

## Setup

There are n actions. A nonempty compact set C contains possible cost rows. Nature sees a distribution π before the action is drawn. Its worst regret is

    R_C(π) = max over rows c and comparators h of [ Σ_j π_j c_j − c_h ].

The observed summary is D_hi = max over c of (c_i−c_h). A consistent summary has zero diagonal and satisfies D_hi ≤ D_hj + D_ji. Individual entries may be negative. We allow any number of scenarios and no further structural restrictions. If the original scenarios must arise from a particular generative model, the bounds below remain valid but may be wider than necessary.

## Simultaneous extremal tables

Put b_i = max_h D_hi. Define H = D and L_ij = b_i−D_ji. Then for every compatible C and every π,

    max_i [ b_i − Σ_j π_j D_ji ] ≤ R_C(π) ≤ max_h Σ_j π_j D_hj.

**Upper end.** Fix a comparator h and upper-bound each difference separately. The matrix H reproduces D because D_hj−D_hi ≤ D_ij with equality for h=i. Its h-th row achieves the expected difference from comparator h. Although an H row may have a negative minimum, optimizing over all comparators cannot exceed the upper bound just proved. Thus H attains that bound for all policies.

**Lower end.** The pure risk of action i is b_i. Take a row attaining it. In that row the regret of action j is at least b_i−D_ji. Average under π and take the maximum over i. Each row of L has minimum zero. Its difference L_it−L_ir = D_ri−D_ti is at most D_rt, with equality at i=t. Therefore L reproduces D and simultaneously attains the lower bound.

Minimizing the two displays over π gives the smallest and largest possible optimal values. Intermediate values are attainable too. Take all pairwise combinations (1−t)l + th of a row l of L and a row h of H, for one common t in [0,1]. The summary stays D and both the risk of a fixed policy and the game value are continuous in t. The two intervals are individually sharp. This does not assert joint attainability of arbitrary pairs of values.

**Sharp pointwise ratio.** For every π and n≥2,

    R_H(π) ≤ Σ_j π_j b_j − min_j π_j b_j ≤ min(n−1, |supp π|) R_L(π).

Indeed, comparator h contributes zero in column h and at most b_j in each other column. The lower table has nonnegative entries and diagonal b, so each π_j b_j is at most R_L(π). The inequality includes zero lower risks. Minimizing gives V_H ≤ (n−1)V_L. For D with zero diagonal and unit off-diagonal entries, L is the identity and H its complement. Both inequalities are equalities for the uniform distribution on any subset, and the full uniform distribution optimizes both games with values 1/n and 1−1/n. The identity example for the gain from randomization appears in [Mastin, Jaillet and Chin](https://arxiv.org/abs/1401.7043). Here the same pairwise summary also admits the complementary game.

**Fixed-cost test.** Every policy is point identified if and only if each row H_h is dominated coordinatewise by a convex combination of L rows. Indeed, for each h, the largest difference between H_h π and R_L(π) equals min over probability vectors λ of max_j [H_hj−(λᵀL)_j] by the finite minimax theorem. Nonpositive values for all h are necessary and sufficient. This certificate concerns the observed costs only.

## Cost shifts and a test for point identification

A common cost vector a replaces D_hi by D_hi + a_i−a_h. For a fixed π write width for upper risk minus lower risk at the same policy. Its maximum over common costs is

    max_h min_i Σ_j π_j [D_hj + D_ji − D_hi].

Indeed, take the h attaining the shifted upper risk. The shifted pure risk of i is at least the shifted entry in row h. Substitution gives the displayed upper bound. Conversely, for a chosen h set a_g = max_i(D_gi−D_hi). Then a_h=0 and h simultaneously attains every shifted column maximum. The bound is attained. One may add a common scalar to make all costs nonnegative.

Consequently every policy has zero width at every common cost if and only if, for each h, some i satisfies D_hj + D_ji = D_hi for **every** j. Necessity follows by using a distribution with full support and nonnegativity of every triangle slack. In a symmetric metric this asks for an opposite point with every point on a shortest path between the two. For the three points 0,1,2 with ordinary distance the middle point fails this test. The maximum width is zero without cost shifts and one when they are allowed.

## What the panels show

We used the [same 21 ranked-list policies](REPAIR.md) and the same independent intervals over histories. Here a policy action is a multiplier, and the pairwise summary compares two multipliers. Cost is negative utility. Regrets use normalized NDCG@3 units. The complete original box supplies a reference value inside the larger class consistent with D.

|Panel|Smallest possible optimum|Original box optimum|Largest possible optimum|Best pure regret|Largest fixed-policy width, original costs|
|---|---:|---:|---:|---:|---:|
|Jester 1|0.0055587613|0.0055588022|0.0055588022|0.0059448292|0.00862506|
|Jester 2|0.0073249955|0.007352856 approximately|0.0073569486|0.0081127986|0.00769984|

On Jester 2 the optimum's interval width is about 0.000032. A particular mixture has a much wider risk interval, [0.01501917, 0.02271901]. These are identification intervals under missing joint information, not sampling confidence intervals. The maximum fixed-policy widths under arbitrary costs were 0.01415 and 0.01518. The costs are mathematical stress tests. No online cost data were collected.

## Reproduction and related structures

[Code](completion.py) · [Completion tests](test_completion.py) · [Width tests](test_width.py). Call `differences(costs)`, then `identify(D)` to obtain two optimal strategies, payoff matrices and primal/dual bounds. Call `max_width(D, variable_cost=True)` for a witness policy and cost. The script validates the diagonal and triangle inequalities. The tests include negative entries, tied actions, interpolation and direct LPs with cost variables.

Pairwise maximum regret is an established concept in [preference elicitation](https://cdn.aaai.org/AAAI/2004/AAAI04-033.pdf). The matrix constructions are related to canonical difference constraints and the generators discussed by [de la Puente](https://www.kybernetika.cz/content/2013/6/897/paper.pdf). The question investigated here is how those representations bound the risk of **every mixture** and what is lost when only pairwise information is retained. Priority review is ongoing.

Specifically, set A=−D. The directed triangle inequalities and zero diagonal imply A is idempotent in max-plus arithmetic. Feasible cost columns c satisfy max_j(A_ij+c_j)=c_i. Transposing each row into a column, the lower table consists of columns of A shifted by row constants, and the upper table consists of columns of −Aᵀ. If D has negative entries, subtract any one feasible cost vector from every scenario to obtain a nonnegative difference matrix before comparing to the normal-matrix convention. Such an action-specific translation changes regret and must be undone for risk evaluation. The two families of generators themselves are established objects.
