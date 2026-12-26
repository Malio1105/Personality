# Which comparisons preserve minimax regret after costs change?

A decision maker records largest pairwise cost differences and discards the underlying scenarios. Later, an action-specific fee applies in every scenario. Which records suffice to recover the **range of optimal regret** after any such change?

Consider four actions at positions 0, 1, 2, 3 on a line. Suppose all ordered maxima equal the distances. Six directed neighbor records suffice for the upper distance bounds. Two more records, the comparisons between the endpoints, are essential for the lower bounds. Storing these eight numbers preserves the optimal-regret interval under every common fee vector. The decoder need not know that the source was a line.

## What varies

A nonempty compact scenario set C gives D_hi = max over c in C of (c_i−c_h). A randomized policy p has regret max over c in C of (p·c−min_j c_j). Nature sees p before the draw. Given D, the possible minima over p have the [complete-table interval](IDENTIFICATION.md). With b_i = max_h D_hi its two endpoints are values of the cost games

    L_ij = b_i − D_ji,       H_hi = D_hi.

Rows maximize, columns minimize. A fee vector a adds a_i to the cost of action i in every scenario. The summary changes by a_i−a_h in entry hi. The model permits all compatible scenario sets, including ones without any tree, symmetry or factor structure.

Now allow [partial evidence](PARTIAL.md) ℓ ≤ D ≤ u. Let U be the shortest-path closure of u, with empty paths. Exclude negative cycles and require ℓ ≤ U. Set diagonal lower bounds to zero. The tight coordinatewise lower bounds are

    B_hi = max over s,t of (ℓ_st − U_sh − U_it).

Use only finite terms. An empty maximum means minus infinity. Adding a bound x on h→i changes the closed st entry to min(U_st, U_sh+x+U_it). This preserves all lower evidence exactly when x ≥ B_hi. The diagonal lower bounds also exclude a negative cycle through the new edge. The closed upper table is feasible because its own rows realize it. If necessary, cap missing edges at a sufficiently large number to obtain a finite completion. Individual lower extrema can require different tables.

## A quantitative test using just two active actions

Fix a compatible reference D. Let Δ = max(U−B), the diameter in entrywise maximum norm. For finite U let M = max U. For fees in [0,M] compare the two optimal-value intervals, one using only the evidence and the other using the full D. Let E be the supremum of the larger endpoint difference. Then

    (√5−1) Δ / 8 ≤ E ≤ 2 Δ.

Both constants are sharp uniformly over instance sizes. Consequently the evidence preserves the optimal interval for every fee vector exactly when it determines D. If U has an infinite entry, unrestricted fees give unbounded expansion by taking arbitrarily large finite caps.

**Upper estimate.** A change of Δ in the maximum norm changes each column maximum by at most Δ. Thus the lower game changes by at most 2Δ and the upper game by at most Δ. Adding the same fees to both summaries leaves their entrywise differences unchanged. Matrix game values respect these bounds.

**Lower estimate.** Take h,i with U_hi−B_hi=Δ>0 and a feasible table Q attaining B_hi. Measure costs in units of Δ. Put

    w = U_hi+U_ih ≥ 1,       x = U_hi+a_i−a_h,
    l = U_hi−D_hi,           r = U_hi+D_ih.

For any x in [0,1], assign the smaller of the two fees zero and all outside fees M in the same units. The required fee difference belongs to [−U_hi,U_ih]. Every outside action is weakly dominated by the zero-fee action because c_j−c_k ≤ U_kj. This works simultaneously for all compatible sets.

In the resulting two-action game the reference optimum equals F(l,r,x) = (x−l)(r−x)/(r−l) if l<x<r, and zero otherwise. This follows by equalizing the two positive directional losses. The observed upper endpoint is F(0,w,x) ≥ x(1−x). The observed lower endpoint is zero because Q makes i weakly cheapest.

Let t=(3−√5)/4. If l≥t or r≤1−t, evaluate at t or 1−t respectively. Otherwise evaluate at 1/2. The first case gives an upper difference at least t(1−t), the second a lower difference at least (1−2t)/4. Both equal (√5−1)/8. For rational input, the implementation can instead test the midpoint and the two boundaries l,r clipped to [0,1]. A boundary between t and the midpoint has at least the same upper difference, and the midpoint works if the boundary lies farther inside.

**Sharpness.** Take two actions with upper bounds 1/2 both ways and no lower evidence. The reference has both differences (√5−1)/4. Then Δ=1. On [0,1] the observed interval is [0,x(1−x)] while the reference is F(t,1−t,x). The latter peaks at the stated constant. The upper difference is convex on [t,1−t] and is bounded by the same constant outside it. For the opposite bound, take X equal to 3 off diagonal. Let D equal 4 on a cyclic permutation and 2 elsewhere off diagonal. Use the entrywise intervals spanned by X and D. Both tables are feasible and Δ=1. Their lower games have constant row and column sums of 3 and 2n, respectively. Even at zero fees the lower endpoint expands by at least 2−3/n.

The fee cap is also necessary in general. For any 0≤K<M fix the reverse difference at −K and allow the forward difference in [K,M]. Under fees in [0,K] the first action remains weakly cheapest despite positive diameter. This example uses signed entries.

## The minimum exact record set

First suppose D_hi+D_ih>0 for distinct points. Store the union of two families of directed pairs.

1. An **indivisible pair** h→i has no third point j satisfying D_hi=D_hj+D_ji.
2. A **maximal pair** h→i cannot be extended at either end while preserving equality along a shortest path. There is no s≠h with D_si=D_sh+D_hi and no t≠i with D_ht=D_hi+D_it.

This is the unique inclusion-minimal set. To see it, subtract from every row of D the vector of column means, then take pairwise maxima again. This potential shift gives strictly positive distances off the diagonal and preserves all path equalities. The first family is necessary and sufficient for U=D by recursively splitting shortest paths. Given U=D, the formula for B requires each pair to lie on a shortest path for some recorded pair. Extending at either end until no extension is possible gives the second family. Positivity ensures termination. The shift serves only to prove this graph property.

If D_hi+D_ih=0, the two actions have a fixed cost difference. Collapse these equivalence classes. In the shifted distances each class has zero internal distances, and every interclass distance is positive. Strong connectivity within each class is necessary to recover zero paths. A directed cycle suffices in each class of size at least two. Store one representative of every required quotient pair. This gives a minimum-cardinality set even when the decoder has no class labels.

## What does protection against future fees cost?

Suppose the true table is a metric with one unordered diameter pair a,b, of length d, and every point lies between them, so D_aj+D_jb=d. The decoder is given just the selected directed entries. At the current, zero fees, the optimum is d/2 in every compatible completion of the full table. Uniform mixing on a,b gives the upper guarantee. The two endpoint rows of the lower game give the matching dual.

For partial evidence the [lower game](PARTIAL.md) here has entries max(0,β_i−U_ji), where β_i is the largest observed incoming distance or zero. Every row sums to at most d in columns a,b. The inequality is strict for interior rows, since β_i<d. Only endpoint rows with their incoming diameter arc recorded can attain equality. Consequently any dual attaining d/2 must mix the two endpoint rows equally. Its constraint at j requires both path distances U_ja and U_jb to equal the true distances. Conversely, these paths and the two diameter arcs make the same dual and policy work. Interior points need distinct first steps toward the two endpoints. Direct arcs from each interior point to both endpoints suffice.

So current fees require exactly 2n−2 records. Take the metric with d=2 and all other distinct distances one. Every unit arc is indivisible and both diameter arcs are maximal. Future validity requires n(n−1) records, a factor n/2, sharp in this class. The comparison uses the same record format in both cases.

There is also a counting check. At each interior point retain a nonempty subset of eligible first steps toward each endpoint. These choices suffice because the distance to the corresponding endpoint decreases strictly. On a four-point line the two interior points each have one possible first step toward one endpoint and two toward the other. Keeping both diameter arcs leaves four optional arcs from the endpoints to the interior. Exactly 3×3×16=144 masks preserve the current optimum. For the four-point metric with all other distances one, only direct steps qualify. Six arcs are mandatory and six optional, giving 64 masks.

## Rounding changes the design

Assume distinct classes and an identifying graph. Give each record tolerance ±ε. For h≠i, let p_hi be the fewest arcs on a retained shortest h→i path. Let q_hi be the minimum of 1+p_sh+p_it over recorded s→t satisfying D_st=D_sh+D_hi+D_it, with p_jj=0. Define K=max over h≠i of (p_hi+q_hi).

The summary diameter is at most Kε for every ε≥0, with equality for sufficiently small positive ε. The upper change is bounded by adding errors along a shortest path. The lower change uses one lower observation and the two extending paths in the formula for B. At zero error only paths tight at zero can determine the initial slope, since there are finitely many simple paths. The diagonal lower observations have strict slack for distinct classes. Concatenating the three shortest paths gives a simple shortest path, so K≤n. Full storage gives K=2. Any missing directed comparison has p and q both at least two, so K≥4.

For n≥4 ordered points on a line, the minimum exact graph has 2n arcs and K=n. Recursively joining each median to its segment in both directions gives p≤2. Adding both endpoint stars gives q≤2. This uses O(n log n) arcs and gives K≤4. To have K≤4 every ordered pair must admit a shortest path with at most two hops. Bisecting a segment, each crossing pair needs a crossing arc incident with one endpoint. Each crossing arc handles at most the segment length in pairs. This requires a linear number of distinct crossing arcs per level. The two-hop graph bound belongs to the transitive-closure spanner literature.

|Line size|Minimum records|K|Two-hop design plus endpoint stars|K|Full records|
|---:|---:|---:|---:|---:|---:|
|8|16|8|42|4|56|
|32|64|32|310|4|992|
|128|256|128|1,778|4|16,256|

These figures measure uncertainty in pairwise information. The endpoint inequality above translates it into regret units. They do not measure prediction accuracy.

## Relation to prior work

For interval propagation see [Havel, §3.1.1](https://doi.org/10.1002/0470845015.cda018). For the classic path design and its order of growth see [Alon and Schieber, §2](https://arxiv.org/abs/2406.06321) and [Bhattacharyya et al., §1.1.3](https://doi.org/10.1137/110826655). The extra endpoint stars provide short witnesses for the lower side of the error calculation.

[Wang and Boutilier](https://ijcai.org/proceedings/2003/46) use pairwise maximum regret. [Mastin, Jaillet and Chin](https://arxiv.org/abs/1401.7043) formulate randomized regret as a game. [Sou](https://arxiv.org/abs/1503.04753) studies minimum equivalent precedence relations. In particular, the upper-closure reduction and the cycle construction within fixed-difference classes have prior foundations there. The additional requirement here is to preserve witnesses to lower bounds, which rules out shortening an unrecorded distance even when the original upper closure is intact.

## Reproduction

[Exact bounds and probes](fee_identification.py) · [Rounding](rounding.py) · [Game checks](test_fee_identification.py) · [Perturbation checks](test_rounding.py).

From the repository root run

    python -m unittest discover -s selection_audit -p test_fee_identification.py -v
    python -m unittest discover -s selection_audit -p test_rounding.py -v

In the code finite inputs are integers or fractions. Missing observations are None. The implementation uses cubic time and quadratic space. The fee probe returns an explicit separating example, without optimizing over the entire fee box. The storage procedure assumes the complete table is available before selecting records. Priority review remains open.
