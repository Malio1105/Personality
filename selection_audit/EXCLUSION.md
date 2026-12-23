# When does the swap gap meet the order condition?

This note connects the [two-scenario guarantee](THEORY.md) to the original swap experiment. It concerns a design guarantee for one binary item pair. It does not explain away the empirical reversal.

## A test on the donor matrix

Take n people whose true comparisons have signs s_i in {−1,+1}. Let z_j be person j's vote for the positive direction, between zero and one. All votes are nondecreasing in the common decision parameter after orienting the pair. Let W be a fixed row-stochastic matrix, with recipient i drawing donor j with probability W_ij. Write M for matched accuracy, S for swapped accuracy and G = M−S. For scale ρ ≥ 0 set B = (1−ρ)I + ρW. The difference between the objectives M and ρG satisfies

    M − ρG = constant + (Bᵀs)ᵀ z / n.

This follows by writing each expected hit as (1−s_i)/2 + s_i z_j. The difference is monotone for **every** such voting path exactly when all coefficients in Bᵀs are weakly of one sign. If both signs occur, switch the positive coefficients first and the negative ones later. The resulting curve first rises and then falls. A common positive slope with different intercepts realizes this path.

With uniform sampling of all other people the coefficient at j is

    (1−ρn/(n−1))s_j + ρ Σ_i s_i /(n−1).

For ρ=1 every unbalanced group passes the test. For ρ=(n−1)/n all groups pass because the effective donor is uniform including oneself. Balanced accuracy also passes since it is one half plus G scaled by (n−1)/(4np(1−p)), where p is the positive class fraction and both classes occur. The scale changes the decision objective and must be chosen explicitly.

## A sharp bound for self-excluding designs

Assume n is even, n ≥ 2. Choose W **before** knowing the labels, with a zero diagonal and no constraints on column sums. Define a curve's defect as the smaller of its largest rise and its largest drawdown over ordered pairs of decision points. Then

    min_W max_{balanced s} sup_{monotone votes} defect(M − ρG)
        = |1−ρn/(n−1)| / 2.

For balanced signs the vector b = Bᵀs sums to zero. Its positive and negative masses are each half its ℓ₁ norm. Monotonicity of the votes bounds either directional change by ‖b‖₁/(2n), and switching the two sets successively attains both bounds. Under uniform balanced signs, distinct signs have expected product −1/(n−1). The diagonal of W vanishes, so

    max_s ‖Bᵀs‖₁ ≥ E ‖Bᵀs‖₁ ≥ |E sᵀBᵀs| = n |1−ρn/(n−1)|.

Uniform off-diagonal W attains the bound for every balanced assignment. In particular the unscaled gap has unavoidable worst-case defect 1/[2(n−1)].

**Uniqueness at zero defect.** If the defect vanishes for every balanced labeling and every path, Bᵀs must vanish for every balanced s. Exchanging opposite signs shows that any two rows of B coincide. All its diagonal entries are 1−ρ, forcing the common row to be uniform and ρ=(n−1)/n. Thus uniform off-diagonal sampling with that correction is the unique zero-defect solution in this class. This argument requires an even group size and a label-independent design. Uniqueness is not claimed for the unscaled objective.

## Numerical and empirical checks

Run `python -B selection_audit/exclusion.py` from the repository root. The script optimizes over asymmetric designs for n=2,4,6,8 and five scales each, then checks 400 randomly generated designs against all balanced sign patterns. The largest absolute error across the 20 LP optima was below 5×10⁻¹⁶ in our run.

Across 470 item pairs from the four exploratory panels, only one was exactly balanced, with 26 people on each side. Its observed unscaled curve was monotone on [0,2] despite the potential design failure. All other pairs satisfied the coefficient test. The result describes what is possible under arbitrary voting paths. No observed improvement from fixing a monotonicity violation is claimed.
