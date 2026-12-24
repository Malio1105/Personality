# Why two scenarios are special

Suppose a finite set of actions is evaluated under uncertain utilities. We retain k ≥ 2 possible scenarios. For each ordered pair (h,i), compare the largest utility advantage of h over i in the full set with that in the retained set. Let ε be the largest difference between these two numbers. Let W be the minimum worst regret using only the retained scenarios. A decision maker may randomize. The comparator is a single action, and the adversary knows the distribution but cannot observe the realized action.

**Result.** For *every* optimizer π of the retained game, its full worst regret R obeys

    W ≤ R ≤ (k−1)W + ε.

Both coefficients are sharp, even for a unique retained optimizer. Thus preserving every pairwise comparison suffices for two scenarios. With three or more, even perfect pairwise coverage can miss a factor k−1. This is a worst-case statement over different instances. It does not say that adding a scenario to a particular instance must hurt.

## Proof

Let L_si ≥ 0 be the regret of action i under retained scenario s, obtained by subtracting its utility from the best utility in that row. An optimal dual distribution λ on retained rows satisfies

    Σ_s λ_s L_sh ≥ W for every h, with equality on the support of π.

For W>0, fix a comparator h and set c_s = max(0, 1−λ_s L_sh/W). Each supported i satisfies λ_s L_si ≤ W. Hence

    L_si − L_sh ≤ c_s L_si.

For any full scenario u, by pairwise coverage,

    u_h − u_i ≤ ε + max_s (L_si − L_sh) ≤ ε + Σ_s c_s L_si.

Take expectations under π. Each row has expected loss at most W, while

    Σ_s c_s = k − Σ_s min(1, λ_s L_sh/W) ≤ k−1.

The last step follows from the dual inequality for h. Maximizing over h and u gives the bound. If W=0 every supported action has zero loss in every retained row, so pairwise coverage directly bounds R by ε. The reverse inequality W ≤ R follows by inclusion.

Two refinements are immediate. One may use the actual row expectations in place of W in the weighted sum. Also, only one maximizing row is needed per supported action, giving the alternative factor min(k−1, support size). For k=2 this proof gives the upper bound in the [uniform-offset identity](COMPRESSION.md) without any prior ordering assumption.

## Sharp example

Take k≥3, m=k−1 and c=1/m. Use m ordinary actions and two additional ones h and d. Write costs, with a minimum of zero in each row.

* Retained row i among the first m charges 1 for ordinary action i and d, zero elsewhere.
* The final retained row charges c on all ordinary actions, 2 on h, and 0 on d.
* An omitted row charges 0 on h and 1+η everywhere else, with η≥0.

Mix the first m rows with probability 2/(3m) each and the final row with probability 1/3. Expected cost is c on every ordinary action and 2/3 on h and d. The unique retained minimizer therefore places 1/m on each ordinary action, with W=c. Indeed, neither h nor d can receive positive probability and each ordinary action must have probability at most c. The missing pairwise advantage is ε=η. Full regret is 1+η=(k−1)W+ε. Scaling every cost by a common positive factor fits any desired positive range. For k=2 the [attaining offsets](COMPRESSION.md) establish sharpness.

For example, when k=3 and η=0, rows of the cost matrix in order are

|Scenario|Action 1|Action 2|h|d|
|---|---:|---:|---:|---:|
|Retained 1|1|0|0|1|
|Retained 2|0|1|0|1|
|Retained 3|1/2|1/2|2|0|
|Omitted|1|1|0|1|

The omitted scenario realizes two losses at once. The pairwise envelope permits different retained rows to witness the two losses separately. This distinction matters when the policy mixes actions.

## Reproduce and interpret

Run `python -B selection_audit/test_multiple.py` with NumPy and SciPy. The [two-stage LP](multiple.py) first minimizes retained regret and then maximizes each omitted loss over the entire retained optimal face. [Tests](test_multiple.py) include 60 sharp constructions and 240 other instances. Inputs are costs. Subtract each row minimum to obtain regret.

A separate integer audit enumerated all multisets of three or four normalized binary rows on five actions and each possible additional normalized binary row. The all-one row normalizes to the zero row. The count treats different action labels as different instances.

|Retained rows|Games|ε=0|ε=0 with underreporting|ε=0 with W>0 and equality|Violations|
|---|---:|---:|---:|---:|---:|
|3|169,136|31,066|2,145|2,145|0|
|4|1,437,656|394,576|50,575|980|0|

Here underreporting means that at least one retained optimizer has full regret above W. Counts are finite mathematical checks, not empirical rates. R measures the risk of a retained optimizer. It is distinct from the minimum regret attainable after adding the omitted rows.

**Prior work and status.** Pairwise maximum regret and action-specific costs are established ideas, for example in [Boutilier, Sandholm and Shields](https://cdn.aaai.org/AAAI/2004/AAAI04-033.pdf), equations (2)–(7). [Randomized minimax regret](https://arxiv.org/abs/1401.7043) supplies the broader game formulation. The specific claim evaluated here is the sharp loss in moving from pairwise coverage to a common scenario against a mixture. Independent priority review is ongoing.
