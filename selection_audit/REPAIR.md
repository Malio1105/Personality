# A bound when some utility differences reverse direction

The half-drawdown result below is closely related to the classical [uniform isotonic regression result of Boyarshinov and Magdon-Ismail](https://cs.rpi.edu/~magdon/ps/tech/iso_tech.pdf). The best uniform error after a free vertical shift is half the range of the residual. Splitting the difference correction equally between the endpoints therefore gives the same minimax quantity in the increment norm. We use this fact to bound regret.

The [exact theorem](THEORY.md) assumes each group has a monotone endpoint difference. This note gives a controlled approximation on any **finite ordered table**. Each group has two endpoints. Its interpolation weight is fixed across actions, can vary independently across groups, and is unknown during selection. Use equal group weights below.

## A symmetric correction

For each group, orient the two endpoints P and Q so that the largest drawdown of D = P−Q is as small as possible. This amounts to taking the smaller of the largest rise and largest fall in the original difference. Call that amount d. Let C be the running maximum of D minus D itself. Thus 0 ≤ C ≤ d. Replace P by P+C/2 and Q by Q−C/2. Their new difference is nondecreasing.

For a fixed interpolation weight γ on Q, this changes the utility curve by (1−2γ)C/2. Between any two actions the change in a utility difference is at most d/2 in magnitude. The same bound applies when one action is replaced by a distribution. Averaging over groups and maximizing over the comparator and weights shows that the worst regret for **any** policy changes by at most ε/2, where ε is the mean of d. Comparing the corrected optimum and the original optimum twice gives an original-table excess regret of at most ε for the corrected solution.

At a pair of actions attaining the drawdown, any correction making D nondecreasing must compensate at least d between the two endpoints' increments. At least one endpoint increment must therefore change by d/2 or more. Symmetric correction attains this minimum worst increment perturbation. A one-sided running maximum has an excess guarantee of 2ε. The stronger guarantee need not lead to a better result on every table.

[Implementation](repair.py) uses the corrected table only to select a policy. It evaluates the policy on the original table, reporting an additional lower bound from a mixture of two original scenarios. [Tests](test_repair.py) compare against full scenario games for 160 small tables, including constant and monotone cases. Run `python -B -m unittest discover -s selection_audit -q` from the repository root.

## Stress test with ranked lists

For a list generated from history i let M_i be its owner's NDCG@3 and S_i the average NDCG@3 given by all other evaluators to that same list. Define G_i = M_i−S_i. Averaging over i reproduces the original matched and swap scores. We allow the weight between M_i and G_i to vary by **source history**. This is a sensitivity analysis of evaluation objectives. That weight has no interpretation as an individual recipient's utility.

Ten common items were ranked by interaction plus α times the item intercept for α = 0, 0.1, …, 2. Gains were raw ratings plus ten, normalized by the individual's ideal discounted gain. The first three positions receive weights 1/log₂(rank+1). Tied rankings average their position discounts. If the item intercept order agrees with the order of the other evaluators' mean normalized gains, every crossing moves a weakly better item upward and S_i cannot decrease. The disagreement count below uses strict reversals.

|Panel|Item pairs in disagreement|Histories with nonmonotone S_i|Mean defect ε|Direct LP upper bound|One-sided policy regret|Symmetric policy regret|
|---|---:|---:|---:|---:|---:|---:|
|Jester 1|1/45|54/12,473|0.0000010453|0.0055588022|0.0055588236|0.0055588274|
|Jester 2|3/45|1,626/23,494|0.0002352924|0.0073528567|0.0073753680|0.0073574673|

All losses use the original NDCG scale and the same 21-action comparator set. On the second panel the corrected policy was within 0.000004612 of the original optimum, based on the direct LP lower bound. On the first panel the one-sided choice did slightly better. These are exploratory, within-panel computations. No transfer or continuous-parameter guarantee follows from these finite tables.
