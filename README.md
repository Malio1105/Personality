# Personality · 如何衡量个性化排序中用户历史的价值

[费用变化后需要保留哪些比较](selection_audit/FEE_CERTIFICATES.md) · [有理数检验程序](selection_audit/fee_identification.py) · [舍入误差的影响](selection_audit/rounding.py)

[部分比较下的随机决策风险](selection_audit/PARTIAL.md) · [完整比较与可识别性](selection_audit/IDENTIFICATION.md) · [情景压缩保证](selection_audit/MULTIPLE.md)

## 近期进展 · 交换历史能帮我们选对模型吗？

**换掉用户历史后，模型掉分更多，是否说明它预测得更准？** 在 Jester 第二分片的 23,494 名合格用户中，两种选模标准给出了相反的答案。按交换差选出的模型 A 在这项指标上领先 2.077 个百分点，按原配准确率选出的模型 B 预测更准，领先 1.735 个百分点。只看每对候选中偏好较少人选择的那一项时，A 又占优。

[Jester 固定策略迁移与 CPU 复现](selection_audit/) · [重训与统计代码](selection_audit/replay.py)

|研究问题|主要发现|复现入口|
|---|---|---|
|[只知道行动两两比较，能确定混合策略的风险吗？](selection_audit/IDENTIFICATION.md)|两张显式成本表同时给出所有策略的风险上下界。最优值区间很窄时，特定策略的风险区间仍可能很宽。|[识别区间](selection_audit/completion.py)|
|[保留所有两两差值足够吗？](selection_audit/MULTIPLE.md)|两情景时足够。保留 k≥3 个情景时，即使两两最大差都没变，所选混合策略的完整风险也可能达到报告值的 k−1 倍。|[两阶段 LP](selection_audit/multiple.py)|
|[改变各模型的部署成本后，只保留两个情景会漏报多少风险？](selection_audit/COMPRESSION.md)|最坏低估量恰好等于漏掉的最大两两效用差。给出取得该值的成本和代表情景选择算法。|[求解与证书](selection_audit/compression.py)|
|[不知道该给两种偏好方向多少权重，怎么选模型？](selection_audit/THEORY.md)|在单调差条件下，只需两个情景即可求最优值，最多混合两个动作。|[求解器](selection_audit/regret.py)|
|[最优值能否推广到实际选模？](selection_audit/ENVELOPE.md)|放宽效用增量限制后仍有理论保证。内部选模后，随机策略未稳定胜过确定性策略。|[风险核验](selection_audit/envelope.py)|
|[换人时排除自己有什么影响？](selection_audit/EXCLUSION.md)|对偶数人和给定的设计类别，零缺陷修正具有唯一性。|[线性规划](selection_audit/exclusion.py)|
|[列表排序不满足单调条件怎么办？](selection_audit/REPAIR.md)|按每份历史的最大回撤做有界修正，回到原始效用表核算风险。|[修正程序](selection_audit/repair.py)|

以上为进行中的研究，理论优先权尚待核实。固定策略的迁移检验、事后方法分析与下方合成商品实验分别解释。用 NumPy、SciPy 在仓库根目录运行 `python -B -m unittest discover -s selection_audit -q` 即可复核合成测试。

## 早期研究 · 商品重排中，历史记录能帮我们选对商品吗？

**一项关于个性化搜索与重复候选的离线实验** · APeB 合成代理任务 · 本机 CPU · 阶段研究归档

[研究过程](docs/研究过程.md) · [方法与复现](docs/方法与复现.md) · [26 篇文献](docs/参考文献.md) · [新三桶复验](docs/同查询复验.md) · [结果数据](evidence/)

当用户搜索“适合通勤的背包”时，历史记录也许能说明他喜欢背包。但如果候选全是背包，这些记录还足以区分他最终会选哪一款吗？本项目比较同一批商品在**看历史**和**不看历史**时的排序，并检查重复展示商品会不会改变我们对历史价值的判断。

**历史能帮助辨认哪一组商品属于当前记录，但能否选对其中某件商品仍不确定。** 我们分两阶段检验了这两种能力。第二阶段在取新样本之前固定了检验规则，沿用同一个合成基准。

## 相同查询下交换历史

在新三桶中找到 76 组相同查询，共 183 条不同历史。用每件商品与历史标题的最大余弦作为匹配分数，比较原配和同查询内的错配。每组等权。

|事前检验的量|探索 33 组|复验 76 组，估计与 95% 区间|判断|
|---|---:|---:|---|
|整组商品平均分差|+0.02769|+0.02751 [+0.01868, +0.03689]|正方向复现|
|标注商品相对其他商品的分数间隔差|−0.02359|+0.01734 [−0.00016, +0.03623]|负方向未复现|

去掉标注商品后，原配历史与其余商品仍更接近。在全部 **1,360 条**隔离合格的新记录上，完整历史模型命中 257 条，无历史模型命中 249 条，净差 **+0.59 个百分点**，95% 区间 [−0.82, +2.01]。两个模型的差距尚不能支持稳定增益。最后四桶保持封存。

[复验流程与限制](docs/同查询复验.md) · [事前协议](reports/29-模型冻结与同查询独立复验协议.md) · [完整结果](reports/31-新桶结果与表面重合排查.md) · [统计 JSON](evidence/replication.json)

> **Replication.** Among 76 groups with identical normalized queries, correctly paired histories scored higher against the entire candidate pool. The previously observed negative target-margin contrast changed sign and failed to replicate. On 1,360 eligible lists, the full-history ranker gained 0.59 percentage points in Hit@1 (95% interval −0.82 to +2.01).

## 第一阶段 · 重复展示会改变对历史收益的估计吗？

在最初 534 条验证记录中，使用历史后，原来排错的有 15 条被纠正，原来排对的有 20 条变错。加展示前缀的副本能让无历史模型约 15% 的榜首发生变化，两个模型之间的命中率差却只移动了 **+0.27 个百分点**。此阶段用查询选择三条历史，与后续完整历史模型分开报告。

> **English abstract.** We compare listwise rankers with and without history on a held-out portion of the public APeB synthetic benchmark. History changed Hit@1 by −0.94 percentage points across 534 lists. On 511 duplicate-free lists, adding a context-only title variant shifted that gap by +0.27 points (95% cluster bootstrap interval −0.47 to +1.04). Frequent top-rank changes alone provide little evidence of a change in personalization benefit.

## 如何区分换榜和个性化收益

假设原列表有 A、B、C 三款背包。给 B 加一行带 `Product: ` 前缀的标题，允许模型重新计算商品之间的相似度，**仍只准 A、B、C 参与排名**。这样就能排除副本直接占据第一名的影响。这是说明实验操作的虚构示例。

- **换榜率**回答第一名有没有变。即使 A、B 都选错，从 A 换成 B 也算一次。
- **历史净差**等于 HIST 的 Hit@1 减去 SET 的 Hit@1。两者都改选正确商品时，净差可以保持不变。
- **主终点**比较加前缀前后的历史净差。同一列表内轮流复制每件商品，再让每条列表具有相同权重。

![开发、验证及主终点的点估计和 95% 区间，三条区间都跨过零](docs/effects.svg)

## 两个分母，各回答一个问题

### 1 · 在 534 条合格列表上，历史让多少第一名变对了？

从公开版本按文件顺序取前 3 桶 274 条开发和训练，再从后 4 桶 578 条中排除与训练相连的 44 条。验证集来自同一基准，由本项目划分。Hit@k 指唯一标注商品位于前 k 名的比例，MRR 是其排名倒数的均值。

|模型|能看到什么|第一名命中|Hit@1|Hit@3|MRR|
|---|---|---:|---:|---:|---:|
|Q|查询与单个标题|112|20.97%|49.63%|0.4077|
|SET|Q 加候选间相似度|109|20.41%|51.12%|0.4086|
|HIST|SET 加查询选出的三条历史|104|19.48%|50.56%|0.4034|
|USET|SET 以规范化标题去重后计算集合特征|109|20.41%|50.94%|0.4066|
|UHIST|采用同一去重规则的 HIST|108|20.22%|50.75%|0.4066|

HIST 相对 SET 的第一名命中率差为 **−0.94 个百分点**，95% 区间 [−3.11, +1.15]。开发集五折曾多命中 2 条，这个方向没有在新分桶中保持。各模型独立拟合，差值反映整套预测方法的差异。[完整评分](evidence/scores.json) · [分组审计](reports/15-冻结模型与分组审计.md)

### 2 · 在 511 条原本无同名候选的列表上，副本会改变这个差距吗？

排除 23 条已有重名的列表。每种复制都遍历 7,571 个原商品，统计单位仍是列表。主条件为加前缀，精确复制是辅助对照。

|上下文变化|SET 换榜|HIST 换榜|USET 换榜|UHIST 换榜|历史净差发生变化|
|---|---:|---:|---:|---:|---:|
|完整复制标题|18.05%|14.74%|0.00%|0.00%|3.83%|
|只加展示前缀|15.26%|12.39%|18.65%|15.67%|3.55%|

加前缀后，历史净差从 −1.37 移到 −1.10 个百分点。**偏移 +0.27，95% 区间 [−0.47, +1.04] 个百分点。** 四桶方向一致，幅度小于事前约定的 1 点，区间包含零且上界超过 1 点，既未达到继续验证的门槛，也未证明偏移足够小。[预设判决](reports/16-新分桶验证与判决.md)

## 进一步追问

|事后问题|观察|证据|
|---|---|---|
|两种模型为何常换榜却差距很小？|两者同时换榜的 8.60% 情形里，都改选了被复制的原商品。净差改善 1.91%，恶化 1.64%。|[配对分解](reports/18-净效应抵消与独立复核.md)|
|哪种集合特征最敏感？|无历史模型只用均值时换榜 2.49%，只用最大相似度时为 15.40%。|[八组对照](reports/20-跨聚合器结果与复现.md)|
|换成另一条记录的历史会怎样？|同桶异组错配使 28.34% 的第一名改变。原配 19.48%，错配平均 20.22%。|[历史错配](reports/22-错配扩展验证.md)|
|历史究竟包含哪种信息？|相对相似查询的错配历史，原配全部历史对整组商品的平均相似度高 0.0328。标注商品对其他商品的两两胜率仅高 0.54 个百分点，区间跨零。|[信号诊断](reports/24-历史可分性与阶段结论.md)|

这些诊断重复使用第一阶段验证集。它们能帮助理解结果，不能充当新的独立验证。第一阶段未用的七桶中，第二阶段按顺序取三桶复验，剩余四桶未读取。没有真人行为干预、线上收益评估或跨基准结论。

## 复现

**只看结论**时，克隆后在仓库根目录执行下列命令。仅使用 Python 标准库，离线核对已发布的计数、主终点及分解关系。

```powershell
python -B -X utf8 reproduce.py check
```

**从头重跑**时，在新副本中执行以下 PowerShell 命令。实测 Python 3.12.8、x86-64 CPU，使用 AVX2 量化模型。先阅读上游数据条款。安装和获取输入需要联网，训练与测试在本机运行。

```powershell
git clone https://github.com/Malio1105/Personality.git
Set-Location -LiteralPath 'Personality'
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -X utf8 reproduce.py fetch
.\.venv\Scripts\python.exe -B -X utf8 reproduce.py run
.\.venv\Scripts\python.exe -B -X utf8 compare.py
.\.venv\Scripts\python.exe -B -X utf8 replication.py fetch
.\.venv\Scripts\python.exe -B -X utf8 replication.py run
```

第一阶段拒绝覆盖 `results/`，第二阶段复用第一阶段输出并拒绝覆盖 `results/r5/`。有完整结果时可分别执行 `python -B -X utf8 reproduce.py test` 和 `python -B -X utf8 replication.py test`。详见[第一阶段复现](docs/方法与复现.md)及[第二阶段复现](docs/同查询复验.md)。

## 材料与使用边界

- [APeB 论文](https://aclanthology.org/2026.findings-emnlp.315/)与[公开数据版本](https://huggingface.co/datasets/VOXXXX1874/APeB/tree/789b17509b99995a52a02b79e89411b4808aef91)的规模有差异。这里使用 APeB Benchmark Authors 发布的合成代理任务，按数据卡 CC BY-NC-ND 4.0 用于本地非商业研究。上游代码的 MIT 许可不代替数据许可。
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) 使用冻结的量化 ONNX 版本及分词器，按上游 Apache-2.0 条款使用。训练只更新轻量排序器参数。
- 仓库保留实验脚本、统计汇总、协议与来源指纹。原始样本、生成的逐例结果、盲审文本、模型文件及论文 PDF 均不随库分发。AI 参与实验设计、编程和探索性盲审，盲审结论未用于训练。此处归档的是研究过程与阶段结论。
