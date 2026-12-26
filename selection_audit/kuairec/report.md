# KuaiRec 跨平台确认记录

## 2026-12-26 · 初始方案

拟检验在验证集上选出交换差较大的历史权重，是否在独立用户上损失原配准确率，以及平衡准确率能否解释这种选择。仅使用观看反馈代理。主指标、敏感性和阈值见 [protocol.md](protocol.md)。当前阶段以 [data_audit.json](data_audit.json) 的 status 及末尾追加记录为准。

作者 Gao 等，KuaiRec: A Fully-observed Dataset and Insights for Evaluating Recommender Systems，CIKM 2022。[论文](https://doi.org/10.1145/3511808.3557220) · [官方说明](https://kuairec.com/) · [数据记录](https://zenodo.org/records/18164998)。原件和任何用户级数据均留本地，不随仓库分发。官网密度仅是全时期的覆盖率，严格时间切分后须重新核查。

## 首次失败与处理

Zenodo 的初次请求超时，直接请求记录及下载端点的升级重试也遭遇 DNS 错误。未据此写入真实指标。允许将有版本与来源记录的同表 Parquet 转换至本地 CSV，须核字段、行列、时间和内容校验值。此项只改变数据载体，未见测试标签。运行 smoke 的所有合成输出都在临时目录中，与正式结果隔离。

## 运行顺序

使用 Python 3、NumPy、pandas。数据放在本目录下忽略的 private/small_matrix.csv，先记录来源和许可，确认与本版一致。若使用镜像，核实版本和校验值后在审计中记录发布者及处理步骤。在本目录运行下列命令。原始运行完成后须在独立干净目录复现，不能覆盖原有锁。

    python -B -X utf8 reproduce.py smoke
    python -B -X utf8 reproduce.py audit
    python -B -X utf8 reproduce.py develop
    python -B -X utf8 reproduce.py confirm

最后一步只允许在开发锁生成后执行一次。若已经存在 private/test.started，保留失败现场，不得删除后重试。results.csv 在尚无真实结果时只含列名。avg 为跨种子平均，lo 和 hi 为用户权重自助区间端点。程序输出同一单位上的配对差与校正区间至 development.json 和 confirmation.json。

## 时间与投稿

20–30 小时可作为小矩阵可行性预算。先用 4–6 小时核数据和时间交集，8–12 小时模型与防泄漏复核，4–6 小时验证及统计，4–6 小时失败复盘或确认，总计 20–30 小时。1 月中旬按 E3 再决定是否扩展。2 月成稿，3 月上旬发起人类审阅，3 月下旬定稿。按[官方征稿页](https://recsys.acm.org/recsys27/call/)另设 4 月 1 日摘要节点与 4 月 8 日全文节点。独立且无法到场时先规划期刊，会议按写作里程碑处理。未投稿。


## validation · 282 users

|选择范围|M 选择|G 选择|BA 选择|ΔM|ΔG|ΔG 匹配|
|---|---|---|---|---:|---:|---:|
|item-bias|item-bias 0.0|item-bias 0.0|item-bias 0.0|0.000000|0.000000|0.000000|
|MF|MF 0.0|MF 2.0|MF 2.0|0.010482|-0.012128|-0.011741|
|ELM|ELM 0.0|ELM 0.0|ELM 0.0|0.000000|0.000000|0.000000|
|global|item-bias 0.0|MF 2.0|MF 2.0|0.010482|-0.012128|-0.011741|

差值按 M 选择减 G 选择。完整配对区间和 BA 对照见对应 JSON。
