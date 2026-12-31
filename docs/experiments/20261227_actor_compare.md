# 第二、三轮网络，哪些改动值得保留？

**2026-12-27 至 28 · 已完成**　Classic6 约 5 h，Legacy v3 在这批旧配方模型中领先。Astra v2 明显强于原 Legacy TF，换到 Astra v3 后优势缩小。

| 左方对右方 | 换边对数 | 左方得分率 |
|---|---:|---:|
| Legacy v2 u875 对 Legacy TF u768 | 720 | 59.17% |
| Astra v2 u1225 对 Legacy TF u768 | 720 | 64.10% |
| Claude v2 u873 对 Legacy TF u768 | 720 | 49.24% |
| Gemini v2 u775 对 Legacy TF u768 | 720 | 25.49% |
| Legacy v3 u1084 对 Legacy v2 u875 | 720 | 66.11% |
| Legacy v3 u1084 对 Astra v2 u1225 | 360 | 66.94% |
| Astra v3 u1208 对 Astra v2 u1225 | 720 | 41.60% |

**决定**　留下 Legacy v3 u1084 作后续[六组对照](20261230_memento_v3.md)的历史锚点。Astra v2 另看[长训结果](20261229_astra_v2_long.md)。

**复查**　种子 642，5090 与 5080 分网络折算，各用最接近目标的已发布快照（4.93–5.02 h）。这里使用 12 月 29 日复核后的 `data/experiments/20261229_astra_v2_long/results/{timeline,direct}.csv`，沿用各模型训练时的公开输入与点击规则。不能把差距全部归因于主干。[网络索引](../networks/README.md) · [实验索引](README.md)
