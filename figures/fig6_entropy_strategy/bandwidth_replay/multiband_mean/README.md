# 跨带宽平均的策略趋势

[PNG](fig6_multiband_mean_trend.png) · [矢量 PDF](fig6_multiband_mean_trend.pdf) · [SVG](fig6_multiband_mean_trend.svg) · [均值与拟合值 CSV](fig6_multiband_mean_trend.csv) · [绘图代码](plot_trend.py)

**问题：**如果把 0.5、1、5、10、20 和 46 Mbps 六种边云带宽看得同等重要，在相同的历史上下文中，冻结主策略选出的 top-k 和停止阈值怎样随草稿熵变化？六档的权重各为 1/6，并不代表真实网络中这些带宽的出现频率。

**输入与计数。**只读[论文输入编码的冻结策略回放分箱数据](../entropy_bins.csv)；原始窗口来自 40 道 GSM8K 题，边云网络延迟固定为 20 ms。六档重复使用相同的 1,410 个窗口，不是 8,460 个不同窗口，也不是六次重新解码。[回放方法与限制](../README.md)

**读图。**黑点为每个熵区间内六档观察均值的算术平均。区间中点为横坐标；只将 5 个非空区间用于拟合。对任意横坐标 `x`，区间 `i` 的平滑权重正比于 `n_i × exp(−0.5 × ((x−x_i)/h)²)`，其中 `h = 1 nat`，`n_i` 是每档该区间的窗口数。色带是六档分别按同一方法平滑后逐点取的最小值和最大值，不是置信区间，也不是逐个动作的范围。曲线只画在 `0.5 ≤ x ≤ 7`，不估计空箱 `(8,10]`。

**数据表。**`replay_bin_mean` 行的 mean/min/max 是六档分箱均值的平均/最小/最大；`fitted_trend` 行的三列分别对应平均曲线和色带上下边界；`empty_bin` 行保持 NA。`n_distinct_windows` 按相同的历史窗口只数一次。

**敏感性核对。**只保留 5、10、20、46 Mbps 四档，前三箱的平均 top-k 变为 168.54、129.81、150.90，平均停止阈值为 0.533、0.341、0.323。top-k 在第三箱回升、高熵两个非空箱均选 `4 / 0.10` 的定性结论不变。

复跑（仓库根目录）：

```bash
.venv/bin/python -B figures/fig6_entropy_strategy/bandwidth_replay/multiband_mean/plot_trend.py
```
