# 终端、边缘设备和云服务器的解码延迟

默认分析为 **Jetson AGX Orin（Little）→ RTX 4090（Middle）→ A800（Target）**，固定原生 WAN 20 Mbps。只有 CEE-SD 使用中模型；DSD、DSSD、TK-SLT、CUHLM 只使用端和云。九条 DSSD 全部来自重新用 Little 起草的运行。单卡同步时间和设备前向有实测记录，**下表是固定路径的条件估计，不是三机实测**。旧 GSM8K 八方法表、云端诊断和测点计划保留作历史记录，旧 DSSD 不作对照。

这里的 9 条 CEE-SD 记录使用历史策略输入缩放 `linear/linear`。当前 `main20` 使用 `log/centi`，配置 ID 也随之改变。下表不能代替新策略的实测结果，更新这 9 条记录需重新解码。

## main20：每秒输出 token 与三维 Pareto 前沿

每个模型族和任务内，最大化协议吞吐，最小化 WAN 字节和估算线性 GFLOP（均按输出 token 归一）。**粗体为非支配方法**，并非都是速度冠军。MT-Bench 为 noeval，两轮；每项 80 题。

| 模型族 | 任务 | CEE-SD | DSD | DSSD | TK-SLT | CUHLM |
|---|---|---:|---:|---:|---:|---:|
| Llama | MT-Bench | **32.73** | 10.92 | 18.97 | 20.70 | **8.03** |
| Llama | HumanEval | **41.09** | 8.77 | 13.51 | 14.91 | **7.64** |
| Llama | GSM8K | **28.06** | 9.35 | 14.62 | 16.00 | **7.86** |
| Qwen3 | MT-Bench | **17.87** | 4.37 | 9.36 | 12.57 | **9.30** |
| Qwen3 | HumanEval | **21.34** | 4.86 | 11.09 | 14.76 | **10.41** |
| Qwen3 | GSM8K | **24.70** | 5.29 | 12.98 | **16.85** | **12.05** |

Qwen1.5 缺 Orin 0.5B 标定，15 项只列 A800 对照、字节与估算工作量，异构速度与前沿留空。共 [45 条原生输入](anchored/main20_inputs.csv)，4,800 次有效生成，602,109 个输出 token；有条件估算 30 项，其中 20 项跨任务借用 GSM8K 热态前向形状。MT 第二轮输入随各自第一轮回答而变。结果不说明答案质量。

**结论边界。** CEE-SD 在这六组中心估算中吞吐最高，但 CUHLM 每 token 的 WAN 字节和线性工作量均更低。Qwen3/GSM8K 上，CEE-SD 相比 TK-SLT 快约 46.6%，工作量却高 21.3%。缺测宽度改按串行单步计费后，Qwen3/MT 的 CEE-SD 与 TK-SLT 仅为 12.59 对 12.55 tok/s（+0.29%），不能推断实机稳定领先。TK-SLT/CUHLM 为 `paper_rt`，其余为 `honest`；保留原有协议差异。DSSD 与其余方法来自不同物理 A800。

## 结果与证据

| 想查看的内容 | 入口 |
|---|---|
| 2026-12-11 哪些设备可访问、新采到了哪些前向计时 | [设备状态和实测结果](collections/2026-12-11/README.md) · [RTX 4090 的 17 个测试点](collections/2026-12-11/rtx4090_qwen3_17_points.csv) |
| 哪台设备实际跑过哪个模型 | [设备清单](HARDWARE.zh.md) · [A800 和 RTX A6000 对照表](hardware_reference.csv) |
| 当前五法的异构吞吐、单卡参考和三维前沿 | [中文汇总](baseline_estimates.csv) · [方法、假设和敏感性](anchored/README.zh.md) |
| CEE-SD 成对比较与补充分析 | [对比](main20/pairs.csv) · [盈亏平衡点](breakeven.csv) · [完整数值](main20/estimates.csv) · [角色定价](main20/roles.csv) |
| 边缘设备上下一步该测什么 | [测试计划](edge_test_plan/README.zh.md) · [148 个待测点及其原始调用编号](edge_test_plan/proposed_points.csv) |
| 云端目标 GPU 的占用时间 | [计时与计费口径](cloud/README.zh.md) · [逐方法结果](cloud/cloud_gpu_time.csv) |

## 不需要原始日志的检查

在仓库根目录执行以下命令即可检查角色放置、计数、前沿和便携结果表；无需模型、GPU 或网络。缺少原始设备归档时，跳过依赖它的测试。建议使用 Python 3.12。

```sh
D=benchmarks/device_latency
python3 -B -m unittest discover -s "$D/anchored" -v
python3 -B "$D/view.py" | cmp - "$D/baseline_estimates.csv"
python3 -B "$D/breakeven.py" | cmp - "$D/breakeven.csv"
```

## 有原始记录时复算

原始轨迹、逐次设备计时和运行回执按仓库相对路径保存在 `experiments/edge_device_model/`；RTX A6000 的历史通信记录在 `experiments/paper_dispatch/`。这些本地归档不随 Git 分发。换机器后，须恢复对应文件及目录结构才能从头复算。当前 [52 个输入指纹](main20/input_sha256.json) 覆盖 40 份 GSM8K 计算/形状参考、11 份设备原始标定和 [45 条单卡汇总](anchored/main20_inputs.csv)。后者另由 [证据校验器](anchored/main20_source.py) 校验原始归档和回执。历史八方法的 [118 份指纹](anchored/tables/input_sha256.json) 只用于旧表复核与共有输入的哈希比对。

```sh
D=benchmarks/device_latency
# Python 3.12；当前主分析，离线，逐字节核对
python3 -B "$D/anchored/main20_source.py" --check
python3 -B "$D/anchored/estimate.py" --check
# 如需另存，可用 --out 加一个尚不存在的新目录代替 --check

# 以下仅复算旧 GSM8K 八方法、旧操作数配对、测点与同卡历史表
python3 -B "$D/anchored/estimate.py" --legacy --check
python3 -B "$D/anchored/exact_operands.py" --check
python3 -B "$D/edge_test_plan/select_points.py" | cmp - "$D/edge_test_plan/proposed_points.csv"
# 硬件对照还需要仓库的 Python 环境和带宽轨迹；不使用 GPU
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B "$D/references.py" | cmp - "$D/hardware_reference.csv"
python3 -B "$D/cloud/cloud_time.py"
```

## 后续文件放在哪里

估算方法、选点脚本、测试和用于比较的小型结果表在本目录维护。修改方法或结果时，将程序、说明、摘要表和相应的输入指纹一并纳入版本管理。设备新产生的完整轨迹、日志和权重不放在这里。测试计划中的 `measured_ms` 留空表示尚未测量；拿到实测值后，应另存带设备、运行配置和来源标识的结果，保留原来的计划供核对。
