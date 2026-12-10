# 终端、边缘设备和云服务器的解码延迟

本目录维护设备清单、估算程序、结果表和下一轮设备测试计划。分析使用 Llama、Qwen1.5 和 Qwen3 在固定 80 道 GSM8K 题上的运行记录。单卡同步解码和设备上的单次前向有实测记录；把模型分到不同机器后的吞吐是条件估计，广域网传输和排队仍按模拟协议计算。

| 想查看的内容 | 入口 |
|---|---|
| 哪台设备实际跑过哪个模型 | [设备清单](HARDWARE.zh.md) · [A800 和 RTX A6000 对照表](hardware_reference.csv) |
| 八种方法在不同设备组合上的吞吐和每题平均耗时 | [估算结果](baseline_estimates.csv) · [方法、假设和敏感性](anchored/README.zh.md) |
| 边缘设备上下一步该测什么 | [测试计划](edge_test_plan/README.zh.md) · [148 个待测点及其原始调用编号](edge_test_plan/proposed_points.csv) |
| 云端目标 GPU 的占用时间 | [计时与计费口径](cloud/README.zh.md) · [逐方法结果](cloud/cloud_gpu_time.csv) |

## 不需要原始日志的检查

在仓库根目录执行以下命令即可检查结果表；无需模型、GPU 或网络。第一项检查角色放置和计算公式。如果本地没有原始设备归档，它只跳过依赖实机样本的那一项测试。

```sh
D=benchmarks/device_latency
python3 -B "$D/anchored/test_anchored.py" -v
python3 -B "$D/view.py" | cmp - "$D/baseline_estimates.csv"
python3 -B "$D/breakeven.py" | cmp - "$D/breakeven.csv"
```

## 有原始记录时复算

原始轨迹、逐次设备计时和运行回执按仓库相对路径保存在 `experiments/edge_device_model/`；RTX A6000 的历史通信记录在 `experiments/paper_dispatch/`。这些本地归档不随 Git 分发。换机器后，要从现有实验归档恢复对应文件并保留目录结构，才能从头复算；报告中指向 `experiments/` 的链接也需要这些文件。异构吞吐估算用到的 118 份输入列在[来源与 SHA-256 清单](anchored/tables/input_sha256.json)。

```sh
D=benchmarks/device_latency
# Python 3.11+；逐字节核对吞吐表、操作数配对和边缘设备测试点
python3 -B "$D/anchored/estimate.py" --check
python3 -B "$D/anchored/exact_operands.py" --check
python3 -B "$D/edge_test_plan/select_points.py" | cmp - "$D/edge_test_plan/proposed_points.csv"
# 硬件对照还需要仓库的 Python 环境和带宽轨迹；不使用 GPU
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B "$D/references.py" | cmp - "$D/hardware_reference.csv"
python3 -B "$D/cloud/cloud_time.py"
```

## 后续文件放在哪里

估算方法、选点脚本、测试和用于比较的小型结果表在本目录维护。修改方法或结果时，将程序、说明、摘要表和相应的输入指纹一并纳入版本管理。设备新产生的完整轨迹、日志和权重不放在这里。测试计划中的 `measured_ms` 留空表示尚未测量；拿到实测值后，应另存带设备、运行配置和来源标识的结果，保留原来的计划供核对。
