# 2026-12-11 设备可访问性与模型前向计时

本次先检查可用设备，再采集小批原始计时。以下时间均为 UTC+8。采集发生在凌晨；13:03–13:05 又检查了一次主要主机的连接和占用。设备可登录不等于当时有空闲 GPU，这些读数也不构成预约。

| 设备 | 连接与占用 | 新数据及用途 |
|---|---|---|
| water4090，4 张桌面 RTX 4090 | 凌晨用当时空闲的 1 号卡完成正式选点回放。13:03 仍可登录，当时 2 号卡为 11 MiB、0% 利用率，未列出计算进程；其他卡已有计算进程。 | [Qwen3-1.7B 的 17 个点](rtx4090_qwen3_17_points.csv)，用于校准边缘设备上的前向耗时。 |
| Surface Pro 7，i5-1035G4 和集成显卡 | 凌晨和 13:03 都通过已核验的 SSH 连接登录。 | [Llama-68M 计时](surface_llama68m.csv)：CPU 上 48 个操作计时、72 次前向；集成显卡上 80 个操作计时。两种后端在同一台设备上。 |
| enine，2 张 RTX PRO 5000 Blackwell | 凌晨经既有 SSH 代理可登录，采样时两张卡利用率为 96%–99%。13:03 后重试，SSH 握手超时，随后代理报错，未再次确认可达。 | 采集进程在已有其他作业的 1 号卡上运行了 Qwen1.5 的 0.5B 和 1.8B 模型，每个模型各 48 次前向；另有一条双模型运行记录。仅供核对 token 和 KV 长度，不把这些耗时用于空闲显卡标定。 |
| 本地服务器 zkyd，Xeon Silver 4316 | 可本地运行。此次执行环境无法通过 NVIDIA 驱动使用 GPU。 | 4 线程 FP32；重建 6 个 Qwen3-1.7B 的真实输入，各预热一次、正式测三次。仅作 CPU 参考，不计入 RTX 4090 的校准。 |
| 4 张 RTX A6000 的服务器 | 凌晨和 13:03 均能登录；两次检查时每张卡都有计算进程，13:03 利用率为 95%–97%。 | 未启动采集。 |
| NVIDIA Jetson AGX Orin Developer Kit | 14:05 经 Surface Pro 7 的 tailnet 登录；16:37 在原有 MAXN 模式下完成测试。 | Llama-68M 在 64、160、320 token 窗口上共 75 个测试条件，750 次正式计时（660 次校准、90 次留出）。[逐次 trace 与核对说明](../../../../experiments/edge_device_model/live_collection_20261211/orin_surface_1405/STATUS.zh.md) |
| RTX 4060 Laptop | 已核对 Windows 笔记本的 GPU UUID。[20:57 查询](../../../../experiments/edge_device_model/live_collection_20261211/laptop4060_continue_2057/original-reply.json)有 6,112 MiB 空闲，[22:05 查询](../../../../experiments/edge_device_model/live_collection_20261211/laptop4060_retest_2203/result.json)为 6,122 MiB。[22:29 的共享桌面检查](../../../../experiments/edge_device_model/live_collection_20261211/laptop4060_shared_2224/verified-outcome.json)为 **6,723 MiB 空闲、55 °C**，高过 6,144 MiB 启动阈值；但指定的本机模型权重及 Python 解释器均不在原路径。 | 长前缀新计时 **0**；最后一次未启动的原因不是桌面占用或已知显存不足。已确认有[匹配的 Linux 参考源](../../../../experiments/edge_device_model/live_collection_20261211/laptop4060_recovery_source/donor.json)，未传入笔记本。显存采样不是分配成功证明。 |
| 历史 A800 实例 | 原有 SSH 入口拒绝连接。 | 该入口未得到新计时，不能据此断定设备关机；不要将这一历史状态套用到下一行。 |
| 本次新租 A800-SXM4-80GB（单张物理卡） | 22:24 起，在已授权的 11 小时内运行，卡 UUID 与历史实例不同。 | [逐格核验简报](../../../../experiments/edge_device_model/a800_lease_20261211/rollup/BRIEF.zh.md)区分正式 N80、仅小样和完整对照；[租用记录](../../../../experiments/edge_device_model/a800_lease_20261211/LEASE.zh.md)列出修正与排除项。真实单卡解码与计入模拟 WAN/排队的吞吐分开，不能当作多机实测，也不并入下方端侧逐次前向。 |

**4060 的设备外准备，不计 GPU 结果：** [两次 Linux CPU 长前缀实跑](../../../../experiments/edge_device_model/live_collection_20261211/laptop4060_shared_pilot/README.zh.md)均从空 KV 恢复 521 个真实 token，并在同一请求返回 6 个提议 token，最终逻辑 KV 长度 535。它们验证模型、输入和停止决策，不验证 4060 显存或速度。[Windows 共享桌面检查设计](../../../../experiments/edge_device_model/live_collection_20261211/laptop4060_shared_preflight/README.zh.md)通过 38 项离线测试，尚未在 Windows 运行；历史的 33 个 `C+G` 进程既不证明有外部计算，也不证明可以启动。

[后续 Linux CPU 三个真实提议块](../../../../experiments/edge_device_model/live_collection_20261211/laptop4060_cpu_semantics/README.zh.md)各自从空 KV 恢复 521、426、491 个前缀 token，实际返回 6、4、3 个。对照现有 Orin 正式记录只核对 token、累计停止规则和输入，每模式 30 条均为原 129 条的子集；没有新增笔记本或 Orin 计时。52/213 在本次 CPU 第四步的累计拒绝分数是 0.5084，接近 0.5 阈值；将来在笔记本若发生不同停止，应留存实测并单列，不强制源 token 或使用 Orin 值代填。

[共享试载的进程监护实验](../../../../experiments/edge_device_model/live_collection_20261211/laptop4060_guard_lifecycle/README.zh.md)在真实 Linux 子进程上检查五个阶段，并实际让监护进程中途退出、停顿或发送过期消息。工作进程未越过失效的阶段；这些是 CPU 进程生命周期的证据，**不是 Windows Job Object、WDDM 连续监测、显存或任何 4060 forward 的实测**。

[按设备区分的证据表（JSON）](edge-evidence-20261211.json)及其[本地复核脚本](edge_evidence.py)固定这几个历史采集窗口：4090 有 30 次检查 × 4 卡的占用观察，不是 120 条推理样本；4060 的具名路径检查未启动长前缀；Orin 每模式的 129 次正式重复中只有 30 次是完整提议块，不能把同一次的两个时钟重复计数。该表不轮询设备，不代表当前准入状态，也不与 A800 吞吐合并。

**离线交接版：** [端侧证据包](endpoint_handoff/endpoint-evidence.zip)（199,267 字节，SHA-256 `650f53f745dcac142be5bdd096bd4aebfbec832868414b6306e7c6d0f85167bd`）及[独立复核说明](endpoint_handoff/README.zh.md)。只含 Orin 的 258 条正式行、原计时 CSV 和两个 RTX 未启动窗口的最小证据，不含提示正文或 token ID。包不改变任何设备的当前准入状态。

## RTX 4090 追加采集：30 个计划点（13:21–13:23）

在同一张 RTX 4090（water4090 的 1 号卡）上，复测凌晨的 17 个点，并补齐 13 个低频验证点，覆盖计划中 Qwen3-1.7B 使用 CEE 的全部 30 个点，不是所有模型的 148 个点。两轮分别启动新进程；每轮开始时显卡为 11 MiB、0% 利用率，无计算进程。每点每轮预热 5 次，再分别测 20 次同步墙钟和 20 次 CUDA event，共 **2,400 次新的前向计时**。每个验证点都核对了图中实际输入、回放的图宽和有效 KV 的终点，且两轮末个有效位置的 argmax 相同。测试使用校准题，不涉及留出题。

[30 个点的两轮均值与中位数](rtx4090_qwen3_30_points.csv) · [第一轮原始记录](../../../../experiments/edge_device_model/live_collection_20261211/water4090_30_1319/run1.jsonl) · [第二轮原始记录](../../../../experiments/edge_device_model/live_collection_20261211/water4090_30_1319/run2.jsonl) · [原始文件校验值](../../../../experiments/edge_device_model/live_collection_20261211/water4090_30_1319/outputs.sha256)。新增点的同步墙钟中位数：图宽 8 为 8.48–8.90 ms，图宽 16 为 8.62–8.64 ms，图宽 24 为 8.30–8.41 ms。各组使用不同真实前缀；不能单凭这些范围断定图越宽越快。

**另一个模型的晚间结果：** Qwen1.5-1.8B-Chat 在 19:31–20:31 的一小时窗口中，30 次准入检查每次都发现四张 4090 各有计算进程，未启动 CEE、Static 或独立题连续段，新增计时为 **0**。[准入原始日志](../../../../experiments/edge_device_model/live_collection_20261211/water4090_round3_dispatch/admission.jsonl) · [连续段未启动的回执](../../../../experiments/edge_device_model/live_collection_20261211/water4090_round3_dispatch/segment_follow.jsonl)。不能将上方 Qwen3 的 2,400 次计时计入 Qwen1.5。

## Orin 追加采集：Qwen3-0.6B 真实端侧起草（19:24）

在 Jetson AGX Orin 上复现了 3 个源请求的 15 个端侧检查点，15/15 的 token 结果与源记录一致。启用 CUDA Graph 的运行取得 129 次正式计时，另有 39 次预热。正式样本中有 220 次实际图回放；9 次预填充使用静态 KV 缓存但不走图。按检查点分别取同步墙钟中位数，三个请求的长前缀单步解码为 15.87–16.01 ms；3、4、6 个候选 token 的完整端侧起草块分别为 50.55、66.58、99.87 ms（每块 10 次计时）。这些是不同源前缀的实际起草耗时，不是单位 token 的分摊，也不是端–边–云吞吐。

同板同输入的 eager + 动态 KV 缓存对照另有 129 次正式计时；3、4、6 token 起草块的同步墙钟中位数分别为 241.35、323.30、480.21 ms，是图回放 + 静态 KV 配置的 4.77–4.86 倍。两种运行同时改变了图与缓存实现，不能把加速全部归因于 CUDA Graph。两边各有 15/15 检查点的 token 结果匹配源轨迹，但两种模式的原始 logits 不逐比特相等。

[Graph 逐次记录](../../../../experiments/edge_device_model/live_collection_20261211/orin_qwen3_repair_1856/collected/v2/graph/result.jsonl) · [Eager 逐次记录](../../../../experiments/edge_device_model/live_collection_20261211/orin_qwen3_repair_1856/collected/v2/eager/result.jsonl) · [配对报告与独立核验](../../../../experiments/edge_device_model/live_collection_20261211/orin_qwen3_repair_1856/REPORT.md)。另可直接读取[258 条正式重复的 CSV](orin_qwen3_06b_measured_reps.csv)，含原始 JSONL 行号与 SHA-256、有效与源图宽、KV 端点、同步墙钟与 CUDA 流微秒数；两个时钟来自同一个重复，不作两份样本，每种配置的 39 次预热均已排除。[重建脚本](../../../../experiments/edge_device_model/live_collection_20261211/orin_qwen3_repair_1856/export_samples.py)先独立核验两份原始记录，再复算 15 个检查点的两个时钟中位数。

## 凌晨 17 点的计时口径

从之前选定的 64 道校准题中，按请求编号与操作编号，从原始轨迹重建 17 个操作的前缀、实际 token 和填充 token。17 个点各测三轮，每轮分别获得 10 次同步墙钟和 10 次 CUDA event 计时，共 **1,020 条计时样本**。条件为 BF16、SDPA、batch=1、保留隐藏状态、KV 容量 768。捕获的图宽为 1、4、8、16、24、32、40；预填充使用静态缓存，但不回放 CUDA 图。对于实际 2 个 token、图宽 4 的验证调用，核对了 4 个物理输入，并确认有效 KV 只增加 2。前缀重建和图捕获都不计入单次前向耗时。

取每个点每轮的**同步墙钟中位数**，5 个单步点（前缀 311–542 token）在三轮中的范围是 **7.19–7.53 ms**；9 个验证点（实际宽度 2、3、4；图宽 4）的范围是 **8.35–8.88 ms**。3 个预填充点是 311、344、418 token；418 token 的三轮墙钟中位数分别为 **35.33、43.16、36.11 ms**，保留全部读数。这是对真实输入的独立回放，不含连续请求的接受、回滚、通信或排队。未改变既有基线估算，也未用校准题评估留出误差。

## 原始记录

- [RTX 4090 的逐次计时及环境说明](../../../../experiments/edge_device_model/live_collection_20261211/water4090_17/meta/REPORT.md)。早期 64/128 token 试跑以及只测 5 个点的原型不计入上述 1,020 条；原型在填充输入上按图宽而非有效 token 数推进了 KV。
- [Surface 的逐次前向记录](../../../../experiments/edge_device_model/live_collection_20261211/surface/forward_trace.csv)与[设备和供电说明](../../../../experiments/edge_device_model/live_collection_20261211/surface/REPORT.zh.md)。
- [enine 的 0.5B 轨迹](../../../../experiments/edge_device_model/live_collection_20261211/enine/trace_qwen15-0.5b.json)和[1.8B 轨迹](../../../../experiments/edge_device_model/live_collection_20261211/enine/trace_qwen15-1.8b.json)。每个模型的两条提示分别有 75 和 37 个 token，记录了预填充和随后单步解码的 KV 长度。此处没有运行完整的 CEE。
- [本地 Xeon 的逐次计时](../../../../experiments/edge_device_model/live_collection_20261211/zkyd_cpu_r1/forward.jsonl)、[运行清单](../../../../experiments/edge_device_model/live_collection_20261211/zkyd_cpu_r1/manifest.json)和[CPU 回放脚本](../../edge_test_plan/replay_cpu_sample.py)。
- [原始文件路径、大小与 SHA-256](raw_sha256.csv)。摘要表放在项目目录中；上述原始记录保存在本地实验归档，不随 Git 分发。
