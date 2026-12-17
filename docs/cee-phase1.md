# WAN20 首轮实验运行说明：窗口和换路成本

[首轮结果与配对比较](<cee-phase1-wan20.md>)记录了两项对照：把两条短路径的候选窗口从 5 放大到 11，以及首轮用短路径、随后切回三级。[实验入口](<../tools/cee_phase1.py>)只使用预先写好的计划，不训练 ARP、DRA 或路由器，不改默认解码。新旧实验不能跨计费口径直接相减。

## 启动

从仓库根目录执行。需要本地 Qwen1.5-Chat 0.5B、1.8B、7B 的模型、配置和分词器，GSM8K 的两份 Arrow 数据及 [WAN20 轨迹](<../data/sigcomm-5gmemu-5g-mmWave-uplink-data/throughput/static/5g/away_p1.list>)。若更换机器，需同步当前工作树中的实验脚本；不能只拉取旧提交。将 `DATA` 指向同时含 `gsm8k-train.arrow` 和 `gsm8k-test.arrow` 的目录。以下路径是该工作区已核对的缓存。两条启动命令在同一 shell 中依次使用。

先做 CPU 预检，默认只读权重分片的文件头，不加载三模型，不分配 GPU，也不写评测结果。读取本地 Arrow 时不下载数据或改写共享缓存。

```bash
set -eu
export MODEL_SERIES_NAME=qwen15 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset ARP_FIT_TRACE ARP_CALIB_TRACE ARP_CALIB_MAP RL_ACTION_TRACE RL_REWARD_TRACE COMM_TRACE
DATA=experiments/exp/arp_seeta_logcenti_20261213/cache/datasets/gsm8k/main/0.0.0/cc7b047b6e5bb11b4f1af84efc572db110a51b3c
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m tools.cee_phase1 --data "$DATA"
```

预期末行是 `Offline checks OK: 433 prompts, longest 450, cap 608`。本地准备时另对六个权重分片做了完整 SHA-256 核对，均与[上次实验清单](<cee-routes-wan20.json#L1407-L1412>)一致。433 条包含 1 条预热、400 条训练集提示和 32 条测试提示。训练集在这里只用于校验题单及选择最长输入做压力检查，不训练模型。预检通过不代表 GPU 一定能装下三模型。

**获得授权并确认所选的 BF16 显卡空闲后再运行以下命令。** 用 `nvidia-smi` 确认没有其他实验，示例中的 `0` 换成实际卡号。程序只允许暴露一张卡，加载前至少需 22 GiB 空闲。2026 年 12 月 14 日在一张 48 GB RTX 4090 D 上[从启动到生成报告](<cee-phase1-wan20.json#L2843-L2855>)共用 38 分 50 秒，峰值预留显存 22,190 MiB。上一次[固定路径实验](<cee-routes-wan20.json#L1292-L1296>)在 24 GB 4090 上一度只剩 651 MiB，本轮没有验证 24 GB 是否够用。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
base=$(mktemp -d ./cee-phase1.XXXXXXXX)
.venv/bin/python -Bu -m tools.cee_phase1 --data "$DATA" --suite full --out "$base/run"
```

`--suite full` 在同一进程内先完成预热、最长提示压力检查和单题验收，通过后才运行 32 题。若只打算先检查显存和正确性，将 `full` 改成 `smoke`；之后跑完整评测须换新目录，单题验收会重做。首次打开 GPU 前不要执行这条命令。脚本不会开机、租卡、关机或写回模型权重。

## 运行和停止条件

1. **预热。** 先用独立预热题检查 Full 与项目原生静态三级解码的输出、轮数和两级接受计数。三模型共享一套固定的图配置，各自持有独立 KV。缓存容量 608，单步图加 4、8、16 三个验证档；按请求清空内容，不按窗口重建。若图对象改变、捕获数异常、缓存指针和历史长度不符，停止运行。
2. **最长输入。** 用最长提示运行三种固定路径、六个切换方向及两种 `Full → 短路径 → Full` 恢复。按原验证分块，把未保留的草稿分别替换为 0 和 1，用 Target [重新回放](<../tools/cee_route_audit.py#L23-L51>)。任一回放与原提交结果不符则停止。这些运行不入主表。
3. **单题验收。** 旧题单的首道测试题运行 9 个计划：Full 窗口 5、两条短路径窗口 11、六个方向的换路。逐条核对真实 `argmax` 和两组回放。若提前结束导致某方向没实际切换，或离线报告未通过，不能进入全量运行。
4. **正式对照。** [21 个计划](<../tools/cee_phase1_plan.py>)为 Full 窗口 5、End–Cloud 和 Edge–Cloud 分别取窗口 5–11，以及三条路径之间的六个有向切换。切换组的窗口固定为 5，首轮云端提交后换一次，之后保持。每题在两遍中按相反次序执行，共 `21 × 32 × 2 = 1,344` 次解码。每次重新获取空缓存，生成上限 128。每个输出 token 必须等于本次 Target 对应位置的 `argmax`；同一计划重复两遍的输出、轮次决策及判题必须一致。

如果失败，保留已有目录及首条报错，检查可用显存、依赖版本、分片、图缓存和对应计划，另建目录重试。不要静默降低精度、缩短题单、关闭图或忽略失败后继续汇总。跨计划的 BF16 分块差异单独统计，不应伪装成相同输出。

## 实验协议

- **计算与通信分开。** [解码器](<../tools/cee_routes.py#L37-L125>)在一张卡上串行运行实际计算；[账单](<../tools/cee_route_cost.py#L123-L213>)在计时段外模拟通信。终端发起请求，边缘负责转发，只有云端 7B 能提交。End–Cloud 跳过 Draft 计算，仍走两段链路。端边 563 Mbps、0.317 ms；边云按均值 20 Mbps 的轨迹回放，带宽下限 2 Mbps，每轮 50 ms 延迟、50 ms 排队。每个请求从轨迹起点开始，换路不重置时钟。
- **恢复。** 本轮未运行的模型不推进 KV。恢复时只处理本模型尚未计算的已提交后缀，包括未喂回的修正或奖励 token。若从未运行，则首次补算包含整段提示。以 `catchup` 记录每次补算的 token 数；`sync_s` 是所有补算 CUDA 事件区间之和，已含在 `computation_time` 内，不得再次相加。首次停用模型造成的冷预填和停用后恢复旧缓存不是同一种成本；主表只量前者，后者在压力检查中核验。
- **主账单 `ids`。** 仅适用于贪心、可靠有序、单请求单在途轮次。每帧头 16 B，ID 8 B；首个计划已约定，之后若要换路，用额外 16 B 随上一轮端边提交下行发送，下一次提议头通知云端。端和边均保留已提交 ID，Full 与 Edge–Cloud 发送完整增量，End–Cloud 的终端可按确认长度和附加 ID 还原。因此本实验没有额外的历史 ID 重传，`switch_control_bytes` 已含在端边账单。不支持重试或乱序，不能据此声称真实网络额外成本为零。
- **敏感性 `honest`。** 启动时沿用原静态解码参数，所以日志会打印 `protocol=honest`，它用于原生预热和计算设置。结果主表仍按 `ids` 回放。附表另按固定 k=32 的概率账单计算，并补齐 Full 原下行遗漏的新增 ID，不能与[旧报告](<cee-routes-wan20.md>)的历史字节预算混用。
- **路由器。** 本次路径在请求前已经约定，所以能把换路通知附在上一轮回执中。[旁路路由器](<cee-router.md>)在两段传输都已结算后才得到观测，不能把这个时点作出的新决定塞回已发出的回执。以后若接管，须提前一轮下发计划，或另计控制消息和等待。先用独立数据标定三条路径的提交数和补算，再比较简单规则和神经策略。

## 结果和复核

`smoke/` 和 `full/` 各自保存 `inputs.json`、`rows.jsonl`、`peak.json` 和 `report.json`。只跑验收不会生成 `full/`。结束后可关闭 GPU，在 CPU 上[重算报告](<../tools/cee_phase1_report.py>)：

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m tools.cee_phase1_report "$base/run/full"
```

`protocol_tps` 使用计算、两段通信和排队之和，`decode_tps` 只用同步墙钟。`mean_ttft_s` 是包含首轮通信和排队的首次批量提交时间，不是实测的客户端首字。先看 `plans` 内的提交数、实际换路次数、补算时间和首批提交，再看 `paired_vs_full_5` 的同输出题数和首异位置。只有 `identical_only` 比较与 Full 逐 token 相同的题；不同计划的同输出子集不一定相同，不能用它排名，也不要在这批题上选完窗口再宣称独立泛化效果。
