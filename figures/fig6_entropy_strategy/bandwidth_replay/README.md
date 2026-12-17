# 冻结主策略的带宽回放（CPU）

**主结果：**把同一批 1,410 个决策窗口的边云带宽从 0.5 改为 46 Mbps，论文主策略在 176 个窗口（12.48%）改变了动作。平均 top-k 从 **125.72** 增至 **185.91**，平均停止阈值从 **0.4113** 增至 **0.4684**。这是策略对固定输入的反应，**不是六次端到端解码**；不据此推算吞吐、延迟、准确率、传输字节或接受率。

[主图 PNG](bandwidth_replay.png) · [主图 PDF](bandwidth_replay.pdf) · [逐决策 CSV.gz](decisions.csv.gz) · [分箱 CSV](entropy_bins.csv) · [按带宽汇总](bandwidth_summary.csv) · [来源、版本及 SHA-256 清单](manifest.json)

| 边云带宽 (Mbps) | 平均 top-k | 平均停止阈值 | 相对 0.5 Mbps 改变动作的决策数 / 1,410 |
|---:|---:|---:|---:|
| 0.5 | 125.72 | 0.4113 | 0 |
| 1   | 126.08 | 0.4117 | 1 |
| 5   | 132.60 | 0.4197 | 23 |
| 10  | 139.21 | 0.4297 | 52 |
| 20  | 147.27 | 0.4418 | 90 |
| 46  | 185.91 | 0.4684 | 176 |

0.5 对 46 Mbps 的 176 次改变按熵从低到高分布为 **102 / 40 / 34 / 0 / 0 / 0**；其中 151 次由 `(k=4, 阈值=0.10)` 变为 `(512, 0.65)`。两个有样本的高熵箱 `(4,6]` 和 `(6,8]`（分别仅 36 和 8 个决策）在六档均选 `(4, 0.10)`。`(8,10]` 没有样本，不能外推；同一带宽下的 k 也并不随熵严格单调。

## 复跑

从仓库根目录运行：

```bash
python -B figures/fig6_entropy_strategy/bandwidth_replay/replay.py
```

依赖 Python（3.10+）、PyTorch、NumPy 和 Matplotlib。实际运行版本见[清单](manifest.json)。[回放脚本](replay.py)校验输入 hash、窗口、非带宽特征、分箱计数及历史档动作；运行三套明确分开的配置，并调用[作图脚本](plot_replay.py)。CUDA 在导入 PyTorch 前屏蔽，只在 CPU 上用 float32 单线程前向；不加载语言模型或 replay buffer，不实例化训练优化器，不训练，不保存、改名或复制任何权重。所有输出与临时缓存都在本目录。单独重画主图可运行：

```bash
python -B figures/fig6_entropy_strategy/bandwidth_replay/plot_replay.py
```

## 输入与方法

1. **上下文来自历史策略。** [原始 JSONL](../../../experiments/exp_logs/trace_eval_c3_rl3s_agent.jsonl) 共 2,820 行；按原行序保留 `agent=rl_adapter_main`, `task=gsm8k`, `training=false`，得 1,410 次决策，不使用 little 行。[历史命令](../../../scripts/camp_c_rl3shot_eval.sh#L10-L34)和[运行汇总](../../../experiments/exp_logs/camp_c.txt#L8-L13)对应 40 道 GSM8K 题、边云 0.5 Mbps、端边 563 Mbps、边云 NTT 20 ms；`gamma1=gamma2=16`。即使是 0.5 档，**论文权重**在这些窗口上的动作也是回放输出，并非原始归档动作。
2. **替换带宽，不生成新上下文。** 遵照[历史窗口初始化](../../../src/rl_adapter.py#L493-L502)和[每步追加顺序](../../../src/rl_adapter.py#L954-L959)，按单个 main 实例贯穿评测流，启动时填 8 个全零向量，追加本步后取最近 8 步。首个窗口是 7 个零向量加本步；没有按题目或相同的 checkpoint `step` 重置。每档把**整窗所有非 padding 步**都设为该带宽，padding 仍全零。原始 NTT、entropy、last_acc 和任务逐决策原样保留；不将预测动作或假想接受率反馈到之后的窗口。
3. **论文权重与设置。** 使用[论文 main/latest](../../../checkpoints/rl_agents/main/tiny-llama-1.1b--to--llama-2-13b/latest.pth)的 `policy_net`，更新步 7352。历史的[论文运行清单](../../../experiments/paper_dispatch/20261122-1706/runs/s05-perf/manifest.json#L844-L851)将同一文件标为 `rl_fluid_retrain_v3/llama/main` 来源；[该 Llama/GSM8K 配置](../../../experiments/paper_dispatch/20261122-1706/runs/s05-perf/manifest.json#L1836-L1890)将 latest 同时指定为 latest/best 且未覆盖状态缩放。主报告沿用[论文 CLI 默认](../../../src/utils.py#L738-L760)与[实际编码器](../../../src/rl_adapter.py#L868-L905)：`[bw/1000, ntt_ms/500, min(entropy/10,1), last_acc, task_onehot]`，本次各带宽及时延都未触及裁剪。10 维特征，无 gamma 输入。
4. **选择与解码。** 实例化真实 [RecurrentQNetwork](../../../src/rl_adapter.py#L47-L78)（128 隐层、两层 LSTM、88 个扁平动作），严格加载权重，在 `eval()`、`torch.inference_mode()` 下对每个 `[1,8,10]` 窗口取 Q 的 `argmax`。[与在线选择器相同](../../../src/rl_adapter.py#L222-L229)，每个窗口从零隐状态计算，不跨窗传隐状态，不走 epsilon 探索。按[项目的解码次序](../../../src/rl_adapter.py#L1037-L1047)，`k = ks[idx // 8]`、`threshold = thrs[idx % 8]`。论文格从权重内部读取：`ks=[1,2,4,8,16,32,64,128,256,512,1024]`，`thrs=[0.10,0.20,0.35,0.50,0.65,0.80,0.90,0.99]`，不用 registry 的历史默认替换其中任何一个格。
5. **统计单位是决策。** 按当前步原始熵分箱 `[0,1], (1,2], (2,4], (4,6], (6,8], (8,10]`，每档 `n=803/342/221/36/8/0`。分别对所选 k、所选阈值求算术均值；不对 action index 求均值，不插值。每档均为相同 1,410 个窗口，全体均值按决策而非按题目或按熵箱等权。六档共 8,460 行不代表 8,460 个独立上下文。

## 两项独立附录（未进入主图）

- **历史复核。** [历史主权重](../../../checkpoints/rl_3shot_nobp/main/tiny-llama-1.1b--to--llama-2-13b/latest.pth)与[当时加载记录](../../../experiments/exp_logs/c3_rl3s_agent.log#L13-L14)同为 12211 步。历史权重不含候选标签，使用 [registry 的 main 阈值格](../../../src/rl_agent_registry.py#L41-L45) `[0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40]` 及[对应的 k 格](../../../src/rl_agent_registry.py#L8-L12)，按 Camp C 评测的默认 linear/linear。0.5 Mbps 时逐条核对 **action index、k 和阈值各 1410/1410 命中**；全六档均选 `idx=82, k=1024, threshold=0.15`。见[逐决策](historical_camp_c/decisions.csv.gz)、[分箱](historical_camp_c/entropy_bins.csv)、[六档汇总](historical_camp_c/bandwidth_summary.csv)。这个对照不能代替论文策略的输出。
- **编码敏感性。** 不换论文权重、网格、原始窗口或物理 NTT，仅采用[训练脚本的 log/centi 输入尺度](../../../scripts/run_rl_fluid_retrain.sh#L135-L150)：`log10(1+bw)/log10(1001)`、`ntt_ms/100`。0.5→46 Mbps 的平均 k 为 **511.64→257.34**，阈值为 **0.6525→0.6499**。与主报告的趋势不同；同时更换了两种输入尺度，不能把差异只归因于 bandwidth 的变换。见[逐决策](sensitivity_log_centi/decisions.csv.gz)、[分箱](sensitivity_log_centi/entropy_bins.csv)、[六档汇总](sensitivity_log_centi/bandwidth_summary.csv)。

## 逐决策表与来源校验

每套输出都有 6×1,410 行，按回放带宽和原决策次序排列。`decision` 为筛选后的 1 基序号；`source_line` 可定位原 JSONL 的 1 基行号，`valid_window_steps` 为窗口有效长度。`trace_step` 是归档时的训练更新计数，不是行号。`trace_bw_mbps` 是归档轨迹中的带宽输入；`bandwidth_mbps` 是回放输入。`archived_*` 是生成历史上下文时的动作；不带此前缀的 `action_idx, topk, threshold` 是当前配置真正预测的动作。

| 固定输入 | SHA-256 |
|---|---|
| [归档轨迹](../../../experiments/exp_logs/trace_eval_c3_rl3s_agent.jsonl) | `51842606d2999b10d72e307e3933e3b971fe5b58a98dd3ceb0b981f74336681b` |
| [论文 main/latest](../../../checkpoints/rl_agents/main/tiny-llama-1.1b--to--llama-2-13b/latest.pth) | `e3df8c7f3bc5decf6a01fac4673dd3f077f3d1d4449fd1e43564419891e88c84` |
| [历史 Camp C main/latest](../../../checkpoints/rl_3shot_nobp/main/tiny-llama-1.1b--to--llama-2-13b/latest.pth) | `072855873c40cf024a1e04b06f7a30c8a3bdd591b1e296c837fc710f121532cc` |

[机器可读清单](manifest.json)同时记录解析后的权重路径、实际网格、运行版本、来源脚本与产物 hash。原图目录里的示意数值未用于任何计算。

**交付复核：**另用独立实现按原始行号生成特征、在整条前置零填充序列上切片并逐窗前向；三套结果的 `action_idx/k/threshold` 均与落盘数据逐行相同（共 25,380/25,380）。从压缩 CSV 重算的 108 个分箱行及 18 个带宽汇总行、全部归档关联、来源和产物 hash 也均通过。保持 batch=1 有实际意义：log/centi 附录在 20 Mbps 的第 1,116 个决策出现 float32 并列，扩大 batch 曾因舍入差异选出不同的动作；最终所有输出均使用与在线实现一致的单窗调用。主图已目检，PDF 已通过单页渲染和标签文本检查。同环境第二次执行完整回放，清单内 13 个文件和清单自身均逐字节一致。
