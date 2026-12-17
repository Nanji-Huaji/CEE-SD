# 实验协议：哪些结果能放在同一张表里

## 1. 先确定比较对象

比较解码方法时，固定模型系列、任务、实际样本和网络条件，使用各方法规定的参数。比较带宽时则固定方法。GPU 结果按完整 `cell_id` 查。读基线回放时还要核对源运行、草稿窗口和目标带宽，不用同名的历史结果补缺行。

启动步骤见[复现一行实验](<experiments.md>)；论文简称、注册名和实现见[模式索引](<modes_inventory.md>)。

## 2. 主表的共同条件（`paper_table5`）

当前论文主表（Table V）用 **20 Mbps**。在[分阶段入口](<../src/experiments/matrix.py>)选 `main20`，直接按模拟 WAN20 解码全部 45 项：3 个模型系列（Llama、Qwen1.5、Qwen3）× 3 个任务（MT-Bench noeval、GSM8K、HumanEval）× 5 种方法。`core` 再加 `cee-plus20` 和 `static20` 各 9 项；`performance` 还含 `lowbw` 的 10、5 Mbps。`main46`、`cee-plus46`、`static46` 仅供显式 46 Mbps 参考，不进这两个组合。

[协议预设](<../src/protocols.py>) `paper_table5` 默认 WAN20，显式传入的参考档和低带宽参数仍优先。新主表不重算通信。仅在核对[历史归档](<experiments.md#main-table>)时区分：9 项 CEE-SD 直接按 WAN20 解码，36 项基线从 WAN46 逐轮重算通信，其中 9 项 DSSD 草稿模型不符合现协议。

| 项目 | 主表条件 |
|---|---|
| 样本与生成 | 每任务抽 80 个样本，抽样种子和运行种子都是 1234。温度 0，`num_shots=3`，每次生成最多 128 个新 token，不启用任务早停。MT-Bench noeval 每题两轮，不拼 few-shot、不评分；HumanEval 只保存生成文本，不产生 pass@1。 |
| 草稿与目标 | DSD、DSSD、TK-SLT、CUHLM 共用 Little → Target：Llama 68M → 13B、Qwen1.5 0.5B → 7B、Qwen3 0.6B → 14B。主表只有 CEE-SD 在两者之间加入中间模型。旧归档中以中间模型起草的 DSSD 不计入主表，必须用小模型重新解码，不能只回放通信或重算 FLOPs。 |
| 模型与设备 | 本地 BF16、不量化，配置开启 CUDA Graph。比较耗时时还要核对实际用图情况、GPU 型号与分组、模型放置和预热条件。 |
| 网络 | edge–end 为 563 Mbps。20 Mbps 主表将 edge–cloud 和 cloud–end 均设为 20 Mbps，带宽下限为 2 Mbps；46 Mbps 源配置对应 46、46、4.6 Mbps。edge–cloud 往返时延为 50 ms，edge–end 为 0.317 ms；两档都用同一 `static` 轨迹，带宽随时间变化。 |
| CEE-SD 策略 | 冻结 Main、Little 两份 fluid-v3 策略。两级都按[训练设置](<../scripts/run_rl_fluid_retrain.sh#L132-L151>)使用 `--state_bw_scaling log --state_latency_scaling centi`。这只改变策略观察到的输入，不改变链路、排队或计费。 |
| 压缩（旧条目 #8） | `transfer_top_k_cap=0` 表示没有全局钳位。方法自己的 `transfer_top_k` 另定：DSD/DSSD 都为 0，表示不做 top-k 压缩。DSD 上行传完整概率行；DSSD 上行每个候选只传 token 和一个概率，拒绝时下行传完整目标分布。CEE-SD 配 300，TK-SLT 配 320。 |

检查预览：9 项 CEE-SD 都应显示 `rl_state=log/centi`。以标称 20 Mbps、50 ms 为例，Main 的前两维是 `(0.440676, 0.5)`，不是历史值 `(0.02, 0.1)`。旧 WAN20 的 9 项 CEE-SD 需重新选取 `cell_id` 并完整解码；重算通信无法修正已经选过的动作。这次调整不改变其他 36 项的配置。

直接调用评测脚本时，用 v3 权重须显式传入上表两个缩放参数。通用 CLI 仍为旧策略保留 `linear/linear` 默认值；复现旧对照可显式传 `--state_bw_scaling linear --state_latency_scaling linear`。续跑时旧汇总缺省的缩放按 `linear/linear` 处理，不会跳过新配置。

## 3. 往返次数与载荷分开核对

### 3.1 CUHLM：什么时候产生云通信

独立 CUHLM 跳过云验证时，没有这次云通信。触发时，上行按 `k* × (8 + ⌈log₂ V⌉)` 比特计，`V` 是词表大小，`k*` 是本次压缩后的项数。下行索引忽略字节，不等于这次交互不用付 NTT。草稿过滤参数 `transfer_top_k=300` 也不表示每次都传 300 项。CEE-CUHLM 外层采用单 token 规则，内层 Little→Draft 的计算和通信另计。见[载荷实现](<../src/communication.py#L875-L914>)。

### 3.2 CUHLM：0.08 是工作点，不是质量结论

速度矩阵给独立 CUHLM 的 `uncertainty_threshold` 设 0.08。`cee-plus20` 中的 CEE-CUHLM 还把外层实际读取的 `draft_target_threshold` 设为 0.08。阈值会改变访问 Target 的频率；在 Llama/GSM8K 上选出的值，不能证明其他系列或任务也与 Target 等准确。跳过云验证的 token 不算 Target 接受。

### 3.3 TK-SLT：按实际发送行数计费

主表上行字节数是实际发送行数 × `min(320, V)` × 2（FP16）。索引和下行载荷按可忽略处理。不要给它套用 DSSD 的完整拒绝分布，也不要用请求的最大窗口代替实际发送行数。见[TK-SLT 载荷实现](<../src/communication.py#L916-L963>)。

### 3.4 `per_round` 与 `fluid` 分别控制什么

`per_round` 将同一轮、同一链路的字节合并，轮末对有载荷的链路各收一次 NTT；`per_transfer` 则逐条传输收费。`fluid` 根据发送期间经过的带宽区间计算发送时间，`instant` 使用开始发送时的带宽。`honest` 按轮计费，并在方法有拒绝残差载荷时计入该载荷；`legacy` 不是同一口径。

例如，[SpecEdge 回归测试](<../test/test_specedge.py#L66-L83>)里，两轮传输的总字节不变，按次计费得到 4 次连接，按轮计费只有 2 次。把这两组耗时直接相减，测到的是计费规则的差异，不能报成算法加速。结算过程见[通信实现说明](<internals/communication.md>)。

## 4. 投机深度：看方法实际读取哪个键

单窗口方法读 `gamma`。在 20/10/5 Mbps 三档，DSD 分别取 3/1/1；DSSD 和 TK-SLT 均取 8，CUHLM 配置为 3。46 Mbps 参考档与 20 Mbps 的窗口相同。完整 CEE-SD 读 `gamma1/gamma2`，Llama、Qwen1.5、Qwen3 的两级上限分别为 16/16、5/5、16/16。

`static20` 用同系列、同窗口比较 Static 与完整方法。`static5` 和 `full5` 的 5 指固定窗口 5/5，不是带宽，二者都用 20 Mbps；Qwen1.5 的 5/5 完整对照直接复用 `main20`。`build_matrix()` 默认与 `main20` + `lowbw` 一致，但允许环境覆盖。正式出表用不读这些覆盖值的 `build_rerun_matrix()`。

## 5. 出表前检查

1. 在 `summary.json` 找到同一 `cell_id` 且 `status=success` 的记录。查看 `manifest.json` 里的实际配置和 `inputs`，核对源码、依赖、模型、额外权重、网络、样本内容及顺序。相同种子和样本数还不够。大模型分片只记元数据，不做逐字节哈希；跨机器复用前另核权重版本。见[输入冻结](<../src/experiments/paper_inputs.py#L618-L633>)。
2. 分开比较生成 token 数、前向次数、模拟传输字节，以及吞吐和墙钟耗时。前三者一致不保证两台机器一样快。要声称 CUDA Graph 带来加速，需要同条件的开/关两组。
3. 质量需要同样本、同评分器。`quality` 拟在 GSM8K 和 CNN/DM 各取 500 个样本并启用早停；[当前入口](<../src/experiments/paper_rerun.py#L335-L342>)只准预览和预检，不能把预检输出、HumanEval 生成文件或 MT-Bench noeval 的速度填进质量表。

## 6. 旧参数

复现旧命令前查[协议与 CLI 测试](<../test/test_protocol_spec.py>)。`REMOVED_ARGS` 列出了已删除的参数；旧脚本中仍能看到的拼写不代表当前实现会读取它。
