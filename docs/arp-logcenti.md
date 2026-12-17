# Qwen1.5 两级验收预测器：固定 20 Mbps，v3 使用 log/centi

[新版系数 v2](../configs/arp/qwen15-greedy-v2.json)比原预测头更准确地估计了候选的通过概率。用它决定何时停止起草，32 题少了 152 轮目标验证，**模拟端到端吞吐提高 4.20%，本地实测吞吐降低 11.37%**。新旧方案有 4 题输出不同，暂时保留原头为默认值。实验只覆盖 Qwen1.5-Chat 0.5B → 1.8B → 7B、GSM8K 和贪心解码。

[完整数据](arp-logcenti.json)包括逐次计时、配对区间、分歧位置、运行环境和输入摘要。本次在同一张云端 GPU 上从头采集，未沿用 [4090 历史对照](arp-water4090.md)的候选或耗时。两次实验的设备、PyTorch 和状态缩放都有差异，不能用两次提速的差值估算缩放的影响。

## 验收概率

[采集程序](../tools/arp_gpu_experiment.py#L29-L110)冻结两级 v3 策略，用原头控制早停。按训练时的 `log/centi` 处理链路状态后，主级的带宽和延迟特征是 `(0.440676, 0.500000)`，Little 级是 `(0.916960, 0.003170)`。只用 GSM8K 训练集的 128 题[分阶段拟合逻辑回归](../tools/fit_arp.py#L43-L92)，特征为产生候选时前两名 logit 的差值、温度 1 下的熵。语言模型、两份 RL 权重和两份原头均未更新，运行前后 SHA-256 一致。

拟合的 20,345 个候选中有 14,321 个得到标签，另 32 道验证题对应 4,895 个候选和 3,584 个标签。每段只给接受前缀和首个拒绝打标签；外层只计新扩展，不重复计算内层转发的部分。下表把原头、[旧系数 v1](../configs/arp/qwen15-greedy-v1.json)和 v2 放在**同一批新采集、实际到达验证位置的候选**上评分。Brier 是概率与 0/1 标签的均方误差，越低越好。

| 阶段 | 训练 / 验证标签 | 验证通过率 | Brier 原头 | Brier v1 | Brier v2 | AUC 原头 → v2 |
|---|---:|---:|---:|---:|---:|---:|
| Little → Draft | 9,412 / 2,370 | 83.50% | 0.23268 | 0.09126 | 0.09137 | 0.640 → 0.897 |
| Draft → Target | 4,909 / 1,214 | 86.90% | 0.19044 | 0.07219 | 0.07245 | 0.703 → 0.918 |

原头平均只预测 56.20% 和 63.39% 的通过率，v2 分别预测 83.50% 和 87.87%。相对原头，Brier 分别降低 60.73% 和 61.96%。但**没有证据表明 v2 比 v1 更准**：`Brier(v1) − Brier(v2)` 的点估计为 −0.00011、−0.00026，按题配对重采样的 95% 区间分别为 [−0.00029, +0.00006]、[−0.00085, +0.00030]。v1 只参加离线评分，下面的速度对照是原头与 v2。

## 同卡速度与接受率

模拟链路固定为边云 20 Mbps、每轮网络延迟 50 ms、另计排队 50 ms，边端 563 Mbps / 0.317 ms。采用 `honest` 计费，计入残差，按轮计往返，带宽模型为 `fluid`，下限 2 Mbps。没有回放论文主实验的动态 WAN20 轨迹，也没有通过真实网络传输。两组均为 `adaptive_tridecoding`、`temp=0`、3-shot、`gamma1=gamma2=5`、累积早停、最多生成 128 个 token。v2 只决定停止起草的时机；冻结策略仍读取原头的末位分数，验证规则不变。

另从 GSM8K `test` 抽 32 题，依次运行原头、v2、v2、原头。每次独立启动，预热后恢复策略历史、阈值与随机种子，测量期间关闭逐候选日志，按相同题序保留跨题历史。四次各生成 4,092 个 token。表中计数和耗时按每 32 题列示；吞吐以两次总输出除以两次总耗时计算。

| 指标 | 原头 | v2 | 相对变化 |
|---|---:|---:|---:|
| 模拟端到端吞吐（token/s） | 24.51 | 25.54 | +4.20% |
| 本地同步生成吞吐（token/s） | 61.60 | 54.60 | −11.37% |
| 目标验证轮数 | 1,009 | 857 | −15.06% |
| 每轮最终输出 token | 4.06 | 4.77 | +17.74% |
| Little 提议数 | 2,728 | 4,024 | +47.51% |
| Draft 新扩展数 | 2,196 | 3,408 | +55.19% |
| 外层总提议数 | 5,060 | 6,560 | +29.64% |
| 边云双向字节数 | 297,212 | 307,500 | +3.46% |
| 本地同步生成耗时（秒） | 66.42 | 74.95 | +12.83% |
| 模拟端到端耗时（秒） | 166.93 | 160.20 | −4.03% |

延后早停让两级模型多做了计算。Little 的接受数 / 提议数从 1,855 / 2,728（68.00%）降到 2,295 / 4,024（57.03%）；外层从 3,150 / 5,060（62.25%）降到 3,328 / 6,560（50.73%）。这里的分母包括被上游拒绝挡住的候选，外层还包括内层转发部分，和上表的有标签验证集不是同一口径。虽然接受比例下降，每次目标验证推进的 token 反而更多。

[模拟耗时](../src/baselines/cee.py#L910-L934)由 CUDA 事件计时、模拟通信和排队相加得到。通信从 50.90 降到 43.26 秒，排队从 50.45 降到 42.85 秒，合计节省 15.24 秒，抵消了计算从 65.57 增至 74.09 秒的开销，净省 6.72 秒。不能再加一次本地同步耗时。按执行顺序，模拟吞吐为 24.51、25.53、25.56、24.52 token/s，本地为 61.56、54.53、54.66、61.64 token/s。

以题为单位配对重采样 10,000 次（种子 1234），保留每题的两次计时。模拟吞吐变化的 95% 区间为 [+2.45%, +6.00%]，本地为 [−12.98%, −9.71%]。这些区间只描述本批 32 题的差异，不涵盖网络波动和云端算力共享。两次计时不算 64 个独立样本。

## 输出核对

两个方案各自重复时均有 32/32 题逐 token 一致。原头与 v2 之间为 **28/32**，与单独运行的 `target_only` 贪心参考（eager）比较则分别为 23/32 和 22/32。只看四次计时输出都相同的 28 题，模拟吞吐提高 3.70%，本地降低 11.80%；这是事后分组，不能代替全样本结果。

另开两次不计时的[验证器审计](../tools/arp_gpu_experiment.py#L121-L133)，均复现各自计时输出，两个方案的 4,092 个 token 都与各自实际验证时的 `argmax` 一致。题号 580、935、977、1047（从 0 开始）第一次分歧时，两个方案的前两名 token 相同，但一侧并列，另一侧分差为 0.125。这与 BF16 下不同分块引起的数值差异相符，不能据此宣称逐 token 等价。

三个方案都只有同样的 2 题判对，31 题达到 128 token 上限。样本小且答案可能被截断，无法判断完整解题质量。测试题与 ARP 拟合、验证和历史示例均不重叠；有 8 题的索引落在历史混合任务 RL 训练可能抽取的前 400 题内，不能宣称所有题都未被 RL 见过。

## 复现

云端报告的设备名为 RTX 4080 SUPER，显存 32,760 MiB。每个进程启动前确认同一 GPU UUID、无其他可见计算进程、至少 24,000 MiB 可用；未确认独占底层物理算力。峰值分配 21,751 MiB、预留 22,636 MiB。使用 Python 3.12.3、云镜像的 PyTorch 2.8.0+cu128（不同于仓库固定的 2.6.0）、Transformers 4.57.6、accelerate 1.12.0、datasets 4.5.0、scikit-learn 1.7.2，BF16、SDPA、三模型 CUDA Graph。模型分片、原头、策略及样本摘要见[运行记录](arp-logcenti.json#L1-L172)。

在仓库根目录准备本地模型、权重和 GSM8K 缓存。以下示例选择 `nvidia-smi` 显示的 0 号 GPU。采集用 `random.Random(20261213)` 从训练集抽 1 题预热、128 题拟合、32 题验证；测速用 `random.Random(1241)` 从测试集抽 32 题。不要传 `--legacy-linear`。

```bash
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
unset ARP_FIT_TRACE ARP_CALIB_TRACE ARP_CALIB_MAP
mkdir -p exp
v=$(mktemp -d "$PWD/exp/qwen-arp-logcenti.XXXXXXXX")
py=.venv/bin/python
run() {
  local pids free
  pids=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
  free=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
  [[ -z $pids && $free =~ ^[0-9]+$ && $free -ge 24000 ]] || return 1
  "$py" -u tools/arp_gpu_experiment.py "$@"
}
run collect --out "$v/collect"
model="$v/qwen15-greedy-v2.json"
CUDA_VISIBLE_DEVICES='' "$py" tools/fit_arp.py "$v/collect/train.jsonl" --output "$model"
run head --out "$v/head1"
run fit --predictor "$model" --out "$v/fit1"
run fit --predictor "$model" --out "$v/fit2"
run head --out "$v/head2"
run target --out "$v/target"
run head --audit-target --out "$v/audit-head"
run fit --audit-target --predictor "$model" --out "$v/audit-fit"
CUDA_VISIBLE_DEVICES='' "$py" tools/arp_gpu_report.py "$v" "$model" > "$v/report.json"
```

[报告程序](../tools/arp_gpu_report.py)输出主对照、校准与审计数据。[本次汇总](arp-logcenti.json)另附 `provenance`、`validation_comparison` 和 `checks`，分别记录环境与摘要、同一批标签上的 v1/v2 比较、逐题及计数核对。原始轨迹和逐题记录在本地 `experiments/exp/arp_seeta_logcenti_20261213/results/v2/`，不纳入版本控制。仅复用模型时，指定 `--temp 0 --arp_predictor configs/arp/qwen15-greedy-v2.json`，保留原头与冻结的 v3 策略，并显式指定 `--state_bw_scaling log --state_latency_scaling centi`。非零温度需要另行采集和拟合。
