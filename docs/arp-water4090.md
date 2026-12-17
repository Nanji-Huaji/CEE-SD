# Qwen1.5 贪心验收预测器：单卡 4090 对照

**建议保留原预测头作为默认值。** 在固定 20 Mbps、边云每轮延迟 50 ms、排队 50 ms 的模拟链路上，换用[新系数](../configs/arp/qwen15-greedy-v1.json)后，吞吐量从 26.86 提到 28.71 token/s（+6.87%）。不计模拟链路时，同一张卡的实测吞吐量从 78.24 降到 69.66 token/s（−10.97%）。这组系数适合继续做高延迟实验，还不能作为逐 token 无损的替代方案。

本文记录的是历史对照。采集、原头、新预测器和两次验证审计都用了 `linear/linear`，与 v3 策略训练时的 `log/centi` 不同。下面的速度和准确性数字只适用于当时的设置，不能当作修正后的 WAN20 结果。

## 预测有多准

[采集脚本](../tools/arp_gpu_experiment.py)在一张 RTX 4090 上运行 Qwen1.5-Chat 0.5B → 1.8B → 7B，使用 BF16、SDPA、`temp=0`。冻结两级 RL 策略，以修复加载后的 `head` 采集真实验收记录。预测器只使用产生候选时的前两名 logit 差和温度 1 下的熵，按阶段[拟合逻辑回归](../tools/fit_arp.py)。没有训练语言模型、RL 或原预测头。

从 GSM8K `train` 无放回抽 161 题（Python `random.Random(20261213)`）：第 1 题预热，接着 128 题拟合，最后 32 题验证。拟合的 19,313 个候选中，有 13,947 个走到了验证位置；验证集对应为 4,757 个和 3,478 个。只给通过的前缀和首个拒绝打标签。外层只评新扩展的候选，不把内层转发部分算进预测器样本。以下三种预测在**相同的留出候选**上比较；常数预测使用各自训练集的接受率。

| 阶段 | 拟合 / 验证标签 | 实际接受率 | 原头 / 新预测均值 | Brier 常数 / 原头 / 新预测 | AUC 原头 → 新预测 |
|---|---:|---:|---:|---:|---:|
| Little → Draft | 8,881 / 2,239 | 82.67% | 55.94% / 82.93% | 0.1433 / 0.2368 / 0.0955 | 0.627 → 0.893 |
| Draft → Target | 5,066 / 1,239 | 86.68% | 62.35% / 86.31% | 0.1155 / 0.1947 / 0.0755 | 0.711 → 0.910 |

Brier 是概率预测的均方误差，越小越好。与原头相比，两级分别下降 **59.69%** 和 **61.25%**。这表明原头在这组贪心轨迹上系统性低估了通过概率；不代表换成新预测器后，所有新提议的通过比例也会变高。

## 速度与代价

用 GSM8K `test` 的另外 32 题测速（`sample_seed=1241`，与历史 `1234` 抽取的 80 题不重叠）。每轮重启进程，在相同题目上预热并恢复 RL 历史、阈值和随机种子。按原头、新预测、新预测、原头的顺序跑四次，每次各生成 4,092 个 token。两次重复是同一批题，不是 64 个独立样本。新预测器只控制停止起草，RL 仍读原头的末位特征。两组都使用累积早停、`gamma1=gamma2=5`、3-shot、最多生成 128 个 token、三模型 CUDA Graph，计时期间关闭逐 token 记录。

| 每轮 32 题 | 原头 | 新预测 | 变化 |
|---|---:|---:|---:|
| 目标验证轮数 | 1,003 | 841 | −16.15% |
| 每轮验证带来的最终输出 token | 4.08 | 4.87 | +19.26% |
| Little 提议数 | 2,510 | 3,898 | +55.30% |
| Draft 新扩展数 | 2,161 | 3,216 | +48.82% |
| 送给 Target 的候选总数 | 4,928 | 6,357 | +29.00% |
| 边云双向计费字节 | 236,580 | 265,398 | +12.18% |
| 本地同步生成耗时 | 52.30 s | 58.75 s | +12.33% |
| 模拟通信 / 排队 | 50.58 / 50.15 s | 42.44 / 42.05 s | −16.09% / −16.15% |
| 模拟端到端耗时 | 152.33 s | 142.53 s | −6.43% |

新预测器使两个阶段更晚停止。Little 的通过数 / 提议数从 1,764 / 2,510 降到 2,300 / 3,898（70.28% → 59.00%），外层从 3,181 / 4,928 降到 3,347 / 6,357（64.55% → 52.65%）。这些分母包含被提前拒绝挡住的候选，因此不能与上表中只看已验证位置的概率直接比较。外层还包含内层转发的 token、修正或奖励 token。接受比例下降的同时，每次目标验证实际推进得更远。

- **本地实测**：总输出 token / 总同步生成秒数。按执行顺序分别为 78.17、69.67、69.64、78.31 token/s。没有把日志、模型加载或预热算进去。
- **模拟端到端**：总输出 token / 总 `wall_time`。按顺序分别为 26.86、28.71、28.71、26.87 token/s。[计时实现](../src/baselines/cee.py#L910-L929)使用 CUDA 事件计时（平均 51.60 → 58.05 秒）加通信和排队，不能再加一次本地同步耗时。通信使用固定 `honest` 计费，含残差，边端 563 Mbps / 0.317 ms，边云 20 Mbps / 50 ms，排队 50 ms。这不是实网测量，也不是论文的动态带宽回放。预测器的开销已包含在生成时间里，不能从占位的 `arp_overhead_time=0` 推断其免费。
- 以题为单位、保留配对和重复顺序做 10,000 次 bootstrap，模拟端到端吞吐变化的 95% 区间为 +3.99% 至 +10.20%，本地为 −13.22% 至 −8.44%。它只反映本批题的差异，不涵盖硬件、网络或其他任务的不确定性。
- 固定本次提议、验证和流量不变，平均每少一轮需抵消约 `100 ms − (152.33 − 142.53) s / 162 ≈ 39.6 ms` 的额外开销。实际改变网络后策略可能重新选动作，这个估算不能直接当作切换阈值。

## 输出核对

两个方案各自重复时 32/32 题逐 token 一致；新旧方案之间仅 **22/32** 一致。与独立的 `target_only` 贪心解码（eager）相比，原头 27/32、新预测 26/32 一致。只看新旧四轮输出相同的 22 题，模拟吞吐仍提高 4.85%，本地降低 12.16%。这是事后筛选的敏感性检查，不替代全样本结果。

另开两个进程[读取回滚后保留的目标模型 logits](../tools/arp_gpu_experiment.py#L119-L131)，不计入测速。两个方案都精确复现了各自的计时输出，分别有 4,092/4,092 个 token 等于各自验证时的 `argmax`。新旧输出不同的 10 题，在首处分歧前具有相同前缀，前两名 token 也相同，但一侧并列，另一侧相差 0.125。这个现象与 BF16 下分块形状改变带来的数值差异相符；它不能证明各方案逐 token 等价。

每组 32 题中 31 题达到长度上限，三组均只判对相同的 2 题。这个短输出实验只能检查吞吐和输出一致性，不能据此判断完整解题质量。若要切换默认值，应先延长生成预算并扩大样本，再检查近似并列时的验证一致性。非零温度需在相应采样和传输设置下重新采集、拟合。

## 复现

环境：PyTorch 2.6.0+cu124、Transformers 4.57.6、datasets 4.5.0、scikit-learn 1.7.2。需要三份本地模型、仓库登记的两份预测头和两份 RL 权重、缓存的 GSM8K `main`。预填充时[按 64 行计算熵](../src/model_gpu.py#L194-L212)，不拆词表。在 400 × 151,936 的 BF16 输入上，熵计算的临时显存峰值从 928 降到 114 MiB。重跑后，原先完成的 99 题输出和 15,030 个候选的验证状态与标签完全一致；53 个熵值有浮点差异，最大绝对差 4.77×10⁻⁷。正式拟合只用重跑后完整的训练集。

下面用 `--legacy-linear` 复现本文设置。要按 v3 训练时的缩放做新对照，去掉这一项，在新目录从 `collect` 开始重新采集、拟合和计时。报告会拒绝把两种缩放混在同一组中。`target_only` 不使用策略，开关对它无效。

从仓库根目录执行，先选定一张空闲的 4090。每个进程只看见该卡；运行目录必须是新目录。只想使用已拟合的参数时，在原 Qwen1.5 贪心对照命令里指定 `--temp 0 --arp_predictor configs/arp/qwen15-greedy-v1.json` 即可，仍需提供旧头和已冻结的 RL 权重。

```bash
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
unset ARP_FIT_TRACE ARP_CALIB_TRACE ARP_CALIB_MAP
mkdir -p exp
v=$(mktemp -d "$PWD/exp/qwen-arp.XXXXXXXX")
py=.venv/bin/python
run() {
  local pids free
  pids=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
  free=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
  [[ -z $pids && $free -ge 24000 ]] || return 1
  "$py" -u tools/arp_gpu_experiment.py --legacy-linear "$@"
}
run collect --out "$v/collect"
model="$v/qwen15-greedy-v1.json"
"$py" tools/fit_arp.py "$v/collect/train.jsonl" --output "$model"
run head --out "$v/head1"
run fit --predictor "$model" --out "$v/fit1"
run fit --predictor "$model" --out "$v/fit2"
run head --out "$v/head2"
run target --out "$v/target"
run head --audit-target --out "$v/audit-head"
run fit --audit-target --predictor "$model" --out "$v/audit-fit"
"$py" tools/arp_gpu_report.py "$v" "$model" > "$v/report.json"
```

[分析脚本](../tools/arp_gpu_report.py)检查样本顺序、阶段、模型、权重、预测器摘要和计时设置。查看[本次汇总](arp-water4090.json)可核对分轮统计、置信区间、首处分歧位置及分差。原始轨迹与逐题记录保存在本机 `experiments/exp/arp_water4090_20261213/results/v1/`，未收入版本控制。
