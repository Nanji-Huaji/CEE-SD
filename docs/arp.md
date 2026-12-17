# 在冻结 RL 策略下对照验收预测器

新预测器只改变何时停止起草，不替代验证器。它按模型对分别估计 `P(接受当前候选 | 验证已到达该位置)`。预测更准可能减少目标模型调用，也可能增加无用的起草计算；请同时比较生成结果、验证轮数和耗时。

Qwen1.5 的 [log/centi 对照](arp-logcenti.md)按 v3 训练时的缩放重新采集并拟合了 [v2 系数](../configs/arp/qwen15-greedy-v2.json)。相对原头，两级留出 Brier 分数分别降低 60.73% 和 61.96%；在固定 20 Mbps、每轮边云延迟和排队各 50 ms 的模拟链路上，吞吐提高 4.20%，本地实测吞吐降低 11.37%。两组有 28/32 题逐 token 一致，仍保留原头为默认值。v2 仅支持 `--temp 0`。同一批新标签上，v2 未显示出相对 v1 的明确优势。[4090 历史对照](arp-water4090.md)使用 `linear/linear`，速度数据请分开看。

另一次 [WAN20 两级 RL 重训](<arp-rl.md>)固定 v2 早停，改为比较新旧策略。新策略的模拟端到端吞吐只提高 0.47%，95% 区间包含零，边云流量增至 2.85 倍，仍保留 v3。

## 先跑 Llama 对照

在仓库根目录执行。需要一张空闲且显存足够的 GPU、本地 BF16 模型、两份预测头、两份 RL 权重以及缓存的 GSM8K 数据。脚本离线运行，不下载权重。

```bash
CUDA_VISIBLE_DEVICES=0 bash tools/arp_ab.sh
```

[对照脚本](../tools/arp_ab.sh)先跑修复后的 `head`，再跑 [Llama 示例](../configs/arp/llama-gsm8k-demo.json)，两次都冻结同一组 v3 策略并按训练设置传入 `log/centi`。使用固定 20 Mbps、50 ms 边云延迟、每轮 50 ms 排队、`honest` 计费，`gamma1=gamma2=16`，3-shot，最多生成 128 个 token。在标准顺序的 1,319 道 GSM8K 测试题中，`sample_seed=1241` 抽取的 32 题与 `1234` 抽取的 80 道历史题不重叠。换数据或顺序时须重新检查。

结果写到新建的 `exp/arp_ab.*/` 目录。脚本对比题序和每个 `gen_ids`，有差异就返回非零。`measured decode` 是同步后的本地生成耗时；`modeled TPS` 使用 GPU 计时加模拟通信和排队，不能当作真实 WAN 实测值。脚本还报告两级接受数、提议数和目标验证轮数；外层提议数包含内层转发的部分。单次对照包含冷启动。正式比较请交替顺序重复多次，另跑 `target_only` 核对输出，分开报告本地计算和模拟端到端耗时。不要打开逐 token 日志测速度。

## 选择预测器

- `--arp_predictor head`（默认）：沿用原来的早停规则。加载 safetensors 时按元数据还原共享权重；其余缺失键、意外键或错误形状会报错。Llama 68M 的历史结果可能因此变化。
- `--arp_predictor legacy`：仅用于复查历史实验。省略的别名层保留初始化值，结果依赖随机种子和初始化顺序。
- `--arp_predictor delayed`：消融原预测头的时间错位。跳过第一步，随后用读过上一个候选的状态为它打分。最后一个候选没有后续前向，故只得到 `n-1` 个分数。
- `--arp_predictor FILE`：原有两维贪心拟合文件仅支持 `--temp 0`。输入是产生候选的原始 logits 最后有效行的前两名差值，以及温度 1 下的熵，不是贪心采样后的 one-hot 分布。新格式 `sampling-logistic-v1` 在标准 CEE-SD 的两级 ID 验收中同时支持贪心和随机采样，额外使用温度、采样分布的熵和实际抽中 token 的概率，详见[多温度实验](<cee-temperature.md>)。两种格式都不增加语言模型前向，但仍有特征计算和 GPU 同步开销，不能同时设 `ARP_CALIB_MAP`。加载时核对阶段、模型对及格式，采样版还核对验收协议和过滤参数。

贪心拟合文件支持 `adaptive_decoding`（只用 draft 阶段）、`adaptive_tridecoding`、`cee_sd` 和 `cee_sd_opportunistic`；采样版只支持中间两种。`--arp_stop_mode cumulative` 在 `1 - ∏pᵢ > θ` 时停，`per_token` 在 `1 - p_last > θ` 时停。对照时不要同时改阈值或模式。已有 RL 权重仍使用原预测头的末位分数；拟合预测器只控制早停，每阶段为旧策略算一次末位分数。仍需提供原预测头。

另外两份示例为 [Qwen1.5](../configs/arp/qwen15-gsm8k-demo.json) 和 [Qwen3](../configs/arp/qwen3-gsm8k-demo.json)。CLI 依次使用 `Qwen/Qwen1.5-0.5B-Chat`、`Qwen/Qwen1.5-1.8B-Chat`、`Qwen/Qwen1.5-7B-Chat`，或 `Qwen/Qwen3-0.6B`、`Qwen/Qwen3-1.7B`、`Qwen/Qwen3-14B`。示例参数来自少量历史测试题，只适合作诊断；正式实验要用训练集另拟合，不能再拿拟合题报告泛化性能。

## 非零温度的冻结策略对照

默认 `--cee_verification rejection` 保留历史实验的概率验收和计费。贪心和随机采样都不传概率时，可用 `--cee_verification shared_match`，切换时只改 `--temp`。`token_match` 则保留独立抽样作为对照。后两种协议支持 `cee_sd`、`adaptive_tridecoding`、`tridecoding` 和 `cee_sd_no_arp`，不支持机会式转发。

下面的 GSM8K 示例需要本地 Qwen1.5 模型、两份原始 ARP 头和缓存数据，不加载 RL 策略。用 `--temp 0` 复查贪心时请另设 `--exp_name`。

```bash
unset ARP_FIT_TRACE ARP_CALIB_TRACE ARP_CALIB_MAP
.venv/bin/python eval/eval_gsm8k.py \
  --eval_mode cee_sd --cee_verification shared_match --exp_name cee-shared-t07 \
  --little_model models/Qwen/Qwen1.5-0.5B-Chat \
  --draft_model models/Qwen/Qwen1.5-1.8B-Chat \
  --target_model models/Qwen/Qwen1.5-7B-Chat --model_source local --model_dtype bf16 \
  --little_quantization none --draft_quantization none --target_quantization none \
  --arp_predictor head --small_draft_threshold 0.6 --draft_target_threshold 0.7 \
  --gamma1 5 --gamma2 5 --temp 0.7 --top_k 0 --top_p 0.95 --seed 1234 \
  --num_shots 3 --max_tokens 128 --eval_data_num 32 --random_sample --sample_seed 1242 \
  --protocol honest --edge_end_bandwidth 563 --edge_cloud_bandwidth 20 \
  --ntt_ms_edge_cloud 50 --ntt_ms_edge_end 0.317 --batch_delay 0.05 \
  --min_bandwidth_mbps 2 --comm_bw_model fluid --use_stochastic_comm --comm_trace_mode static
```

**验证规则。** Little → Draft 和 Draft → Target 共用[同一个采样器](<../src/baselines/cee.py#L58-L82>)。零温度取最大概率 ID；正温度下，提议方和验证方各自按 `temp/top_k/top_p` 采样，Target 的过滤设置与 `target_only` 相同。验证方一次前向得到每个候选位置和末尾奖励位置的分布，保留连续匹配的前缀。首个分歧位置直接用验证方已抽到的 ID，不再重抽；全部匹配则用奖励 ID。其余行依赖未接受的前缀，必须丢弃。这样每个提交位置都等于 Target 在正确上下文里的选择，分歧只决定何时结束这一轮。正温度对照看联合分布，不要求同一个种子生成逐字相同的文本；[CPU 小模型测试](<../test/test_cee_token_match_law.py>)覆盖两步联合分布和两级匹配频数。

**通信和接受率。** 模拟器按 8 字节 ID 计费，每条链路只传一次提示。每轮边云候选只发一次，回执为 4 字节接受长度和 8 字节修正或奖励 ID。端边另计 Little 候选、内外两次回执，以及 Little 尚未见过且最终提交的 Draft 续写 ID。没有概率、残差或传输 k，仍计往返和排队。`shared_match` 在正温度下每题每条链路多计一次 8 字节种子，按[输出位置和词表 ID](<../src/shared_match.py>)共享随机数。回滚后同一位置沿用原随机数。结果的 `cee_verification` 和 `comm_accounting` 记录具体协议名。在同一上下文，`token_match` 的独立匹配率为 `∑ p(x)q(x)`，不超过精确拒绝采样的 `∑ min(p(x), q(x))`。例如两个模型在四个词上都均匀分布，匹配率只有 25%，而精确拒绝采样能全部接受。每轮少传字节不保证整题通信量或耗时下降。

**公平对照。** 旧 `rejection` 的 Target 不做 top-k/top-p 过滤，提议方还会受 `transfer_top_k` 影响。对照两种验证方式时，可先两边都设 `--top_k 0 --top_p 0`，并在 `rejection` 下设 `--transfer_top_k 0 --prob_payload_bits 16`，避免因过滤或重建而改变分布。`--transfer_top_k 0` 在旧协议下不等于只传 ID。固定题序，换多个 `seed`，比较接受率、目标前向次数、两段链路总字节和吞吐。

**策略兼容。** 测试已有 v3 策略可追加 `--use_rl_adapter --disable_rl_update --state_bw_scaling log --state_latency_scaling centi` 并指定相应权重；两种 ID 验收下，阈值和可用的长度动作仍生效，传输 k 不生效。正温度可用 `head` 或匹配验收协议与过滤参数的采样版文件，不能用贪心拟合的 JSON 或依赖它的策略。v3 不开 `--rl_arp_summary`，保留原预测头的末位观测；[混合温度策略](<cee-temperature.md>)需要打开此参数并指定新权重。上例用 `top_p=0.95` 演示原预测头，改用本次拟合结果时须设 `--top_k 0 --top_p 0`。

[旧训练脚本](<../tools/arp_rl_experiment.py>)和下一节的 `ARP_FIT_TRACE` 均限贪心。采样版用[多温度脚本](<../tools/cee_temperature.py>)，只给实际到达的位置打标签。给定候选 `y`，独立匹配的接受概率是 `p(y)`，精确概率验收是 `min(1, p(y)/q(y))`。共享随机数后两次抽样相关，不能直接套用这两个公式，也不能复用贪心的 argmax 标签。

## 从自己的轨迹拟合

以下 Bash 示例用 80 道题做开发集，另留 32 道题做对照。采集和计时必须分开；`ARP_FIT_TRACE` 会追加写入，每次使用新文件。用已有策略采集时打开 `--disable_rl_update`，避免把写日志的耗时计入训练奖励。

```bash
set -euo pipefail
mkdir -p exp
work=$(mktemp -d "$PWD/exp/arp_fit.XXXXXXXX")
py=.venv/bin/python
main=checkpoints/rl/main/tiny-llama-1.1b--to--llama-2-13b/latest.pth
little=checkpoints/rl/little/llama-68m--to--tiny-llama-1.1b/latest.pth
test -s "$main" && test -s "$little" || exit 1
unset ARP_CALIB_MAP ARP_CALIB_TRACE ARP_FIT_TRACE
base=(--eval_mode adaptive_tridecoding --protocol honest --temp 0 --seed 1234
  --little_model llama-68m --draft_model tiny-llama-1.1b --target_model llama-2-13b
  --model_source local --model_dtype bf16 --use_cuda_graph --use_rl_adapter
  --num_shots 3 --random_sample --max_tokens 128 --gamma1 16 --gamma2 16
  --small_draft_threshold 0.6 --draft_target_threshold 0.7 --transfer_top_k 300
  --edge_end_bandwidth 563 --edge_cloud_bandwidth 20 --cloud_end_bandwidth 20
  --ntt_ms_edge_cloud 50 --ntt_ms_edge_end 0.317 --batch_delay 0.05
  --min_bandwidth_mbps 2 --comm_bw_model fluid)
frozen=(--state_bw_scaling log --state_latency_scaling centi
  --main_rl_path "$main" --main_rl_best_path "$main"
  --little_rl_path "$little" --little_rl_best_path "$little" --disable_rl_update)
ARP_FIT_TRACE="$work/train.jsonl" "$py" eval/eval_gsm8k.py "${base[@]}" "${frozen[@]}" \
  --sample_seed 1234 --eval_data_num 80 --exp_name "$work/collect"
"$py" tools/fit_arp.py "$work/train.jsonl" --output "$work/model.json"
for arm in head model; do
  predictor=head
  if [[ $arm == model ]]; then predictor="$work/model.json"; fi
  "$py" eval/eval_gsm8k.py "${base[@]}" "${frozen[@]}" --arp_predictor "$predictor" \
    --sample_seed 1241 --eval_data_num 32 --exp_name "$work/$arm"
done
```

[拟合工具](../tools/fit_arp.py)不会覆盖已有文件，也不会自动切分数据。去重和切分以题目为单位；相同输入 token 序列的 `prompt_id` 相同。只使用两级各自 `reached=true` 的行：接受前缀为 1，首个拒绝为 0，其后或跳过验证的候选为 `null`。外层预测头只为新扩展的 token 打分，不为内层转发的前缀、修正或奖励 token 打分。外层如果先拒绝了转发部分，整段扩展都没有训练标签。仅诊断主级时可单独设置 `ARP_CALIB_TRACE`；它按实际传输的 q 与目标 p 记录比值，不得与拟合日志同路径。

## Qwen1.5 两级 RL 重训

[WAN20 重训与冻结对照](<arp-rl.md>)固定 v2 早停规则，只更换 Main 和 Little 两份策略。历史策略在 GSM8K `train` 的 400 题上从零训练，两级各更新 10,354 次，另用 `test` 的 32 题对照。用[专用入口](<../tools/arp_rl_experiment.py#L318-L360>)的 `train --legacy-credit` 复现，不用通用评测入口的测试题训练。不要将这次动态带宽对照与上面的固定 20 Mbps 预测器对照合并。

现在 `train` 默认使用[按实际提交量计分的两级奖励](<arp-rl.md#新训练的奖励和设备成本>)。同为 KV 长度 320 时，Orin 上 0.5B 起草一步平均 10.49 ms，4090 上 1.8B 为 5.57 ms。速度差改变的是多起草一步的成本，交给 DRA 在重训时权衡。ARP v2 预测的是**验证到达该位置时被接受的概率**，不以设备耗时为输入。保留模型对的方向和[累积早停规则](<../src/adapter.py#L152-L165>) `1 − ∏p > 阈值`，阈值越小越容易早停。更换成本文件不会改变冻结策略，也不能单凭单步耗时判定是否该跳过端侧。

`--rl_arp_summary` 让策略读取 v2 的末位分数，并增加均值、最小值、`E/(1+E)`（`E=∑ᵢ∏ⱼ≤ᵢ pⱼ`）和历史有效接受比例的指数移动平均。移动平均每个请求从 0.5 开始，验证后才更新，下一轮可见。外层只算扩展部分；如果在到达扩展前就被拒绝，该段对输出的贡献为零。这与预测器训练时剔除未到达位置的做法不同。新旧策略的状态维度不同，不能混用或相互覆盖；`cee_sd_opportunistic` 不支持此选项。

本次训练没有改变三级路径。新增 End–Cloud、Edge–Cloud 时，选路时机、提交回执和缓存追赶需要一起设计，见[协议草案](cee-routing.md)。

## 离线证据与限制

三组历史 A800 轨迹各有 80 题，3-shot、`temp=0`、`sample_seed=1234`。示例仅用前 64 题拟合，在后 16 题中已到达的候选上比较 Brier 分数（越低越好）。这里是同一批历史候选上的预测评测，特征由 CPU 用舍入到 BF16 的权重以 FP32 重算，并非线上换策略后的接受率。

| 模型组 | Little → Draft：修复后的头 → 新预测器 | Draft → Target：修复后的头 → 新预测器 |
|---|---:|---:|
| Llama | 0.3741 → 0.1805 | 0.1130 → 0.0689 |
| Qwen1.5 | 0.2423 → 0.0918 | 0.2000 → 0.0862 |
| Qwen3 | 0.2421 → 0.0894 | 0.1697 → 0.0794 |

另对 Llama 的 16 题做 CPU 反事实模拟：固定历史目标输出，重跑两级提议模型（含新分支）和冻结策略。每题重置历史和初始阈值，链路固定，重同步时给策略末行熵而非多行均值。共 2,048 个输出 token；15 题轮数减少，1 题不变。这里只比较调度，不能据此证明 GPU 输出相同、答案更准或 TPS 提升。未使用重训的摘要策略。

| 模式 | 目标验证轮数 | 输出 token/轮 | Little 提议 | Draft 新扩展 | 外层总提议 |
|---|---:|---:|---:|---:|---:|
| 历史别名初始化 | 391 | 5.24 | 700 | 2,171 | 2,900 |
| 修复后的头 | 390 | 5.25 | 670 | 2,188 | 2,909 |
| 新预测器 | 346 | 5.92 | 983 | 2,343 | 3,144 |

相对修复后的头，少了 44 轮，但多了 313 个 Little 提议、155 个 Draft 新扩展和 235 个外层待验 token。若每轮固定成本为 R，三种增量成本分别为 L、D、V，忽略其他开销时，只有 `44R > 313L + 155D + 235V` 才节省时间。举例取 L=1、D=5.7、V=0.2 毫秒，盈亏平衡约为每轮 28 毫秒。这个粗略估算没有计入预测器开销、图长度分桶、拒绝载荷等变化，不能替代设备实测。
