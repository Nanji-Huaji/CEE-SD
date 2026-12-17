# WAN20 下三条固定起草路径的对照

各级窗口固定为 5 时，**三级路径的模拟端到端吞吐最高，End–Cloud 平均早 51.6 ms 提交首批 token**。后续的[窗口扫描与首轮换路对照](<cee-phase1-wan20.md>)另测了扩大短路径窗口和首轮 End–Cloud 切回三级的效果。两次硬件和计费不同，请在各自实验内比较。

本次在同一张 RTX 4090 上实际运行三条贪心路径，网络与排队由模拟器计费。未训练路由策略，也未启用 ARP 或 RL。[训练奖励修正](<arp-rl.md#完整通信成本归因>)另用两道训练题核验，不参与下表。这里的设备、计时范围和策略与[此前的冻结对照](<arp-rl.md#冻结评测>)不同，不能把两张表的差值解释为改奖励后的收益。

## 吞吐和首批提交

使用同一批 32 道 GSM8K 测试题，三条路径各跑两遍，共 192 次解码。表中计数为每遍总计，耗时为两遍平均；吞吐用总输出 token 数除以总时间。每条路径每遍都生成 4,096 个 token。[逐题记录](<cee-routes-wan20.json#L476-L1163>)保留题号、轮数、两遍模拟秒数和同题输出分组。

| 指标 | 三级 Full | End–Cloud | Edge–Cloud |
|---|---:|---:|---:|
| 模拟端到端吞吐（token/s） | 27.28 | 26.08 | 25.19 |
| 本地同步解码吞吐（token/s） | 64.87 | 96.43 | 77.07 |
| 平均首次提交（ms） | 248.1 | 196.6 | 207.1 |
| 云端验证轮数 | 860 | 1,136 | 1,085 |
| 每轮实际提交 token | 4.76 | 3.61 | 3.78 |
| 云端接受数 / 候选数 | 3,349 / 7,704 | 3,011 / 5,680 | 3,063 / 5,425 |
| 云端发生拒绝的轮数 | 694 | 747 | 646 |
| 端边双向字节 | 249,024 | 307,216 | 124,492 |
| 边云双向字节 | 340,776 | 307,216 | 283,854 |
| CUDA 事件计时（秒） | 63.143 | 42.473 | 53.147 |
| 端边通信（秒） | 0.286 | 0.375 | 0.356 |
| 边云通信，含网络延迟（秒） | 43.699 | 57.410 | 54.846 |
| 云端排队（秒） | 43.000 | 56.800 | 54.250 |
| 模拟总耗时（秒） | 150.128 | 157.058 | 162.599 |

相对 Full，End–Cloud 的模拟吞吐变化为 −4.41%，按题配对的 95% 区间为 [−9.00%, +0.21%]，尚不能排除两者持平。Edge–Cloud 为 −7.67% [−11.20%, −4.27%]。本地同步吞吐则分别提高了 48.66% 和 18.81%。[配对重采样](<../tools/arp_gpu_report.py#L107-L132>)保留同一题的全部路径和重复，种子 1234，抽样 10,000 次。区间不涵盖设备、轨迹或运行顺序的系统性差异。

### 轮数比字节数更影响耗时

每轮云端验证固定计入 50 ms 边云延迟和 50 ms 排队，另计载荷发送、端边通信和计算。End–Cloud 节省了 20.67 秒计算时间，但多验证了 276 轮，仅两项固定等待就增加 27.60 秒。Edge–Cloud 节省了 10.00 秒计算时间，多出的 225 轮增加 22.50 秒等待。三路边云纯发送时间仅为 0.699、0.610、0.596 秒。在这组设置下，减少传输字节不足以弥补多出的轮次。

如果**只调整每轮排队时间** `q`，可以用 `T(q) = 表中总耗时 + 轮数 × (q − 0.05)` 重算秒数。在全部 32 题上，End–Cloud 与 Full 的交点为 24.89 ms/轮；低于它时 End–Cloud 的平均吞吐更高。Edge–Cloud 即使不排队仍比 Full 多用 1.22 秒。这是保留原始解码、带宽轨迹和网络延迟的[离线估算](<cee-routes-wan20.json#L271-L281>)，不是在线选路阈值。改变网络延迟会移动带宽轨迹的时钟，不能用同一个公式。

### 候选预算的区别

三路都用 Qwen1.5-Chat，7B 负责最终验证。[固定路径实现](<../tools/cee_routes.py#L19-L73>)只运行当轮需要的模型，不用 `gamma=0` 模拟跳级。各起草阶段的窗口均为 5，**给云端的总候选数并不相等**。

- Full：0.5B 先提议 5 个，1.8B 接受连续前缀、修正或补 1 个，再续写 5 个。内层接受 2,544 / 4,300 个，云端每轮看到 6–11 个，平均 8.96 个。
- End–Cloud：0.5B 直接向 7B 提议 5 个，1.8B 不运行。边缘仍双向转发，不能免去其中一条链路。
- Edge–Cloud：1.8B 从已确认的前缀向 7B 提议 5 个，0.5B 不运行。终端没有这段草稿，必须收到全部新增的已提交 ID。

三路云端接受比例依次为 43.47%、53.01%、56.46%。分母包含首个拒绝点以后的未通过候选。Full 虽然比例较低，每轮仍推进得更远。遇到 EOS 或长度上限时，最后一轮实际提交数可能小于接受数加一。当前数据不能把窗口变短的影响与少运行一个模型的影响分开。

## 输出与独立回放

同一路径两遍的 token、每轮计数和判题结果完全一致。三路均答对同样的 5 题，全部 32 题都触及 128 token 上限，不宜据此判断完整解题质量。Full 与 End–Cloud 有 25 题逐 token 一致，Full 与 Edge–Cloud 有 29 题，两个短路径有 28 题。三路共同一致 25 题。

[计时结束后](<../tools/cee_route_experiment.py#L68-L79>)检查了 24,576 个输出 ID，它们都等于**各自路径**对应位置的 7B `argmax`。这不能保证不同分块产生相同的 `argmax`。为排查另外 7 题，在独立进程只加载 7B，做了[逐轮回放](<../tools/cee_route_audit.py#L23-L96>)：

1. 每次都重置序列状态，保留原先各轮输入长度、提交数和回滚位置，只喂入已确认的历史。把未保留的候选全部替换成 ID 0，再全部换成 ID 1。两组各复现了第一遍全部 12,288 个输出 ID，无需两个起草模型或原始拒绝草稿。
2. 对每道分叉题，再截到首次分叉之前；各路只用相同的真实前缀，分叉位置及之后均为占位符，仍能复现每一路的首异 token 和前两名 logit 差。7 题的差值都不超过 0.125，其中 6 题至少有一路并列第一。
3. 将同一个前缀一次性重新预填。以测试索引 757 为例，前 12 个输出相同，第 13 个位置 Full 和 Edge–Cloud 选择 1447（差 0），End–Cloud 选择 3019（差 0.125）；一次性预填选择 3019。其余各题的结果见[首异位置与分数](<cee-routes-wan20.json#L311-L465>)，位置从 0 开始。

在当前 BF16、SDPA 和 CUDA Graph 配置下，只改变验证的分块历史就能复现分叉。没有观察到更换被拒绝的草稿或交换运行顺序改变输出。这不定位到某个具体算子，也不能排除所有缓存问题。单次预填只是另一种分块，不是全精度参考。未来验证切换时，应分别检查已提交 ID、缓存是否对应正确前缀、当轮云端的实际 `argmax` 和不同分块的数值差异。

### 同输出子集上的选路空间

在三路输出相同的 25 题上，固定三路的模拟吞吐依次为 26.39、25.81、24.67 token/s。若事后对每题选取两遍平均时间最短的一条路径，并且整题不再换路，Full、End–Cloud、Edge–Cloud 分别胜出 14、8、3 题。总时间从固定 Full 的 121.24 秒降至 115.17 秒，吞吐达到 27.78 token/s（+5.27%）。只在 Full 与 End–Cloud 中选，已经能达到 +4.71%；再加入 Edge–Cloud 只省了 0.61 秒。

这是[同输出子集上的事后估计](<cee-routes-wan20.json#L282-L297>)。选题和选路都用到了事后信息，没计选路成本，且 3 题贡献了约 63.5% 的节省。它只给出这批样本中每题固定一条路径的理想结果，不是可部署收益，也不是逐轮选路的上界。只看这 25 题，排队交点也从 24.89 变成 36.40 ms。全 32 题存在不同续写，因此 `request_oracle` 留空。

## 计时与通信口径

[题单](<../tools/arp_rl_experiment.py#L57-L84>)与此前 WAN20 冻结评测相同，测试抽样种子 1242，3-shot、贪心、种子 1234。三模型同卡，历史容量 608。先用不计分的一题预热全部路径，再按题运行 Full → End–Cloud → Edge–Cloud，第二遍顺序相反。End–Cloud 始终居中；换序不能消除全部顺序效应。各次请求从空缓存开始，未启用预测头、提前停止或策略更新。

[本地时间](<../tools/cee_route_experiment.py#L48-L88>)是同步前后的墙钟差。模拟总耗时将 CUDA 事件区间、两段通信和排队相加，不再加一次本地墙钟。首次提交从开始处理提示计到云端首批确认，含第一轮通信和排队；并非客户端首字实测。模型加载、缓存获取、输出审计、判题和网络回放不计入解码计时。没有跨机传输、并行重叠或动态切换。

端边链路为 563 Mbps、0.317 ms。边云使用 `main20` 的 `fluid` 回放，带宽下限 2 Mbps。`static` 指采集场景，不是恒定速率。[带宽轨迹](<../data/sigcomm-5gmemu-5g-mmWave-uplink-data/throughput/static/5g/away_p1.list>)第 6 段有 145 个采样点，每个 0.2 秒，缩放后全段均值约 20 Mbps。每题从头开始，首点 2 Mbps，前 7 点均值约 8.86 Mbps。只有边云发送和网络延迟推进[轨迹时钟](<../src/communication.py#L610-L655>)。

[主表计费](<../tools/cee_route_cost.py#L48-L64>)沿用 `honest` 的按轮合并方式，统一按 BF16 概率和固定 k=32 计费。端边提示独立计一次，边云提示并入首轮。提示与 ID 按 8 B/个。一次含 `m` 个候选的交换计 `10m + 12` B；有拒绝则额外计 `4k + 2 + 6 + 2k = 200` B。Full 在边云另计内层转发 ID，在端边计内层交换和 12 B 的最终下行。End–Cloud 两段都计完整交换，Edge–Cloud 端边每轮计 `4 + 8 × 提交数` B。

这是一份统一预算，不是可逐字节部署的协议。Full 沿用的末次下行不保证终端能重建所有新增 ID；原生实现的首轮概率也可能升为 FP32。[预热对照](<cee-routes-wan20.json#L299-L310>)中，Full 与原生 `tridecoding` 的输出、32 轮验证和两级候选及接受总数一致；边云均为 12,010 B，端边统一预算 9,704 B，原生 9,780 B，相差 76 B。

两项[敏感性检查](<cee-routes-wan20.json#L236-L270>)只回放账单，不重算模型时间：

- 三路都改用[只发 ID 的贪心协议](<../tools/cee_route_cost.py#L67-L82>)，每帧 16 B 控制头，假设串行可靠有序、无需重试。Full 和 Edge–Cloud 向终端发送完整提交增量。模拟吞吐依次为 27.32、26.11、25.21 token/s。
- 保留主表报文，各题使用不同的起始采样点 `(37 × 题序 + 11) mod 145`，题序从 0 开始，同题三路相同。模拟吞吐依次为 27.38、26.16、25.26 token/s。

## 复现

从仓库根目录执行，需本地 Qwen1.5-Chat 三模型、GSM8K 缓存、带宽轨迹和一张空闲且显存足够的 GPU。实测 RTX 4090、Python 3.10.12、PyTorch 2.6.0+cu124、Transformers 4.57.6，峰值预留 22,128 MiB。[参数和 SHA-256](<cee-routes-wan20.json#L1281-L1418>)包含原始结果、关键源码与权重。v3 权重仅核对未被修改，未用于固定路径。

```bash
set -eu
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID MODEL_SERIES_NAME=qwen15
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset ARP_FIT_TRACE ARP_CALIB_TRACE ARP_CALIB_MAP RL_ACTION_TRACE RL_REWARD_TRACE COMM_TRACE
out=$(mktemp -d ./cee-wan20.XXXXXXXX)
.venv/bin/python -Bu tools/cee_route_experiment.py --out "$out/routes"
.venv/bin/python -Bu tools/cee_route_audit.py --root "$out/routes" --out "$out/audit"
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B tools/cee_route_report.py "$out/routes" > "$out/report.json"
```

[报告入口](<../tools/cee_route_report.py#L206-L251>)也可直接读取已有的原始结果目录，在 CPU 上重算主表、配对区间与敏感性分析。回放结果单独输出，需核对其 `rows_sha256` 与原始逐题文件相符。[归档汇总](<cee-routes-wan20.json>)另附回放、预热、逐题计时、训练核验和环境信息，计时与输出路径变化都会改变文件摘要。

[两题训练核验](<cee-routes-wan20.json#L1164-L1280>)比较旧版回复前计费与 `full_mixed`，两者均使用旧单价，不是[当前默认的异构奖励](<arp-rl.md#新训练的奖励和设备成本>)。另需两份接受预测头和 ARP v2 配置。沿用上面的环境和新建输出目录，在两个独立进程分别运行。先校验完整题单，再只保留预热和前两道训练题，避免启动完整的 400 题训练：

```bash
for arm in smoke legacy; do
  .venv/bin/python -Bu - "$arm" "$out/$arm" <<'PY'
import sys
import tools.arp_rl_experiment as experiment

arm, dest = sys.argv[1:]
original = experiment.prompts

def first_two(task):
    rows, splits = original(task)
    assert [r[0] for r in rows[:3]] == ['warmup', 'train', 'train']
    return rows[:3], splits[:3]

experiment.prompts = first_two
flag = '--legacy-round-credit' if arm == 'smoke' else '--legacy-credit'
sys.argv = ['smoke', 'train', '--out', dest, flag]
experiment.main()
PY
done
```

两次训练从相同的初始种子开始，输出各自的临时权重，不作部署。可用[训练检查函数](<../tools/arp_rl_report.py#L142-L210>)逐题检查通信与更新次数。结果仅说明完整账单能正确分给相应动作，并非一次重训后的吞吐对照。

[后续实验](<cee-phase1-wan20.md#L24-L39>)已按[切换协议草案](<cee-routing.md#轮次与提交>)测完六种有向切换：只在云端提交后换路，两端均保留提交记录，不重传历史 ID，计入缓存补算和控制消息。先用新题检验简单规则能否超过调整过窗口的固定路径，再考虑训练逐轮选路策略。
