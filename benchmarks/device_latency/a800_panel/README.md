# A800 目标端前向采集与验证

这个包只测一张 NVIDIA A800-SXM4-80GB 上的目标模型，不运行草稿、RL、网络模拟或评测任务。没有附带实测时间、权重、原题、生成文本或登录配置。先在本地做离线检查，获得单独授权后才在独占的 A800 上运行采集。不要把单卡前向时间当作端到端吞吐。

## 不需要 GPU 的检查

在空目录解压，进入解压出的 `a800-panel`，从该目录运行以下命令。使用 Linux、Python 3.10+。校验外部提供的 ZIP 哈希后，再校验包内文件。

```bash
sha256sum -c SHA256SUMS
python -B plan.py
python -B -S test_pricing.py -v
python -B -S test_panel.py -v
```

最后一条默认跳过需要 PyTorch 的测试。若已装依赖，可额外在 CPU 上运行三个微型 BF16 模型，覆盖真实 eager 前向、回滚和 4,096 边界。测试里的构造计时不写入采集目录。

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 PANEL_TINY=1 python -B test_panel.py -v
```

建议与本地测试一致：Python 3.10、PyTorch 2.6.0+cu124、Transformers 4.57.6、Accelerate 1.12.0、safetensors 0.7.0、tokenizers 0.22.2、huggingface-hub 0.36.0、NumPy 2.2.6、tqdm 4.67.1、shortuuid 1.0.13、sentencepiece 0.2.1 及其依赖。包不含这些库。真机必须有兼容 CUDA 驱动和可用的 `nvidia-smi`，运行环境不得注入其他模块。不要改动封装的推理实现。

已有本地权重时，先用 Bash 指向三个模型目录并检查所有分片、索引与配置。三套权重共约 71 GB（十进制）；不要把权重放在解压目录。`weights` 不导入 Torch，不联网。

```bash
models=(--qwen15 /weights/Qwen1.5-7B-Chat --llama /weights/Llama-2-13b-hf --qwen3 /weights/Qwen3-14B)
python -B collector.py weights "${models[@]}"
```

## 仅在已获授权的目标机器执行

只接受明确指定的整卡 UUID。先核实租期、型号、显存、进程和空闲状态。例如在 Bash 中执行：

```bash
nvidia-smi --query-gpu=uuid,name,memory.total,memory.used,utilization.gpu --format=csv
# 由操作者设置 GPU_UUID、SMOKE_MIN、FULL_MIN；两个时限均为本次调用的硬截止分钟数。
export OMP_NUM_THREADS=1
python -Bu collector.py smoke "${models[@]}" --uuid "${GPU_UUID:?}" --minutes "${SMOKE_MIN:?}" --output ../smoke &&
python -Bu collector.py full  "${models[@]}" --uuid "${GPU_UUID:?}" --minutes "${FULL_MIN:?}" --output ../target-run
```

两个时限之和要小于剩余租期，另留下载、验收和关机时间。程序到时只结束自身，**不退租、不关机**。不采用固定耗时承诺。首次在同机运行 `smoke`：逐模型校验 SHA-256、参数名、BF16、SDPA 和设备，试跑 eager、静态容量 768 和 4,096，检查回滚后变更后缀确实改变 logits、原后缀可复现，覆盖大输入并检查 Graph 回放。冒烟没有正式样本。`full` 在每个容量内也会先做路径检查。脚本不修改其他进程；GPU 繁忙、温度达 85°C、出现其他计算 PID、容器无法核对进程身份或运行标识不匹配时应停止并排查，不要绕过检查。

全量输出必须位于包外、独占、支持文件锁和硬链接的本地文件系统。新目录须为空。每块至多 96 个形状，或一个留出请求的 3 遍检测，写入后核对 SHA-256。中断后用相同包、GPU、驱动和运行环境，重新核实空闲状态与预算后重复 `full`。只跳过内容和身份都通过复核的完整块，不拼接不同运行环境；残留的 `.pending-*` 不作为有效结果。程序不自动修复不一致的文件。完整采集回执只证明块齐全，不证明精度合格。

## 范围和计时口径

- 三套目标：Qwen1.5-7B-Chat（Qwen2）、Llama-2-13B、Qwen3-14B。单请求、batch 1、BF16、SDPA、温度 0、完整输出词表、不索取隐藏态。直接调用封装的 `KVCacheModel.forward_context`，按固定种子生成合法 token；验证的是形状与计时，不评文本质量。
- 价格键 `(family, cap, kv, q, K)`：`kv` 是前向前已缓存的真实长度；`kv=0` 为预填，此时 `q=K` 为完整输入宽度。`cap=0` 为 DynamicCache eager，预填最长 4,096，解码 `q=K`。`cap>0` 是实际 StaticCache 容量，512 到 4,096 每 256 一档；预填走静态缓存上的 eager 且 `q<cap`，解码需实际回放。逻辑 `q=1…64`，物理宽度分别取单步 1 或不小于 q 的最小档 4/8/16/24/32/40/48/64。要求 `kv+K` 不越界，前进量是 `q` 而非 `K`。**静态回退到 eager 的调用不适用此表**。动态模式的历史缓冲预留 4,096，未计冷启动扩容。
- 每模型 8,540 种形状，三模型共 25,620 种。共 29,016 次网格预热，133,182 次正式网格计时。对最常见的 eager q=4，在 KV 为 1 至 768 时逐点采样。按此设计，已知访次中 83,424 次能直接查表，18,065 次可在同一曲线上插值，不必外推。预填每点 3 次，常用小宽度 7 次、其他验证 5 次。每次前后同步，记录主机墙钟纳秒和 CUDA Event 毫秒，均包含生产前向内的历史写入与后处理；两种时钟不能相加。首个短预填（静态含捕图）另记，外部准备前缀、显式重置及回滚不计入价格；留出请求单独记录控制时间。计时后检查缓存端点、实际回放宽度、末行 logits 和贪心输出。
- 覆盖表基于 33 组已知形状，共 101,489 次前向。SpecEdge L/M 三模型三任务共 18 组、85,912 次；其余 15 组是历史 GSM8K 的 CEE、静态三层、DSD、TK-SLT 与 CUHLM，共 15,577 次。不是这些方法所有任务的完整实测。每组按预填长度选短、中、长 3 个完整请求，99 条共 4,318 步，另行测 3 遍。全量频数包含这些形状，但任何留出计时都不会进入定价表。
- 另有 48 组长上下文、宽度和回滚的合成检查，3 组 γ=8 边界检查，共 3,321 次独立前向。新 DSSD 用 Little，旧记录只给出了拒绝标记，没有逐轮接受长度，无法唯一恢复回滚位置。**不使用旧 Middle 轨迹，也不将边界测试标为 DSSD 真轨迹验收**。

## 独立验收与离线调用

保留整个输出目录，拷回后可在 CPU 上用同一包重算。独立验收不依赖采集进程或显卡。

```bash
python -B -S verify.py ../target-run
```

校验器从原始块重建均值，拒绝错误版本、错位块、回放失败、缺尾、重复、异常时间及越界。预填只沿输入长度插值；验证只沿 KV 长度插值，不跨模型、容量、逻辑宽度或物理档。核对全量频数中每个形状都可定价，报告直接命中和插值次数。对每条请求先平均三次独立测得的前向总耗时，组内再求和，用 `abs(预测总和−实测总和)/实测总和` 验收。**84 组各自的同步墙钟误差都必须 ≤5%**；另报逐请求误差和 CUDA Event 对照，不要求每一步都在 5% 内。

完整结果含原始块、环境、完整性清单、`trials.csv` 和 `validation.json`。只有通过才生成 `prices.csv`。若超限，保留原始目录和失败组，先查噪声及分档，再另定加密采样计划，用新的独立请求验证；不要把失败请求当训练样本再原样验收。校验和用于发现损坏，不是防伪签名。

```python
from pathlib import Path
from verify import verify
book = verify(Path('../target-run'))  # 失败抛出异常，不返回价格
ms = book.price('qwen3', 0, 391, 4, 4)             # eager 验证
ms2 = book.price('qwen3', 768, 391, 3, 4)          # 实际 4 档图
ms3 = book.price('llama', 0, 0, 370, 370, clock='stream_ms')
```

以后可在相同目标、硬件与运行条件下更换算法轨迹、通信参数、数据集或 γ。要有逐轮真实的缓存长度、候选数和调用路径；缺失时不能从通信字节猜回滚。换模型、硬件、精度、批量、运行库、图策略或超出范围，需要另行校准。此表不包含排队、传输、边端模型、调度和等待时间。
