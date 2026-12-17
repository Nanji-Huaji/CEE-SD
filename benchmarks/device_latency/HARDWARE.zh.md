# 已有设备数据与实测范围

表中指向 `experiments/` 的报告需要本地实验归档；[同卡参考表](hardware_reference.csv)随仓库提供。

| 用途 | 硬件与已实跑范围 | 口径与限制 |
| --- | --- | --- |
| 端 | [Jetson AGX Orin Developer Kit](../../experiments/edge_device_model/latency_atlas/ORIN_RESULTS.md)：约 61 GiB 共享内存，以 BF16 运行 Llama-68M；覆盖 64、160、320 token 三种长度的预填充、缓存单步、多位置验证前向及起草。 | 另有 [Qwen3-0.6B 在 3 个源请求的 15 个端侧检查点上的实测](../../experiments/edge_device_model/live_collection_20261211/orin_qwen3_repair_1856/collected/v2/graph/verified.json)，含真实起草块，不是三机整请求计时。尚无此处可引用的 Qwen1.5-0.5B 端侧标定。 |
| 端 | [Surface Pro 7，Core i5-1035G4](../../experiments/edge_device_model/surface_cpu68/README.zh.md)：CPU 以 4 线程、FP32 运行；[同机 Intel Iris Plus Graphics G4](../../experiments/edge_device_model/surface_igpu68/REPORT.zh.md) 另有 Vulkan/F32 记录。两者都测过 Llama-68M 在终端上的运行。 | 两个后端在同一台机器上。它们与 A800 的 BF16/top-64 缓存实现不同，不能把耗时差异完全归因于芯片性能。 |
| 端或边 | [RTX 4060 Laptop，8 GB，作为终端](../../experiments/edge_device_model/end_little_4060/REPORT.md)：Llama-68M、Qwen1.5-0.5B-Chat、Qwen3-0.6B；[作为边缘设备](../../experiments/edge_device_model/4060_expansion/REPORT.md)：TinyLlama-1.1B、Qwen1.5-1.8B-Chat、Qwen3-1.7B。 | 历史标定均单独加载一个模型，未验证两个模型能否同时常驻显存。Qwen1.5-1.8B-Chat 在标准配置下缺少 448 token 的计时。 |
| 边 | [桌面 RTX 4090，24 GB](../../experiments/edge_device_model/REPORT.md)：TinyLlama-1.1B、Qwen1.5-1.8B-Chat 和 Qwen3-1.7B 均已标定。另有[双 RTX 4090 实验](../../experiments/4090_runs/REPORT.md)，从同一台四卡服务器中取两张卡，分别放置承担起草、中间验证和目标验证的 Qwen1.5 模型。 | 计时归入模型实际承担的角色，与显卡是否租用无关。双卡实验在同一台服务器上完成，不是终端、边缘设备、云服务器分别运行的三机实验。 |
| 云目标/同卡参考 | [A800-SXM4-80GB](../../experiments/edge_device_model/a800_qwen/release/report/REPORT.zh.md)：每种方法在单卡上运行，目标模型分别为 Llama-2-13B、Qwen1.5-7B-Chat、Qwen3-14B。Llama、Qwen1.5 和 Qwen3 在 GSM8K 上各有八种方法的记录；Llama 另有 [HumanEval 上八种方法的生成与计时记录](../../experiments/edge_device_model/a800_gap/release/accepted/REPORT.zh.md)。 | GPU 计算是真实计时；协议耗时另外计入模拟的广域网传输与排队，不含实际部署环境中的网络服务时延。 |
| 云目标/历史参考 | [RTX A6000，约 48 GB，四卡节点](../../experiments/paper_dispatch/wan20-ceesd-n80/RESULTS.md)：每项实验仅用一张卡，三个模型族均有历史记录。在 20 Mbps 的模拟广域网条件下，CEE-SD 重新执行了解码；DSSD、DSD、TK-SLT、CUHLM 根据已有 GPU 轨迹重算通信开销。 | 各项实验独立运行，不是四卡并行处理同一请求。CPU 上的通信重算不是新的 GPU 计时。文档中的 A100 报价仅作成本参考，没有对应的 A100 实跑计时。 |
| 两机功能核对 | [服务器 CPU → RTX 4060 Laptop → 服务器 CPU](../../experiments/edge_device_model/4060_expansion/REPORT.md#L21-L29)：Llama-68M 起草，TinyLlama-1.1B 在笔记本上运行，Llama-2-7B 验证；两道短题共六个请求。 | 目标模型是 7B，不是 13B。约 407 ms 是包含文件中继与轮询的请求回转时间，不是纯网络 RTT 或线上请求时延。 |

[当前主分析](README.md)固定为 Jetson AGX Orin（端，Little）、桌面 RTX 4090（边，Middle）和 A800（云，Target）。`main20` 中只有 CEE-SD 用中模型。DSD、DSSD、TK-SLT、CUHLM 都直接以 Orin 的 Little 起草；不添加 4090 计算或额外中转。Llama 与 Qwen3 可作有限标定下的条件估计，Qwen1.5 缺 Orin 0.5B 标定，不能借用 4060 或别的模型。下方历史表中用中模型起草的 DSSD 只作归档，不能用来排名；最新的 [45 条单卡对照](anchored/main20_inputs.csv) 已替换所有九条旧 DSSD。

## 同卡对照与上限

[全部同卡参考 CSV](hardware_reference.csv) 收录 32 条 A800 记录，每条对应 80 道题的无插桩运行：Llama、Qwen1.5 和 Qwen3 在 GSM8K 上各有八种方法，Llama 在 HumanEval 上另有八种方法。表中分别给出单卡同步解码速度与协议速度。对分布式方法，另列固定原有通信和排队时间、把计算耗时设为零时的理论吞吐上限：`实际输出 token 数 /（原模拟通信秒数 + 原模拟排队秒数）`。该值只表示这一串行协议下的上限，不是部署吞吐预测。AR 与本地 SD 的单卡实测不含广域网开销；其原协议仍可能按目标调用计入模拟排队，不能将两种口径混用于排名。

A6000 对照涵盖 24 组与表中模型族、任务和方法匹配的条件：4 项 CEE-SD 在 20 Mbps 模拟广域网条件下重新运行；16 项来自 DSSD、DSD、TK-SLT 和 CUHLM 的通信重算；另有 4 项 Static 沿用 46 Mbps 下的原生轨迹，将广域网带宽改为 20 Mbps，保留原有的终端与边缘设备之间的通信、排队和计算开销。Static 重算先核对源文件哈希、原带宽下的广域网耗时及传输字节数，再替换广域网耗时。同卡实验与跨机部署的环境不同，历史运行与当前运行的输出路径也可能不同。A6000 上的 AR 与本地 SD 暂无同口径数值。

复算方式：在仓库根目录执行 `CUDA_VISIBLE_DEVICES='' .venv/bin/python -B benchmarks/device_latency/references.py`。[复算脚本](references.py)不访问远端，也不载入模型；其标准输出应与[同卡参考 CSV](hardware_reference.csv) 逐字节一致。
