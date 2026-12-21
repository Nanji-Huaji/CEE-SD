# 共享服务回放

模拟器用已记录的候选和设备前向耗时，回放多个请求如何争用边缘 GPU、云端 GPU 和链路。要追踪单个请求，可以从 [轨迹校验](traces.py) 开始，沿着 [协议与消息](protocol.py)、[事件队列](engine.py)、[设备计价](pricing.py) 看到 [统计与输出](experiment.py)。报告中的系统吞吐和延迟来自离线回放，设备实测的范围见各报告。

## 从仓库根目录运行

在已安装项目依赖的 Python 环境中，先用合成请求检查调度和通信。这一步无需下载模型或实验归档。

```sh
python -m simulator --help
python -m pytest -q -rs test/test_serving.py test/test_serving_traces.py
```

已有[架构对照](../docs/ce-arch.md)原始轨迹时，可以比较 1 人和 3 人并发。输出目录须尚未创建。

```sh
python -m simulator \
  --raw experiments/exp/ce_arch_20261217/runs/trial-02/raw \
  --policies validated --temps 0.8 --users 1 3 \
  --warmup 0 --requests 6 --out experiments/exp/serving-smoke
```

先看 `summary.csv` 的系统指标，再按 `case` 对照 `requests.csv` 的逐请求记录。`run.json` 保存设置和输入摘要。默认按单请求前向计价，使用 `--batch` 开启多请求组批时需要用 `--lut` 提供覆盖相应批量的实测表。

## 按问题查找实验

| 问题 | 实验和结果 |
| --- | --- |
| 排队与连续组批如何改变架构比较？ | [共享服务](../docs/shared-serving.md) |
| 每轮起草多长，何时送云？ | [窗口计划](../docs/adaptive-windows.md) · [窗口结果](../docs/window-results.md) · [RL 优化空间](../docs/window-headroom.md) · [ARP 与排队反馈](../docs/arp-window-rl.md) |
| 多写一枚能否抵消等待，换题后是否成立？ | [单步收益](../docs/send-value.md) · [多步前瞻与路由](../docs/marginal-routes.md) · [独立题复核](../docs/confirm-routes.md) |
| Edge 何时接管 Little 的候选？ | [到达与等待](../docs/little-race.md) · [动态负载](../docs/drift.md) · [续写计价](../docs/edge-next.md) · [批次与续额](../docs/slots.md) |
| 相同请求下如何比较策略？ | [批次策略对照](../docs/baselines.md) · [同题基线](../docs/peers.md) · [跨轮起草](../docs/cross-round.md) |
| 哪些请求值得经过 Spark？ | [先验证再续写](../docs/verify-first.md) · [绕过 Edge](../docs/bypass.md) · [Orin 与 Surface](../docs/terminal-trace.md) · [iQOO](../docs/iqoo-terminal.md) |
| 共享 Spark 能承受多少负载？ | [混合终端准入](../docs/shared-edge.md) · [持续负载与替代部署](../docs/overnight-edge.md) |

## 复现需要哪些本地文件

报告中指向 `experiments/` 的链接依赖本地复算包。Git 忽略这个目录。复算时按报告中的相对路径放置相应的脚本、轨迹和计价表。仅有源码时，依赖这些归档的集成测试会跳过。漂移、续写和批次调度测试可用[合成输入](../test/drift_fixtures.py)检查调度规则，复核实测结果仍需原始输入。

[同题对照测试](../test/test_peer_replay.py)还会调用仓库的实际解码循环。运行这部分测试前，需按仓库锁定版本初始化 `src/SpecDec_pp` 子模块。
