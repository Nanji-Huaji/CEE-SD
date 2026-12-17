# 2026-12-13 SpecEdge 单请求补实验

[离线包](<specedge-wan20-orin.zip>)含 18 组逐轮数据、复算脚本和测试，不含模型权重、提示正文、回答正文或原始 token ID。SHA-256：`3ad6b258f1cfd9108551674e7a6da88cac690a96c7c38f971337cbda40bc86ea`。

[资源对照](<comparison.csv>) · [完整报告](<../../../../experiments/edge_device_model/specedge_20261213/report/README.md>) · [异构计时口径](<../../../../experiments/edge_device_model/specedge_20261213/repricing.md>)

已补齐 Qwen1.5-L 的三项 Orin 草稿计时，18 组均可复算。解压后运行 `python3 -B check_orin_q15.py` 核对新增三组。另保留[补测前的历史包](<specedge-wan20.zip>)。
