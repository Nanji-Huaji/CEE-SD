"""Compact main20 view, readable from a checkout without the raw device archive."""

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = {"llama": "Llama", "qwen15": "Qwen1.5", "qwen3": "Qwen3"}
TASKS = {"gsm8k": "GSM8K", "mt": "MT-Bench", "he": "HumanEval"}
STATUS = {
    "conditional": "条件估算，非三机实测",
    "conditional_cross_task": "跨任务形状外推，非三机实测",
    "missing_orin_0.5B": "缺 Orin 0.5B 标定，未估值",
}


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "模型族",
            "任务",
            "方法",
            "小模型设备",
            "中模型设备",
            "目标设备",
            "题数",
            "有效生成数",
            "口径",
            "异构WAN20_tok_s",
            "异构计算_tok_s",
            "三维Pareto前沿",
            "WAN字节每token",
            "估算GFLOP每token",
            "A800参考WAN20_tok_s",
            "A800参考同步_tok_s",
            "生成token",
            "不扣旧前向WAN20_tok_s",
            "宽度串行WAN20_tok_s",
            "形状参考KV截断占比",
            "宽度代理占比",
            "通信记账",
            "形状依据",
        ]
    )
    with (HERE / "main20/estimates.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 45:
        raise ValueError("Incomplete main20")
    for r in rows:
        numbers = [
            (int(r[k]) if k == "tokens" else round(float(r[k]), 4)) if r[k] else ""
            for k in (
                "wan_B_per_tok",
                "est_GFLOP_per_token",
                "a800_wan20_tok_s",
                "a800_sync_tok_s",
                "tokens",
                "no_credit_tok_s",
                "width_stress_tok_s",
                "clipped_share",
                "width_proxy_share",
            )
        ]
        speed = [
            round(float(r[k]), 4) if r[k] else ""
            for k in ("wan20_tok_s", "compute_tok_s")
        ]
        writer.writerow(
            [
                MODELS[r["family"]],
                TASKS[r["task"]],
                r["method"].upper().replace("CEE", "CEE-SD"),
                r["little_board"],
                r["middle_board"] or "—",
                r["target_board"],
                80,
                r["decodes"],
                STATUS[r["status"]],
                *speed,
                {"True": "是", "False": "否", "": ""}[r["frontier_3d"]],
                *numbers,
                r["accounting"],
                r["shape_source"],
            ]
        )


if __name__ == "__main__":
    main()
