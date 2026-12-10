"""Build a compact Chinese view; local controls must not enter the WAN ranking."""

import csv, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
refs = {
    (r["family"], r["method"].replace("_", "-")): r
    for r in csv.DictReader((HERE / "hardware_reference.csv").open())
    if r["dataset"] == "gsm8k"
}
w = csv.writer(sys.stdout, lineterminator="\n")
w.writerow(
    [
        "模型族",
        "情景（端/边/云）",
        "方法",
        "小模型设备（适用时）",
        "中模型设备（适用时）",
        "目标模型设备",
        "题数",
        "口径",
        "生成token",
        "计算吞吐_tok_s",
        "计算秒每题",
        "固定协议吞吐_tok_s",
        "协议秒每题",
        "不扣原设备前向的协议敏感性_tok_s",
        "未测宽度按串行处理的协议敏感性_tok_s",
        "A800参考单卡同步tok_s",
        "外推到KV标定范围外的迁移调用占比",
        "前向形状依据",
    ]
)
models = {"llama": "Llama", "qwen15": "Qwen1.5", "qwen3": "Qwen3"}
boards = {"orin": "Orin", "4060": "4060 Laptop", "4090": "桌面4090"}
for r in csv.DictReader((HERE / "anchored/tables/estimates.csv").open()):
    if r["scope"] != "full80":
        continue
    fam, m = r["family"], r["method"]
    ref = refs[fam, m]
    local = m in ("ar", "sd")
    tok = int(r["output_tokens"])
    n = int(r["n"])
    ct = float(r["conditional_compute_tps"])
    pt = float(r["conditional_native_protocol_tps"])
    assert n == 80 and int(ref["tokens"]) == tok
    if not local:
        assert pt <= float(ref["fixed_A800_trace_zero_compute_ceiling_tok_s"])
    else:
        assert abs(ct - float(ref["a800_measured_sync_tok_s"])) < 1e-7
    w.writerow(
        [
            models[fam],
            f"{boards[r['small_board']]} / {boards[r['middle_board']]} / A800",
            m.upper().replace("CEE", "CEE-SD"),
            boards[r["small_board"]]
            if m in ("cee", "static", "dsd", "tk-slt", "cuhlm")
            else "—",
            boards[r["middle_board"]]
            if m in ("cee", "static", "dssd")
            else ("A800" if m == "sd" else "—"),
            "A800",
            n,
            "本地A800实测；不列入WAN排名" if local else "固定路径粗估；非部署实测",
            tok,
            round(ct, 4),
            round(tok / n / ct, 5),
            "" if local else round(pt, 4),
            "" if local else round(tok / n / pt, 5),
            "" if local else round(float(r["no_old_credit_native_protocol_tps"]), 4),
            "" if local else round(float(r["width_stress_native_protocol_tps"]), 4),
            round(float(ref["a800_measured_sync_tok_s"]), 4),
            ""
            if local
            else round(float(r["out_of_kv_grid_calls"]) / float(r["moved_calls"]), 4),
            "无需外推"
            if local
            else (
                "79个暖题形状；按80题角色调用数折算"
                if m in ("cee", "static")
                else "7个暖题形状；按80题角色调用数折算"
            ),
        ]
    )
