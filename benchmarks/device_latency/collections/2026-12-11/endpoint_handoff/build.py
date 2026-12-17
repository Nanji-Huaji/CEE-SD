"""Internal reproducibility only. Read the pinned local archived evidence, never probe devices.
Public verification uses only the independent verify.py and the data-only ZIP, not this tool.
"""

import argparse, hashlib, json, os, re, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __package__:
    from . import admission_rows, orin_rows, verify as v
else:
    sys.path.insert(0, str(HERE))
    import verify as v
    import admission_rows, orin_rows

C = HERE.parent
LIVE = C.parents[3] / "experiments/edge_device_model/live_collection_20261211"
EFILE = "edge-evidence-20261211.json"
E_SHA = "91bc2b86a0062c97be344bb6cff7db19cf91d31894b7584550c731dd0fb85845"
E_CODE_SHA = "4bb623a1138898b96890388d6a7187a931cab746ebfb2c589fb4804dfd9c61fa"
D_POLICY = {
    "4090_idle_window": (
        "water4090_round3_dispatch/README.zh.md",
        "e21ffbfb3fff9c83564feecd8f5de38209c6b1d0cbb419458911f0e5697d3e1a",
    ),
    "4060_shared_preflight": (
        "laptop4060_shared_preflight/README.zh.md",
        "39ee430d05ee8ad5da77b9f7a1c428b19709d17ac6a7802b066351858f4dd4c4",
    ),
    "4060_running_attribution": (
        "laptop4060_runtime_attribution/README.zh.md",
        "a21bed9bf80fb0faa787d62968ee37b981c1dc8ba3ac8f7e2da92a31c6c3a890",
    ),
    "4060_native_windows_guard_status": (
        "laptop4060_windows_child_qa/README.zh.md",
        "60dc6a1f9997183e241136e38de8f2dc5a3e848c8beea497f7580323d4ad1140",
    ),
}

GUIDE = (
    """2026-12-11 端侧交接：历史计时与未启动证据

Orin / Qwen3-0.6B：3 个源请求、15 个检查点。Graph＋静态 KV 和 eager＋动态 KV 各 129 条正式重复，另各排除 39 次预热，共 258 条；一条同时有同步墙钟和 CUDA 流耗时（微秒），不能算两次。各配置：预填充 9，长步/中步各 30，验证 30，完整起草块 30。两种配置同时更改了图和缓存，不能单独归因；这是 little 阶段，不是端到端吞吐。

如何看一条：在 CSV 按 mode、request_id、op_id、rep 找到记录；jsonl_line_1based 和 source_sha256 指向未随包分发的完整采集原件。两份 JSONL 只保留正式 rep 的安全字段并引证原始行 SHA，不是原始 JSONL 的逐字节副本。CSV 是经核验的原 CSV 字节。proposal_tokens 是候选的数量，不是词元 ID。数据中不含原提示、答案、原 token ID、完整输出或设备登录信息。

桌面 RTX 4090 / Qwen1.5-1.8B-Chat：2026-12-11 11:31–12:31 UTC 的有界窗口内，30 次检查 × 4 张卡均有计算占用，未选中任何卡。配对点计时 0、留出题连续回放 0；后继任务按条件跳过不是运行成功。预登记的两个操作数不是计时条数；4090 上另一个 Qwen3 模型的历史结果不在包内。

RTX 4060 Laptop / Qwen3-0.6B：历史检查的盘面空闲显存 6723 MiB、温度 55°C；两项具名原路径均没有所需文件。没有在这次尝试中传入模型，长前缀 forward 0、计时 0。33 项 C+G 不能单独证明计算归属或无外部活动。不要把一次板卡显存读数当成实际 CUDA context 可分配空间，或将旧短前缀、其他平台、CPU/模拟数据当成此次 measurements。

现状与以后：本包只说明已封存窗口，不连接任何设备，不确认当前占用、可达性或授权，也不授予启动或传输许可。未来 4090 需新授权及同一张卡两次连续无计算进程、利用率 ≤3%、已用显存 ≤300 MiB；先有并核验正式点回执，再考虑同卡留出段。未来 4060 需所有者批准、核对本机模型字节及可信解释器，新的同卡显存与进程归属观察、共享桌面准入、全程监护及失败回收；在可信 Windows 本机验证监护后才考虑经批准的非计时试载。启动阶段设备/主机空闲各 ≥6144 MiB、盘 ≥512 MiB、接交流电、温度 <78°C、利用率 ≤12% 等只是必要条件。旧窗口及 Linux/mock 通过不是 Windows 成功或授权。

核验：使用包外可信只读校验器和包外可信 SHA-256；只读 ZIP，不解压、不执行包内内容。协议、源记录 SHA 和逐原行 SHA 是查回已有证据的指纹，不是硬件签名。若没有另行保管的原对象，不能仅凭散列重建或独立核实被省略的字段。""".encode(
        "utf-8"
    )
    + b"\n"
)


def safe_scan(entries):
    # Defensive backstop in addition to closed schemas, exact object/type checks and
    # fixed member fingerprints. A word blacklist alone would not protect privacy.
    keys = (
        "password",
        "credential",
        "private_key",
        "access_token",
        "auth_token",
        "/home/",
        "/root/",
        "/dev/shm/",
        "/mnt/",
        "/Users/",
        "\\Users\\",
        ":\\",
        "ssh-",
        "ssh://",
        "https://",
        "http://",
        "@",
        "water4090",
        "antarctica",
        "tiantianyi",
        "gpu-8559",
        "logical_input_ids",
        "output_suffix_ids",
        "sampled_id",
        "prompt_text",
        "answer_text",
        "BEGIN OPENSSH",
        "-----BEGIN",
    )
    for n, b in entries.items():
        text = b.decode()
        low = text.lower()
        v.check(not any(k.lower() in low for k in keys), "sensitive tokens in " + n)
        v.check(
            not re.search(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])", text),
            "numeric address in " + n,
        )


def make():
    v.check(
        v.sha((C / EFILE).read_bytes()) == E_SHA
        and v.sha((C / "edge_evidence.py").read_bytes()) == E_CODE_SHA,
        "existing evidence reconciliation changed",
    )
    e = v.parse((C / EFILE).read_bytes())
    o = e["orin"]
    d = e["rtx_4090"]
    m = e["laptop_4060"]
    v.check(
        o["model"] == "Qwen3-0.6B"
        and d["model"] == "Qwen1.5-1.8B-Chat"
        and m["model"] == "Qwen3-0.6B",
        "wrong evidence attribution",
    )
    v.check(
        (
            d["admission_snapshots"],
            d["occupied_card_observations"],
            d["new_matched_point_measurements"],
            d["new_independent_continuous_passes"],
        )
        == (30, 120, 0, 0)
        and (
            m["confirmed_long_prefix_forwards"],
            m["confirmed_long_prefix_measurements"],
            m["historical_board_free_mib"],
            m["historical_wddm_C_plus_G"],
        )
        == (0, 0, 6723, 33),
        "desktop/laptop reconciliation changed",
    )
    v.check(
        e["linux_cpu"]
        == {
            "real_case_count": 3,
            "native_proposals": 13,
            "included_in_hardware_timing": False,
        },
        "CPU hardware mix",
    )
    for _, (n, h) in D_POLICY.items():
        v.check(
            v.sha((LIVE / n).read_bytes()) == h,
            "handoff prerequisite reference changed",
        )
    metrics = orin_rows.export(C, LIVE)
    statuses = admission_rows.export(C, LIVE)
    v.check(
        set(metrics) == {*v.OR.values(), v.ME} and set(statuses) == {v.DE, v.MO},
        "unexpected export schema",
    )
    orin_rows.verify(metrics)
    admission_rows.verify(statuses)
    audit = v.audit_csv(metrics[v.ME])
    v.check(
        all(
            audit["per_mode"][s] == o["modes"][s]["measured_by_kind"]
            and o["modes"][s]["measured_repetitions"] == 129
            and o["modes"][s]["excluded_warmups"] == 39
            and o["modes"][s]["source_sha256"] == v.RAW_SHA[s]
            for s in v.OR
        ),
        "existing Orin evidence differs",
    )
    v.check(v.sha(metrics[v.ME]) == v.CSV_SHA, "original CSV not preserved")
    coverage = {
        "schema": "endpoint-handoff/1",
        "source_date": "2026-12-11",
        "hardware_measured_rows": {
            "Orin Qwen3-0.6B": 258,
            "RTX 4090 Qwen1.5-1.8B-Chat": 0,
            "RTX 4060 Laptop Qwen3-0.6B long-prefix": 0,
        },
        "current_device_status": "not_checked",
        "launch_permission_granted_by_this_handoff": False,
        "orin_measured_per_mode": {"graph": 129, "eager": 129},
        "orin_warmup_repetitions_excluded_per_mode": {"graph": 39, "eager": 39},
        "source_status": {
            "orin_jsonl": "field-allowlisted measured-row projections, not original files",
            "orin_csv": "unaltered historical measured CSV",
            "desktop_and_laptop": "minimal projections from pinned historical evidence; not full original inventories",
        },
        "other_evidence_excluded_from_hardware_timing": {
            "cpu_semantic_cases": 3,
            "cpu_proposals": 13,
            "mock_hardware_rows": 0,
            "end_to_end_rates_reported": False,
        },
        "reconciliation_sha256": {
            "original_coverage_report": E_SHA,
            "original_audit_code": E_CODE_SHA,
            "original_measured_csv": v.CSV_SHA,
            "policy_references": {k: h for k, (_, h) in D_POLICY.items()},
        },
    }
    entries = {
        **metrics,
        **statuses,
        "GUIDE.zh.txt": GUIDE,
        "COVERAGE.json": (
            json.dumps(coverage, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode(),
    }
    v.check(set(entries) == v.FILES, "wrong release members")
    safe_scan(entries)
    return entries


def build(out):
    entries = make()
    v.verify_data(entries)
    data = v.canonical_zip(entries)
    h = v.sha(data)
    v.check(
        out.parent.resolve().is_relative_to(HERE)
        and out.suffix == ".zip"
        and not os.path.lexists(out),
        "fresh .zip within the handoff directory required",
    )
    with tempfile.NamedTemporaryFile(dir=out.parent, prefix=".endpoint-") as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        v.verify(tmp.name, h)
        os.link(tmp.name, out)
    return h, len(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("new_zip", type=Path)
    a = p.parse_args()
    h, size = build(a.new_zip)
    print(h, size)
