"""Cloud GPU seconds per GSM8K N80 workload, from native A800 per-forward intervals.

Not a bill. Target-role CUDA intervals are real A800 execution; WAN and queue are simulated.
Run from repo root: CUDA_VISIBLE_DEVICES='' python -B <this file>
"""

import collections
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "experiments/edge_device_model"
PRICE = 4.05  # repository scenario price, USD/GPU-h; not an A800 invoice
METHODS = ("cee", "static", "dssd", "dsd", "tk-slt", "cuhlm", "ar", "sd")
FAMILIES = ("llama", "qwen15", "qwen3")


def rel(p):
    return p.relative_to(ROOT).as_posix()


def csvrows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def trace_path(fam, m):
    if m in ("ar", "sd"):
        return None
    if fam == "llama":
        stem = m
        d = (
            D
            / "a800_main/collected/cells"
            / (stem + ("-trace-n80-r1" if m in ("cee", "static") else "-trace-n8-b1"))
        )
        return d / ("trace.jsonl" if m in ("cee", "static") else "extra-trace.jsonl")
    d = (
        D
        / "a800_qwen/collected/cells"
        / (
            fam
            + "-"
            + m
            + ("-trace-n80-v1" if m in ("cee", "static") else "-trace-n8-v1")
        )
    )
    return d / "observe.jsonl"


def target_intervals(path):
    per = collections.defaultdict(list)
    with path.open() as f:
        for line in f:
            e = json.loads(line)
            if e.get("event") != "forward" or e.get("role") != "target":
                continue
            i = e["request_id"]
            if i is not None:
                per[i].append(e)
    return per


def main():
    rows = []
    ref = {
        (r["family"], r["method"].replace("_", "-")): r
        for r in csvrows(D / "a800_qwen/release/delivery/methods.csv")
        if r["trace"] == "false"
    }
    for fam in FAMILIES:
        for m in METHODS:
            r = ref[fam, m]
            tokens = int(r["tokens"])
            proto = float(r["protocol_wall_s"])
            decode = float(r["decode_wall_s"])
            queue = float(r["simulated_queue_s"])
            if m in ("ar", "sd"):
                busy = decode
                calls = int(r["native_forward_counters_target"])
                status = "co_located_A800_whole_decode_measured"
                src = rel(D / "a800_qwen/release/delivery/methods.csv")
            else:
                path = trace_path(fam, m)
                per = target_intervals(path)
                calls80 = int(r["native_forward_counters_target"])
                warm = [v for i, v in per.items() if i > 0]
                warm_ms = sum(e["cuda_stream_ms"] for req in warm for e in req)
                warm_calls = sum(len(req) for req in warm)
                assert warm_calls > 0
                if m in ("cee", "static"):
                    # Replace the first request's cold prefill capture by the warm prefill median.
                    cold = sum(
                        e["cuda_stream_ms"] for e in per[0] if e["op"] == "prefill"
                    )
                    warm_prefill = sorted(
                        e["cuda_stream_ms"]
                        for req in warm
                        for e in req
                        if e["op"] == "prefill"
                    )
                    median = warm_prefill[len(warm_prefill) // 2]
                    busy = (
                        sum(e["cuda_stream_ms"] for req in per.values() for e in req)
                        - cold
                        + median
                    ) / 1000
                    status = (
                        "N80_trace_target_intervals_capture_replaced_by_warm_median"
                    )
                else:
                    busy = warm_ms / 1000 * calls80 / warm_calls
                    status = "N8_warm_trace_mean_per_call_x_N80_target_calls"
                calls = calls80
                src = rel(path)
            hours = busy / 3600
            rows.append(
                dict(
                    family=fam,
                    method=m,
                    status=status,
                    N_questions=80,
                    output_tokens=tokens,
                    target_calls=calls,
                    A800_protocol_wall_s=round(proto, 3),
                    A800_decode_wall_s=round(decode, 3),
                    simulated_queue_s=round(queue, 3),
                    cloud_busy_s=round(busy, 3),
                    cloud_busy_per_request_s=round(busy / 80, 4),
                    cloud_busy_ms_per_call=round(1000 * busy / calls, 3),
                    cloud_busy_share_of_protocol_pct=round(100 * busy / proto, 2),
                    cloud_busy_share_of_decode_pct=round(100 * busy / decode, 2),
                    cloud_busy_h_per_1M_tokens=round(1e6 * busy / tokens / 3600, 3),
                    cloud_busy_usd_per_workload=round(busy / 3600 * PRICE, 4),
                    cloud_busy_usd_per_1M_tokens=round(
                        1e6 * busy / tokens / 3600 * PRICE, 2
                    ),
                    dedicated_hold_usd_per_workload=round(proto / 3600 * PRICE, 4),
                    cloud_busy_plus_queue_s=round(busy + queue, 3),
                    source=src,
                )
            )
    assert len(rows) == 24
    assert len({(x["family"], x["method"]) for x in rows}) == 24
    out = Path(__file__).resolve().parent / "cloud_gpu_time.csv"
    s = io.StringIO(newline="")
    w = csv.DictWriter(s, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    data = s.getvalue().encode()
    if out.exists():
        assert out.read_bytes() == data, (
            "do not overwrite a nonidentical recorded output"
        )
    else:
        out.write_bytes(data)
    print(data.decode(), end="")
    print("written", rel(out), hashlib.sha256(data).hexdigest()[:16])


if __name__ == "__main__":
    main()
