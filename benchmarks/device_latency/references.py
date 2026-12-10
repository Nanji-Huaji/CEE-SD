"""CPU-only. Reference rows, not heterogeneous-device predictions. Run from repo root."""

from pathlib import Path
import csv, hashlib, io, json, math, sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from scripts.rebill import replay_comm

P = ROOT / "experiments/paper_dispatch"
H = P / "20261122-1706"
E = ROOT / "experiments/edge_device_model"


def csvrows(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def cfg(bw):
    return dict(
        bandwidth=bw,
        floor=bw / 10,
        ntt_ms=50.0,
        bw_model="fluid",
        round_trip="per_round",
        trace_mode="static",
    )


def main():
    refs = {}
    a6000 = (
        P
        / "wan20-ceesd-n80/analysis/verified-75e77b1666b4105c/primary-five-metrics.csv"
    )
    names = {
        "DSD": "dsd",
        "DSSD": "dssd",
        "TK-SLT": "tk_slt",
        "CUHLM": "cuhlm",
        "CEE-SD": "cee",
    }
    for r in csvrows(a6000):
        if r["task"] in ("gsm8k", "humaneval"):
            refs[(r["family"], r["task"], names[r["method"]])] = (
                r["thr"],
                r["basis"],
                a6000,
            )
    for r in csvrows(H / "matched-final-v1/original-cells.csv"):
        if r["method"] != "Static" or r["task"] not in ("gsm8k", "humaneval"):
            continue
        src = H / r["metrics_file"]
        b = src.read_bytes()
        assert hashlib.sha256(b).hexdigest() == r["metrics_sha256"]
        m = json.loads(b)
        assert (
            r["status"] == "success"
            and int(r["accepted_questions"]) == 80
            and float(r["wan_mbps"]) == 46
        )
        seq = m["comm_trace_edge_cloud"]
        old = replay_comm(seq, cfg(46))
        new = replay_comm(seq, cfg(20))
        wan = m["communication_time"] - m["edge_end_comm_time"]
        assert (
            len(seq) == m["connect_times"]["edge_cloud"]
            and math.isclose(old.edge_cloud_comm_time, wan, abs_tol=1e-7)
            and new.edge_cloud_data == old.edge_cloud_data == m["edge_cloud_data_bytes"]
        )
        assert m["cloud_end_data_bytes"] == 0
        t = m["wall_time"] - wan + new.edge_cloud_comm_time
        refs[(r["family"], r["task"], "static")] = (
            m["generated_tokens"] / t,
            "fixed_GPU_46Mbps_trajectory_WAN_repriced_to_20Mbps_LAN_and_queue_retained",
            src,
        )
    a = E / "a800_qwen/release/delivery/methods.csv"
    g = E / "a800_gap/release/accepted/summary.json"
    out = []

    def add(s, task, comm, queue, src):
        k = (s["family"], task, s["method"])
        v, label, ref = refs.get(k, ("", "no_matching_record_used", None))
        scope = (
            "distributed"
            if s["method"] not in ("ar", "sd")
            else "local_colocated_no_network"
        )
        protocol = float(s["protocol_wall_s"])
        tokens = int(s["tokens"])
        ceiling = (
            tokens / (float(comm) + float(queue)) if scope == "distributed" else ""
        )
        out.append(
            dict(
                family=k[0],
                dataset=k[1],
                method=k[2],
                scope=scope,
                n=80,
                tokens=tokens,
                a800_measured_sync_tok_s=s["decode_tok_s"],
                a800_simulated_protocol_tok_s=s["protocol_tok_s"],
                a800_mean_decode_s_per_request=float(s["decode_wall_s"]) / 80,
                a800_sim_communication_s=comm,
                a800_sim_queue_s=queue,
                a800_implied_compute_s=protocol - float(comm) - float(queue),
                fixed_A800_trace_zero_compute_ceiling_tok_s=ceiling,
                a6000_protocol_tok_s=v,
                a6000_evidence=label,
                source_A800=str(src.relative_to(ROOT)),
                source_A6000=str(ref.relative_to(ROOT)) if ref else "",
            )
        )

    for r in csvrows(a):
        if r["trace"] == "false":
            add(r, "gsm8k", r["simulated_comm_s"], r["simulated_queue_s"], a)
    for r in json.loads(g.read_bytes())["arms"].values():
        add(r, "humaneval", r["simulated_communication_s"], r["simulated_queue_s"], g)
    assert (
        len(out) == len({(s["family"], s["dataset"], s["method"]) for s in out}) == 32
    )
    assert sum(s["a6000_protocol_tok_s"] != "" for s in out) == 24
    buf = io.StringIO()
    w = csv.DictWriter(buf, out[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(out)
    return buf.getvalue()


if __name__ == "__main__":
    print(main(), end="")
