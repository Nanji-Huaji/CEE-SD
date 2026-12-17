"""Rebuild native A800 WAN20 totals from local evidence; --check is read-only.

Requires the private edge_device_model tree. No extraction, execution of archived
code, model loading or scoring. Synchronized decode and native modeled wall are
separate clocks. DSSD is from a different physical card, not a paired speedup.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EDGE = ROOT / "experiments/edge_device_model"
FRESH = EDGE / "dssd_20261212_2335"
LIVE = EDGE / "a800_lease_20261211/live_20261212_1528"
CSV = HERE / "main20_inputs.csv"
SHA = CSV.with_suffix(".sha256")
sys.path.insert(0, str(ROOT))
from src.experiments import paper_rerun as paper  # noqa: E402

REPORT = "1645c6c97d795f966646dae718ef0d888da673fe9ee433baa66f853f0e9027c4"
ARCHIVE = "a3abbd15d2931c1c7d149195a42938481c4b1a80792aff3b652d3c5341be8581"
VALID = "9365775258ba5b62b06eff59e9abe22216377ad1983ed6986ccbb6e306e9cb7a"
ARCH = "1ee9ee45cd7aa9c021c3e1dc08f970d40f8f0c353746830d539ef543caaee343"
EARLY = "ce8d1f64d1fe57672ca262f2098ea526791369b1a439d08cb2cf79a4dea80dcc"
SKU = "NVIDIA A800-SXM4-80GB"
TASKS = dict(mt="mt_bench_noeval", he="humaneval", gsm8k="gsm8k")
MODES = {
    "cee": "adaptive_tridecoding",
    "dsd": "dist_spec",
    "dssd": "dist_split_spec",
    "tk-slt": "tk_slt",
    "cuhlm": "uncertainty_decoding",
}
CASES = [
    f"{family}-{task}" for family in ("llama", "qwen15", "qwen3") for task in TASKS
]
OLD = ("llama-he", "llama-gsm8k", "qwen15-gsm8k", "qwen3-gsm8k")
PRIOR = ("cee", "dsd", "tk-slt", "cuhlm")


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, expected):
    data = path.read_bytes()
    need(sha(data) == expected, f"pin mismatch: {path.name}")
    return data


def table(data):
    return csv.DictReader(io.StringIO(data.decode("utf-8-sig")))


def close(a, b):
    need(
        a > 0 and math.isclose(a, float(b), rel_tol=1e-11), "inconsistent clock or work"
    )


def archived_cell_ids():
    """Reconstruct the original WAN20 IDs, not the new log/centi rerun IDs."""
    ids = set()
    for config in paper.matrix.build_rerun_matrix("main20"):
        if config["eval_mode"] == MODES["cee"]:
            # The archived worker used the implicit linear/linear CLI defaults.
            config = config.copy()
            del config["state_bw_scaling"], config["state_latency_scaling"]
        ids.add(paper._cell_id(config))
    return ids


def local_cells():
    for case in CASES:
        p = FRESH / "downloaded" / f"full-{case}-dssd"
        files = {
            f.name: f.read_bytes() for f in p.iterdir() if f.name != "retrieved.sha256"
        }
        manifest = "".join(f"{sha(data)}  {k}\n" for k, data in sorted(files.items()))
        need(
            (p / "retrieved.sha256").read_bytes() == manifest.encode(), "DSSD retrieval"
        )
        yield case, "dssd", p.relative_to(EDGE).as_posix(), files

    # The earliest markers don't all include metrics digests; bind the whole
    # JSON/JSONL inventory, including the eight TK-SLT and CUHLM runs.
    inventory = {}
    for case in OLD:
        for method in PRIOR:
            if case == "llama-he":
                root, name = "a800_gap", f"llama-he-{method}-clean-n80-v1"
            elif case == "llama-gsm8k":
                version = "r1" if method == "cee" else "b1"
                root, name = "a800_main", f"{method}-clean-n80-{version}"
            else:
                root, name = "a800_qwen", f"{case.split('-')[0]}-{method}-clean-n80-v1"
            p = EDGE / root / "collected/cells" / name
            files = {
                f.name: f.read_bytes()
                for f in p.iterdir()
                if f.suffix in (".json", ".jsonl")
            }
            inventory[f"{case}-{method}"] = {k: sha(v) for k, v in files.items()}
            yield case, method, p.relative_to(EDGE).as_posix(), files
    need(
        sha(json.dumps(inventory, sort_keys=True).encode()) == EARLY, "early inventory"
    )


def archived_cells():
    p = LIVE / "a800-main-14-panels-private.zip"
    with (
        ZipFile(io.BytesIO(pinned(p, ARCHIVE))) as z,
        ZipFile(io.BytesIO(z.read("original/a800-lease-end-010704.zip"))) as old,
    ):
        for rec in table(z.read("main-61.csv")):
            method = rec["method"].replace("_", "-")
            if rec["scope"] != "WAN20" or method not in PRIOR:  # never archive DSSD
                continue
            case = rec["family"] + "-" + rec["task"]
            need(
                case not in OLD
                and rec["series"] == "original"
                and rec["status"] == "reviewed_N80",
                "archive scope",
            )
            hashes = json.loads(old.read(rec["evidence_manifest"]))["sha256"]
            files = {
                k: old.read(f"evidence/objects/{h[:2]}/{h}") for k, h in hashes.items()
            }
            need(
                hashes == {k: sha(v) for k, v in files.items()}
                and hashes["receipt.json"] == rec["full_marker_sha256"]
                and json.loads(files["receipt.json"])["uuid"] == rec["physical_uuid"],
                "archive hashes",
            )
            yield (
                case,
                method,
                p.relative_to(EDGE).as_posix() + "#" + rec["evidence_manifest"],
                files,
            )


def logical_rows(method, little, proposed, drafts, rounds, tokens):
    """wan20.py linear work including LM head, excluding prefill and cache catch-up."""
    if method == "cee":
        need(drafts >= rounds, "CEE counters")
        return dict(little=little, draft=little + drafts, target=proposed + rounds)
    need(little == 0 and proposed == drafts, "dual counters")
    if method == "cuhlm":
        need(proposed == tokens and rounds <= tokens, "CUHLM counters")
        return dict(draft=proposed, target=rounds)
    return dict(draft=proposed, target=proposed + rounds)


def audit(case, method, source, files, matrix, arch):
    family, task = case.split("-")
    early = case in OLD and method != "dssd"
    decodes = 160 if task == "mt" else 80
    warm = {"he": 10, "mt": 2, "gsm8k": 0}[task]
    stem = MODES[method] + "_" + ("mt_bench" if task == "mt" else TASKS[task])
    met, native = stem + "_metrics.json", stem + ".jsonl"
    marker = "complete.json" if early else "receipt.json"
    m, r = json.loads(files[met]), json.loads(files[marker])
    plan = json.loads(files["plan.json" if early else "protocol.json"])
    cfg = plan["config"]
    cid = paper._cell_id(cfg)
    need(
        cid in matrix
        and cid.startswith(f"{family}.{TASKS[task]}.{MODES[method]}.")
        and cfg["eval_data_num"] == 80
        and cfg["max_tokens"] == 128
        and cfg["edge_cloud_bandwidth"] == 20
        and plan["trace"] is False,
        "main20 config",
    )
    rows = [json.loads(line) for line in files[native].splitlines()]
    task_plan = plan if early else json.loads(files["task.json"])
    selected = task_plan["selected"]
    order = sha(
        json.dumps(
            selected, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    )
    need(
        len(rows) == len(selected) == 80
        and order
        == task_plan["selected_ordered_sha256"]
        == task_plan["full_ordered_sha256"],
        "N80 or order",
    )
    if task == "mt":
        counts = [
            pair
            for row in rows
            for c in row["choices"]
            for pair in zip(c["num_token"], c["wall_time"], strict=True)
        ]
    else:
        counts = [(q["new_tokens"], q["time"]) for q in rows]
    if early:
        runtime = json.loads(files["runtime.json"])
        uuid = "GPU-" + runtime["gpu_uuid"]
        need(
            runtime["gpu"] == SKU
            and runtime["cuda_visible_devices"] == uuid
            and r["run_id"] == plan["run_id"]
            and r["rows"] == 80
            and r.get("warmup_requests", 0) == warm,
            "early scope",
        )
        for row, ref in zip(rows, selected, strict=True):
            if task == "he":
                need(
                    row["task_id"] == ref["task_id"] and row["passed"] is None,
                    "HE scope",
                )
            else:
                need(
                    sha(row["question"].encode()) == ref["question_sha256"]
                    and row["new_tokens"] == len(row["gen_ids"]),
                    "GSM8K order/count",
                )
        if "native_metrics_sha256" in r:
            need(
                r["native_metrics_sha256"] == sha(files[met])
                and r["native_rows_sha256"] == sha(files[native]),
                "early receipt hashes",
            )
    else:
        uuid = r["uuid"]
        card = json.loads(files["job.json"])["card"]
        a = json.loads(files["audit.json"])
        need(
            card["name"] == SKU
            and card["uuid"] == uuid
            and r["phase"] == "full"
            and r["status"] == "complete"
            and r["link_scope"] == "WAN20"
            and r["cell"] == case + "-" + method.replace("-", "_")
            and r["questions"] == a["rows"] == 80
            and r["clean_generations"] == decodes
            and r["excluded_warmups"] == len(a["warmups"]) == warm,
            "full clean scope",
        )
        need(
            r["artifacts"]
            == {
                k: sha(v)
                for k, v in files.items()
                if k not in (marker, "retrieved.sha256")
            }
            and a["native_metrics_sha256"] == sha(files[met])
            and a["native_rows_sha256"] == sha(files[native]),
            "receipt hashes",
        )
        need(
            counts
            == [
                (len(q["gen_ids"]), q["synchronized_decode_seconds"])
                for q in a["requests"]
            ],
            "native rows vs audited requests",
        )
        close(m["queuing_time"], r["native_modeled_queue_seconds"])
        close(m["communication_time"], r["native_modeled_link_seconds"])
    need(
        len(counts) == decodes and all(0 < n <= 128 and s > 0 for n, s in counts),
        "decode scope",
    )
    n, sync = sum(x for x, _ in counts), math.fsum(s for _, s in counts)
    wall, comm, queue = m["wall_time"], m["communication_time"], m["queuing_time"]
    need(
        n == r["generated_tokens"] == m["generated_tokens"]
        and wall > comm + queue > queue > 0,
        "native totals",
    )
    close(sync, r["synchronized_decode_seconds"])
    close(wall, r["native_modeled_wall_seconds"])
    close(n / wall, m["throughput"])
    close(n / wall, r["native_modeled_tokens_per_second"])
    accounting = "paper_rt" if method in ("tk-slt", "cuhlm") else "honest"
    need(
        m["eval_mode"] == MODES[method]
        and m["gamma"] == cfg["gamma"]
        and m["protocol"] == "paper_table5"
        and m["comm_accounting"] == accounting
        and m["comm_accounting_consumed"] is True,
        "accounting",
    )
    L, D, R = [m[k + "_forward_times"] for k in ("little", "draft", "target")]
    P, A, B = (
        m["draft_generated_tokens"],
        m["little_accepted_tokens"],
        m["draft_accepted_tokens"],
    )
    need(
        all(type(x) is int and x >= 0 for x in (L, D, R, P, A, B))
        and L == m["little_generated_tokens"]
        and A <= L
        and D + A == P
        and B <= P
        and B + R >= n
        and R >= decodes,
        "native counters",
    )
    close(queue, R * cfg["batch_delay"])
    trace, lan = m["comm_trace_edge_cloud"], m["edge_end_data_bytes"]
    wan = math.fsum(size for size, _ in trace)
    need(
        wan == m["edge_cloud_data_bytes"]
        and m["cloud_end_data_bytes"] == 0
        and (lan > 0 if method == "cee" else lan == 0)
        and all(size > 0 for size, _ in trace)
        and sum(i == 1 for _, i in trace) == decodes
        and len(trace) == m["connect_times"]["edge_cloud"]
        and (accounting == "paper_rt" or len(trace) == R),
        "WAN/LAN totals",
    )
    positions = logical_rows(method, L, P, D, R, n)
    assets = json.loads(files["inputs.json" if early else "assets.json"])["roles"]
    loaded = json.loads(files["loaded.json"])["models"]
    need(loaded.keys() == positions.keys(), "resident roles")
    models, work = {"little_model": ""}, 0
    for role, count in positions.items():
        spec, lm = assets[role], loaded[role]
        name, flops = arch[family, spec["metadata_sha256"]["config.json"]]
        need(
            spec["alias"] == lm.get("alias", spec["alias"]) == cfg[role + "_model"]
            and lm["directory"] == spec["directory"]
            and Path(lm["directory"]).name
            == name
            == Path(m["models"][role]["resolved"]).name,
            "resident model",
        )
        models[role + "_model"] = name
        work += count * flops
    return dict(
        family=family,
        task=task,
        method=method,
        tokens=n,
        decodes=decodes,
        sync_s=sync,
        protocol_s=wall,
        comm_s=comm,
        queue_s=queue,
        little_calls=L,
        draft_calls=D,
        target_calls=R,
        wan_bytes=wan,
        lan_bytes=lan,
        est_GFLOP_per_token=work / 1e9 / n,
        uuid=uuid,
        metrics_sha256=sha(files[met]),
        little_candidates=L,
        draft_candidates=P,
        little_accepted=A,
        draft_accepted=B,
        **models,
        config_id=cid,
        accounting=accounting,
        connections=len(trace),
        source=source,
        marker_sha256=sha(files[marker]),
        order_sha256=order,
    )


def build(*, on_cell=None):
    report = json.loads(pinned(FRESH / "report/verified-aggregates.json", REPORT))
    need(
        report["verified"] == 9 and not report["pending"] and not report["rejected"],
        "partial report",
    )
    refs = {
        (p["case"], r["arm"]): r
        for p in report["panels"]
        for r in [p["dssd"], *p["references"]]
    }
    valid = {
        (r["family"] + "-" + r["task"], r["method"].replace("_", "-")): r
        for r in table(pinned(LIVE / "pareto/wan20/wan20-valid-runs.csv", VALID))
    }
    arch = {
        (a["family"], a["config_sha256"]): (
            a["model"],
            int(a["linear_flops_per_logical_row"]),
        )
        for a in table(pinned(LIVE / "pareto/compute/architecture.csv", ARCH))
    }
    matrix = archived_cell_ids()
    audited = {}
    for cells in (local_cells(), archived_cells()):
        for case, method, source, files in cells:
            key = case, method
            need(key not in audited, "duplicate cell")
            r = audited[key] = audit(case, method, source, files, matrix, arch)
            if on_cell is not None:
                on_cell(r, files)
            if method in ("cee", "dsd", "dssd"):
                a = refs.pop(key)
                need(
                    all(
                        a[k] == r[k]
                        for k in (
                            "uuid",
                            "metrics_sha256",
                            "marker_sha256",
                            "order_sha256",
                            "decodes",
                            "est_GFLOP_per_token",
                        )
                    )
                    and a["matrix_id"] == r["config_id"]
                    and a["generated_tokens"] == r["tokens"]
                    and a["target_rounds"] == r["target_calls"]
                    and a["edge_cloud_B"] == r["wan_bytes"]
                    and a["edge_end_B"] == r["lan_bytes"],
                    "verified aggregate",
                )
                for k, field in [
                    ("sync_s", "sync_seconds"),
                    ("protocol_s", "modeled_seconds"),
                    ("comm_s", "modeled_link_s"),
                    ("queue_s", "modeled_queue_s"),
                ]:
                    close(r[k], a[field])
            if case not in OLD and method in PRIOR:
                v = valid.pop(key)
                need(
                    v["metrics_sha256"] == r["metrics_sha256"]
                    and int(v["tokens"]) == r["tokens"]
                    and int(v["decodes"]) == r["decodes"]
                    and float(v["edge_cloud_B"]) == r["wan_bytes"],
                    "WAN20 published row",
                )
                close(r["sync_s"], v["sync_seconds"])
                close(r["protocol_s"], v["wan_seconds"])
                close(r["est_GFLOP_per_token"], v["est_GFLOP_per_token"])
    need(
        not refs
        and not valid
        and len(audited) == len(matrix) == 45
        and {r["config_id"] for r in audited.values()} == matrix,
        "incomplete matrix",
    )
    for case in CASES:
        cee = audited[case, "cee"]
        for method in MODES:
            r = audited[case, method]
            need(
                r["order_sha256"] == cee["order_sha256"]
                and r["target_model"] == cee["target_model"]
                and (
                    method == "cee"
                    or r["draft_model"] == cee["little_model"] != cee["draft_model"]
                )
                and (r["uuid"] != cee["uuid"]) == (method == "dssd"),
                "panel mismatch",
            )
    return [audited[case, method] for case in CASES for method in MODES]


def render(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = buf.getvalue().encode()
    return data, f"{sha(data)}  {CSV.name}\n".encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="recompute and compare both outputs"
    )
    check = parser.parse_args().check
    data, digest = render(build())
    for path, blob in ((CSV, data), (SHA, digest)):
        if check:
            need(path.read_bytes() == blob, "stale " + path.name)
        else:
            path.write_bytes(blob)
    print("Verified 45 main20 A800 rows:", digest.decode().strip())


if __name__ == "__main__":
    main()
