"""Reconcile three already-collected endpoint observations. Local stdout only, no launcher, probes, model access or timing."""

import csv, datetime as dt, hashlib, io, json, subprocess, sys
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
D = HERE.parents[3] / "experiments/edge_device_model/live_collection_20261211"
A = "water4090_round3_dispatch/admission.jsonl"
F = "water4090_round3_dispatch/segment_follow.jsonl"
H = "water4090_qwen15_round3_segment/meta/local_fixture_audit.json"
W = "laptop4060_shared_2224/verified-outcome.json"
C = "laptop4060_cpu_semantics/semantics.json"
G = "graph"
E = "eager"
MODES = (G, E)
RAW = lambda m: "orin_qwen3_repair_1856/collected/v2/" + m + "/result.jsonl"
PINS = {
    A: "e62c33ad5b9086611e14d5d92f3e6a20ccca54825e65538083e1eba63f251e2f",
    F: "a7f9dab2d29bcd7721d2219439fa413baaa7b1dc37139dfa27d34e3eff3e603d",
    H: "e1ce816ad530285cdd14143130f1e3a3ff5da80b10a9d36aaa934fb8cffe35b6",
    W: "372cfc0a4314778094b60ed7fe3f02875eb4ef3eeffa93b6d29e88b4e6fedfa1",
    C: "d4fac9cb1dcb9ecfb1d384281b1619daab3b53b6a6294a00c6434ad9e561eec2",
    RAW(G): "8a5a9e380ec3356534ad9757bbe4ed97f4371c2f8d758d3651096ae7f1a67dee",
    RAW(E): "67e2c1aab21a5c44f05dfbac33f797ab07fe2e5df13fe42525b1ed170e56a5eb",
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def raw(n):
    b = (D / n).read_bytes()
    check(hashlib.sha256(b).hexdigest() == PINS[n], "changed source: " + n)
    return b


def entries(n):
    return list(map(json.loads, raw(n).splitlines()))


def offline(n):
    return subprocess.run(
        [sys.executable, "-I", "-B", str(D / n)],
        cwd=(D / n).parent,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout


def dispatch(log, follower, hold):
    check(
        [v["event"] for v in log]
        == ["verified_remote_bytes"] + ["admission"] * 30 + ["window_expired"],
        "not one intact 30-check window",
    )
    weight = log[0]["sha256"]["weights/model.safetensors"]
    check(
        weight == "a38426c7c167d39c4a9fc2e1d71d4bb03b8fdd5f83c80dcbc3b5ceaaf327ef00",
        "wrong Qwen1.5 model",
    )
    ts = [dt.datetime.fromisoformat(r["utc"]) for r in log]
    check(
        all(t.utcoffset() == dt.timedelta() for t in ts)
        and all(a < b for a, b in zip(ts, ts[1:])),
        "admission times must increase",
    )
    obs = log[1:-1]
    check(
        all(
            set(r["cards"]) == set("0123")
            and r["available"] == []
            and r["gpu"] is None
            and all(
                len(v) == 3 and type(v[2]) is int and v[2] > 0
                for v in r["cards"].values()
            )
            for r in obs
        ),
        "mixed card occupancy or selection",
    )
    check(
        log[-1]["accepted"] == {}
        and [r["event"] for r in follower]
        == ["waiting_for_verified_point_pair", "not_launched"]
        and follower[0]["gpu_work_started"] is False
        and follower[-1]["reason"] == "expired",
        "not a skipped successor",
    )
    arms = hold["arms"]
    check(
        set(arms) == {"cee", "static"}
        and hold["calibration_overlap"] is False
        and hold["paired_request"] is True,
        "wrong holdout provenance",
    )
    x, y = arms.values()
    check(
        all(
            x[k] == y[k]
            for k in (
                "request_id",
                "gsm8k_test_index",
                "prompt_ids_sha256",
                "output_suffix_ids_sha256",
            )
        )
        and x["request_id"] == 61
        and (x["prompt_tokens"], x["output_tokens"]) == (321, 128),
        "mixed held-out episode",
    )
    check(
        all(
            a["request_id"] not in a["calibration_points"]["request_ids"]
            and a["trace_comparison"]["matched_ops"] == a["ops"]
            for a in arms.values()
        ),
        "holdout overlap or incomplete native trace",
    )
    return dict(
        model="Qwen1.5-1.8B-Chat",
        weight_sha256=weight,
        collection_window_utc=[obs[0]["utc"], log[-1]["utc"]],
        admission_snapshots=len(obs),
        card_indices_per_snapshot=4,
        occupied_card_observations=4 * len(obs),
        selected_card=None,
        new_matched_point_measurements=0,
        new_independent_continuous_passes=0,
        holdout_request=61,
        registered_ops_not_measurements={a: v["ops"] for a, v in arms.items()},
        scope="Bounded historical window, not current occupancy. Qwen3 4090 data do not fill either Qwen1.5 gap.",
    )


def build():
    laptop = json.loads(raw(W))
    check(
        offline("laptop4060_shared_2224/verify_outcome.py") == raw(W),
        "Windows literal path/health recheck",
    )
    attempt = laptop["present_attempt"]
    check(
        laptop["device"]["uuid"] == "GPU-8559a9af-a084-cf43-b3e6-259308b3e767"
        and attempt["model_forwards"] == attempt["measured_rows"] == 0
        and attempt["full_admission"] is False
        and laptop["canonical_weight_present"]
        is laptop["historical_python_present"]
        is False,
        "not the named unlaunched laptop run",
    )
    cpu = json.loads(raw(C))
    check(
        cpu["cpu_cases"] == 3
        and cpu["cpu_proposals"] == 13
        and all(cpu["orin_raw_sha256"][m] == PINS[RAW(m)] for m in MODES),
        "CPU semantic provenance",
    )
    rcsv = offline("orin_qwen3_repair_1856/export_samples.py")
    check(
        rcsv == (HERE / "orin_qwen3_06b_measured_reps.csv").read_bytes(),
        "Orin row re-export differs",
    )
    rows = list(csv.DictReader(io.StringIO(rcsv.decode())))
    out = {}
    for m in MODES:
        events = entries(RAW(m))
        reps = [r for r in events if r["event"] == "rep"]
        check(all(type(v["warmup"]) is bool for v in reps), "bad warmup mark")
        selected = [r for r in rows if r["mode"] == m]
        keys = set()
        kinds = Counter()
        for row in selected:
            pos = int(row["jsonl_line_1based"])
            check(1 <= pos <= len(events), "incorrect source line")
            e = events[pos - 1]
            key = (e["request_id"], e["op_id"], e["index"])
            check(
                key not in keys
                and e["warmup"] is False
                and key == tuple(int(row[k]) for k in ("request_id", "op_id", "rep"))
                and row["source_sha256"] == PINS[RAW(m)],
                "duplicate, warmup or misbound Orin CSV row",
            )
            keys.add(key)
            kinds[e["kind"]] += 1
        check(
            len(selected) == 129
            and sum(v["warmup"] for v in reps) == 39
            and len(reps) == 168
            and kinds["draft_block"] == cpu["orin_observed_records_by_mode"][m] == 30,
            "Orin count/CPU subset",
        )
        out[m] = dict(
            measured_repetitions=129,
            excluded_warmups=39,
            measured_by_kind=dict(kinds),
            source_sha256=PINS[RAW(m)],
        )
    return dict(
        schema="endpoint-evidence-coverage/v1",
        laptop_4060=dict(
            model="Qwen3-0.6B",
            uuid=laptop["device"]["uuid"],
            historical_board_free_mib=laptop["device"]["free_mib"],
            historical_wddm_C_plus_G=laptop["device"]["matching_wddm_C_plus_G"],
            confirmed_long_prefix_forwards=0,
            confirmed_long_prefix_measurements=0,
            named_model_present=False,
            named_python_present=False,
            scope="Historical literal-path/health check; not fresh shared-desktop admission or a GPU memory upper bound. CPU proposals and Orin are not 4060 samples.",
        ),
        rtx_4090=dispatch(entries(A), entries(F), json.loads(raw(H))),
        orin=dict(
            device="Jetson AGX Orin, SM87 MAXN",
            model="Qwen3-0.6B",
            modes=out,
            scope="Real little-stage repetitions only; two clocks on a repetition are not two samples. No full-device-chain throughput.",
        ),
        linux_cpu=dict(
            real_case_count=cpu["cpu_cases"],
            native_proposals=cpu["cpu_proposals"],
            included_in_hardware_timing=False,
        ),
        source_sha256=PINS,
    )


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, sort_keys=True, allow_nan=False))
