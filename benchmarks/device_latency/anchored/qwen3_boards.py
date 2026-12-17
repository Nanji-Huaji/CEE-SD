"""Opt-in single-forward calibrations from the 2026-12-11 Qwen3 replays.

Both boards use graph-configured StaticCache; prefill itself never replays a
CUDA graph. Orin wall intervals include the probe's light instrumentation.
No proposal stages, eager/DynamicCache run, or device-event clocks are priced.
"""

import json
from collections import defaultdict
from statistics import fmean

from anchors import _CLOCK, _CONFIG, _DEVICE, _one, _require, _time

# Orin v2 REPORT.md and water4090_30_1319/outputs.sha256. Read raw trials,
# not the rounded collection CSVs or the earlier 17-point 4090 replay.
_ORIN = (
    "orin_qwen3_repair_1856/collected/v2/graph/result.jsonl",
    "8a5a9e380ec3356534ad9757bbe4ed97f4371c2f8d758d3651096ae7f1a67dee",
)
_RTX = (
    (
        "water4090_30_1319/run1.jsonl",
        "aee776722012feb1da4fc56db67437dd7ad4b437d77aa6d3ac00dfd6bcddfaa4",
    ),
    (
        "water4090_30_1319/run2.jsonl",
        "083b16f101da7cef4559a79f0ab704d59afe3d9e8078ce8cdc26e25b67d61e4e",
    ),
)
_CAP = 768
_BUCKETS = [1, 4, 8, 16, 24, 32, 40]


def _shape(kv, q, k):
    _require(0 < q <= k and 0 <= kv <= _CAP - k, "invalid forward shape")
    if kv == 0:
        _require(q == k, "padded prefill")
        return "eager_static_prefill", q, q, k
    _require(k == next((b for b in _BUCKETS if b >= q), None), "wrong graph bucket")
    return ("graph_step" if k == 1 else "graph_verify"), kv, q, k


def _orin(rows):
    env, model, capture = rows[:3]
    _require(
        all(r.get("mode") == "graph" for r in rows), "missing or non-graph Orin mode"
    )
    # This precise probe pins BF16, SDPA, hidden states, temperature zero,
    # a synchronized wall timer and one forward_context for non-stage rows.
    _require(
        env["event"] == "env"
        and env["device"] == _DEVICE["orin"]
        and env["board"] == "NVIDIA Jetson AGX Orin Developer Kit"
        and env["compute_capability"] == [8, 7]
        and env["probe_sha256"]
        == "52fd937b0dc981c924089a09e76b08cbdfc678a9d42b1a5b7f1fc38d52b6ec28"
        and env["model_metadata_sha256"]["config.json"] == _CONFIG["qwen3-0.6b"]
        and env["model_weights_sha256"]
        == "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
        and model["event"] == "model"
        and model["class_name"] == "Qwen3ForCausalLM"
        and model["all_loaded_tensor_bytes_verified"] is True
        and model["parameter_elements"] == 596049920,
        "Orin device/model/probe mismatch",
    )
    _require(
        env["capacity"] == _CAP
        and env["graph_sizes"] == _BUCKETS[1:]
        and capture["event"] == "capture"
        and capture["cache_type"] == "StaticCache"
        and capture["sizes"] == _BUCKETS
        and capture["count"] == len(_BUCKETS)
        and env["reps"] == 10
        and env["prefill_reps"] == 3
        and rows[-1]["event"] == "end"
        and env["inputs_rows"] == rows[-1]["checkpoints"] == 15,
        "Orin capture or run mismatch",
    )

    groups = defaultdict(list)
    for r in rows[3:-1]:
        groups[r["request_id"], r["kind"]].append(r)
    kinds = {"prefill", "decode1_mid", "decode1_long", "verify_k", "draft_block"}
    _require(
        groups.keys() == {(i, kind) for i in (48, 52, 19) for kind in kinds},
        "Orin checkpoint panel",
    )
    cells = {}
    for (_, kind), group in groups.items():
        if kind == "draft_block":
            continue  # Composite stage, no independent forward clocks.
        start, *reps, end = group
        prefill = kind == "prefill"
        n, warm = (3, 1) if prefill else (10, 3)
        _require(
            start["event"] == "start"
            and end["event"] == "checkpoint"
            and end["measured"] == n
            and end["warmup"] == warm
            and len(reps) == warm + n
            and all(r["op_id"] == start["op_id"] for r in group),
            "Orin checkpoint mismatch",
        )
        kv, after = start["kv_before"], start["kv_after"]
        (operand,) = reps[warm]["operands"]  # first measured forward
        q, k = operand["q"], operand["K"]
        shape = _shape(kv, q, k)
        _require(
            (kv == 0) == prefill
            and (kind == "verify_k") == (not prefill and q > 1)
            and kv == operand["before"]
            and kv + q == after == operand["after"]
            and k == operand["source_K"]
            and shape not in cells,
            "Orin operand mismatch",
        )
        raw = []
        for index, r in enumerate(reps, -warm):
            _require(
                r["event"] == "rep"
                and r["index"] == index
                and r["warmup"] is (index < 0)
                and r["stage"] == {}
                and r["operands"] == [operand]
                and r["kv_before"] == kv
                and r["kv_after"] == after
                and r["graph_replays"] == ([] if prefill else [k])
                and r["eager_calls"] == int(prefill)
                and r["digest"]["actual_logits_shape"] == [1, q, 151936]
                and r["digest"]["last_logits"]["dtype"] == "torch.bfloat16"
                and r["digest"]["source_sample_match"] is True,
                "Orin single-forward witness mismatch",
            )
            if not r["warmup"]:
                raw.append(_time(r["wall_us"]) / 1000)
        cells[shape] = raw
    return cells


def _rtx(rows):
    start, device, model, graph, end = (
        _one(rows, kind)
        for kind in ("run_start", "device", "model", "graph_group", "run_end")
    )
    args = start["args"]
    _require(
        device["device"] == _DEVICE["4090"]
        and device["compute_capability"] == [8, 9]
        and device["device_uuid"] == "1081b666-dc44-95ea-ead9-832937f52281"
        and model["model_class"] == "Qwen3ForCausalLM"
        and model["config_sha256"] == _CONFIG["qwen3-1.7b"]
        and model["dtype"] == "torch.bfloat16"
        and model["param_dtypes"] == [model["dtype"]]
        and model["temperature"] == 0
        and model["hidden_states"] is True
        and model["batch_size"] == 1
        and model["attention"] == "sdpa",
        "4090 device/model mismatch",
    )
    _require(
        args.get("mode") == graph.get("requested_mode") == "graph"
        and graph["graph_available"] is True
        and graph["cache_class"] == "StaticCache"
        and graph["captured_sizes"] == _BUCKETS
        and args["capacity"]
        == graph["static_cache_max_len"]
        == graph["history_capacity"]
        == _CAP
        and args["warmup"] == 5
        and args["reps"] == 20
        and end["all_ok"] is True
        and end["counts"] == {"ok": 30}
        and _one(rows, "fixture")["sha256"]
        == "1057ce41f27e2cb815eca75e68979a32ed868c3da61e593f8b8a37820590401f"
        and all(
            r["run_id"] == start["run_id"]
            for r in rows
            if r["record_type"] != "a800_source"
        ),
        "4090 capture or run mismatch",
    )

    trials = defaultdict(list)
    for r in rows:
        if r["record_type"] == "iteration" and r["clock"] == _CLOCK:
            trials[r["case_index"]].append(r)
    summaries = [r for r in rows if r["record_type"] == "summary"]
    _require(
        [r["case_index"] for r in summaries] == list(range(30))
        and trials.keys() == set(range(30)),
        "4090 case panel mismatch",
    )
    cells = {}
    for s in summaries:
        kv, q, k = s["kv_before"], s["logical_width"], s["physical_width"]
        shape = _shape(kv, q, k)
        if kv == 0:
            effective = "eager_static_prefill_graph_cache"
            _require(
                s["operation"] == "prefill" and s["graph_bucket_k"] is None,
                "4090 prefill mismatch",
            )
        else:
            effective = (
                "graph_step"
                if k == 1
                else (
                    "graph_verify_exact_k" if q == k else "graph_verify_padded_q_lt_k"
                )
            )
            _require(
                s["operation"] == "decode"
                and s["graph_bucket_k"] == s["graph_width_k"] == k
                and s["checks"]["probe_replay_count"] == 1
                and s["checks"]["graph_input_equals_physical"] is True
                and s["fed_ids_sha256"] == s["input_ids_sha256"],
                "4090 replay mismatch",
            )
        _require(
            s.get("effective_mode") == effective
            and s.get("fixture_mode") == shape[0]
            and s["status"] == "ok"
            and s["warmup_calls"] == args["warmup"]
            and s["capacity_tokens"] == _CAP
            and s["observed_kv_end"] == s["observed_logical_end"] == kv + q
            and shape not in cells,
            "4090 summary mismatch",
        )
        raw = []
        for i, r in enumerate(trials[s["case_index"]]):
            _require(
                r["warmup"] is False
                and r["rep"] == i
                and r.get("effective_mode") == effective
                and r["k"] == s["graph_bucket_k"]
                and r["logical_end"] == kv + q
                and all(
                    r[f] == s[f]
                    for f in (
                        "request_id",
                        "op_id",
                        "operation",
                        "kv_before",
                        "logical_width",
                        "physical_width",
                        "capacity_tokens",
                        "input_ids_sha256",
                        "fed_ids_sha256",
                    )
                ),
                "4090 wall trial mismatch",
            )
            raw.append(_time(r["ms"]))
        timing = s["timings"][_CLOCK]
        _require(
            len(raw) == timing["n"] == args["reps"]
            and raw == timing["raw"]
            and fmean(raw) == timing["mean"],
            "4090 incomplete or inconsistent wall samples",
        )
        cells[shape] = raw
    return cells


def add_calibration(anchors):
    """Add both pinned panels before Anchors materializes cells; require all files."""

    def load(source, parse):
        name, digest = source
        path = anchors.D / "live_collection_20261211" / name
        _require(path.resolve() == path, f"unexpected calibration path: {path}")
        rows = [json.loads(line) for line in anchors._bytes(path, digest).splitlines()]
        return path.relative_to(anchors.root).as_posix(), parse(rows)

    orin = load(_ORIN, _orin)
    rtx = [load(source, _rtx) for source in _RTX]
    _require(rtx[0][1].keys() == rtx[1][1].keys(), "4090 replay panels differ")
    panels = [
        ("orin", "qwen3-0.6b", "pure_forward_orin_20261211", [orin]),
        ("4090", "qwen3-1.7b", "pure_forward_4090_30pt_20261211", rtx),
    ]
    # Never let sorting by evidence decide between same-geometry calibrations.
    existing = {key[:-1] for key in anchors._raw}
    for board, model, _, runs in panels:
        for shape in runs[0][1]:
            _require(
                (board, model, *shape, _CAP) not in existing,
                f"conflicting {board} grid cell: {shape}",
            )
    for board, model, evidence, runs in panels:
        for path, cells in runs:
            for shape, raw in cells.items():
                anchors._add(board, model, path, *shape, _CAP, evidence, raw)
