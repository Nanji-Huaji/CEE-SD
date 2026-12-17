"""TEST ONLY: synthetic producer-v1 records, never benchmark observations."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import bench_edge_device as bench

CLI = Path(__file__).resolve().parents[1] / "benchmarks/device_latency/analyze_v1.py"
EVENT, WALL = bench.CLOCKS
CONFIG = "a" * 64
A = "NVIDIA GeForce RTX 4090"
B = "NVIDIA GeForce RTX 4060 Laptop GPU"


def fixture(run_id="a" * 32, device=A, prefix="/desktop", event=(2, 4, 8, 10), wall=(10, 20, 30, 80)):
    """One explicitly synthetic 320-token grid, using the working producer's row builders."""
    path = prefix + "/model"
    args = bench.arguments(["--model", path, "--output", prefix + "/test.jsonl", "--mode", "graph",
                            "--contexts", "320", "--lengths", "1,2", "--graph-sizes", "4,8",
                            "--validation-lengths", "1,1", "--warmup", "1", "--reps", "4"])
    rows = [dict(record_type="run_start", args=vars(args), unix_time=0,
                 source_sha256={f: "b" * 64 for f in ["bench_edge_device.py", "model_gpu.py", "graph_decode.py"]},
                 clock_scope="TEST ONLY", calibration_scope="TEST ONLY", validation_scope="TEST ONLY"),
            dict(record_type="device", device=device, total_memory_bytes=24 << 30, compute_capability=[8, 9],
                 cuda_runtime="12.4", torch_version="2.6.0+cu124", transformers_version="4.57.6",
                 free_memory_before_load_bytes=20 << 30, visible_devices="0", device_index=0),
            dict(record_type="model", model_path=path, model_class="LlamaForCausalLM", config_sha256=CONFIG,
                 dtype="torch.bfloat16", param_dtypes=["torch.bfloat16"], attention="sdpa",
                 hidden_states=True, batch_size=1, temperature=0.0)]
    for kind, op, k in bench.cases(args, 320):
        row = bench.base_row(320, "graph", 768, (kind, op, k))
        heldout = kind == "validation"
        seed = args.seed + 2 * 320 + heldout
        row.update(seed=seed, cache_class="StaticCache", captured_sizes=[1, 4, 8], last_argmax_id=42,
                   effective_mode="eager_static_prefill" if op == "prefill" else "graph_replay",
                   graph_bucket_k={"decode": 1, "verify": 4}.get(op),
                   input_ids_sha256=hashlib.sha256(f"TEST/{seed}/{op}/{k}".encode()).hexdigest(),
                   timings={EVENT: bench.summarize(event), WALL: bench.summarize(wall)})
        if heldout:
            row.update(steps=[dict(length=1, context_tokens=i, effective_mode="graph_replay", graph_bucket_k=1)
                              for i in (320, 321)], predicted_ms={EVENT: 12, WALL: 50},
                       prediction_unavailable_reason=None, observed_ms={EVENT: 10, WALL: 40},
                       timings={EVENT: bench.summarize([10] * 4), WALL: bench.summarize([40] * 4)})
        rows.append(row)
    rows.append(dict(record_type="run_end", counts={"ok": 4}, status="ok"))
    return [dict(schema=bench.SCHEMA, run_id=run_id, **row) for row in rows]


def write_run(tmp_path, rows, name="test-only.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(row, allow_nan=False) for row in rows) + "\n", encoding="utf-8")
    return path


def cli(*args, check=True):
    return subprocess.run([sys.executable, str(CLI), *map(str, args)], text=True,
                          capture_output=True, check=check)


def report(*args):
    return json.loads(cli(*args, "--json").stdout)


def test_single_device_links_per_process_metadata_and_summarizes_raw_by_clock(tmp_path):
    path = write_run(tmp_path, fixture())
    data = report("--run", "TinyLlama main r1", path)
    run, = data["runs"]
    assert data["pairs"] == []  # no results from the other device, not an OOM
    assert (run["name"], run["run_id"], run["device"]["device"], run["model"]["config_sha256"]) == (
        "TinyLlama main r1", "a" * 32, A, CONFIG)
    assert run["run_start"]["args"]["graph_sizes"] == [4, 8]
    assert [c["operation"] for c in run["calibration"]] == ["prefill", "decode", "verify"]
    row = run["calibration"][-1]
    assert (row["input_tokens"], row["graph_bucket_k"], row["capacity_tokens"]) == (2, 4, 768)
    assert row["timings"][EVENT] == dict(n=4, mean=6, median=6, q1=3.5, q3=8.5, iqr=5, mad=3)
    assert row["timings"][WALL] == dict(n=4, mean=35, median=25, q1=17.5, q3=42.5, iqr=25, mad=10)


def test_heldout_prediction_is_separate_and_percentage_uses_observed_denominator(tmp_path):
    path = write_run(tmp_path, fixture())
    run, = report("--run", "test", path)["runs"]
    held, = run["validation"]
    assert held["input_tokens"] == 2  # same length as calibration.verify, different IDs / sequence
    assert held["input_ids_sha256"] != run["calibration"][-1]["input_ids_sha256"]
    assert held["score"][EVENT] == dict(observed_ms=10, predicted_ms=12, pct_of_observed=120, ape_pct=20)
    assert held["score"][WALL] == dict(observed_ms=40, predicted_ms=50, pct_of_observed=125, ape_pct=25)


def test_interrupted_run_distinguishes_recorded_oom_from_missing_planned_cells(tmp_path):
    rows = fixture()[:5]  # header, prefill, failed decode; no verify, validation or end
    rows[-1].update(bench.base_row(320, "graph", 768, ("calibration", "decode", 1)),
                    status="oom", error="TEST ONLY: not enough memory", failure_stage="cell")
    run, = report("--run", "partial", write_run(tmp_path, rows))["runs"]
    assert run["run_end"] is None
    assert [(r["operation"], r["status"]) for r in run["calibration"]] == [("prefill", "ok"), ("decode", "oom")]
    assert run["calibration"][1]["timings"] == {}
    assert [(r["operation"], r["status"]) for r in run["missing"]] == [("verify", "missing"), ("cached_sequence", "missing")]


def pair_report(tmp_path, laptop_rows):
    desktop = write_run(tmp_path, fixture(), "desktop.jsonl")
    laptop = write_run(tmp_path, laptop_rows, "laptop.jsonl")
    return report("--pair", "matched run", desktop, laptop)


def test_pair_is_per_operation_and_clock_using_config_not_system_paths(tmp_path):
    other = fixture("b" * 32, B, "C:/another/directory", (12,) * 4, (100,) * 4)
    data = pair_report(tmp_path, other)
    assert len(data["runs"]) == 2
    pair, = data["pairs"]
    verify, = (c for c in pair["cells"] if c["operation"] == "verify")
    assert verify["status"] == "matched"
    assert verify["ratio_4060_over_4090"] == {EVENT: 2, WALL: 4}
    assert verify["last_argmax_ids"] == [42, 42]


@pytest.mark.parametrize("section, field, value", [
    ("model", "config_sha256", "f" * 64), ("model", "batch_size", 2),
    ("model", "dtype", "torch.float16"), ("model", "hidden_states", False), ("model", "attention", "eager"),
    ("device", "torch_version", "2.5.1"), ("device", "cuda_runtime", "12.8"),
    ("device", "transformers_version", "4.57.5"), ("args", "graph_sizes", [4, 16]),
    ("args", "smoke", True), ("run_start", "source_sha256", {f: "e" * 64 for f in ["model_gpu.py", "bench_edge_device.py", "graph_decode.py"]}),
    ("verify", "input_ids_sha256", "d" * 64), ("verify", "cached_tokens_before", 321),
    ("verify", "capacity_tokens", 512), ("verify", "graph_bucket_k", 8),
    ("verify", "effective_mode", "eager_static_fallback"), ("verify", "captured_sizes", [1, 4]),
])
def test_incompatible_measurement_key_withholds_ratios_and_names_difference(tmp_path, section, field, value):
    rows = fixture("b" * 32, B)
    if section == "args":
        row = rows[0]["args"]
    else:
        row = next(r for r in rows if r["record_type"] == section or r.get("operation") == section)
    row[field] = value
    pair, = pair_report(tmp_path, rows)["pairs"]
    verify, = (c for c in pair["cells"] if c["operation"] == "verify")
    assert verify["status"] == "setting_mismatch"
    assert field in verify["mismatches"]
    assert verify["ratio_4060_over_4090"] is None


def test_different_final_argmax_is_flagged_not_called_exact_or_ratioed(tmp_path):
    rows = fixture("b" * 32, B)
    rows[5]["last_argmax_id"] = 43
    pair, = pair_report(tmp_path, rows)["pairs"]
    verify, = (c for c in pair["cells"] if c["operation"] == "verify")
    assert verify["status"] == "argmax_mismatch"
    assert verify["last_argmax_ids"] == [42, 43]
    assert verify["ratio_4060_over_4090"] is None


def test_pair_checks_devices_from_headers_not_filenames_or_names(tmp_path):
    p = write_run(tmp_path, fixture(), "desktop.jsonl")
    q = write_run(tmp_path, fixture("b" * 32, A), "4060-laptop.jsonl")
    result = cli("--pair", "desktop and laptop", p, q, check=False)
    assert result.returncode == 2 and "4060" in result.stderr


def test_markdown_displays_ctx_slice_clock_spread_and_validation_denominator(tmp_path):
    rows = fixture()
    rows[0]["args"]["contexts"] = [64, 320]  # requested but unobserved 64 must not leak into slice
    path = write_run(tmp_path, rows)
    result = cli("--run", "test main", path, "--context", 320).stdout
    assert "# Edge forwards" in result and "test main" in result
    assert "No cross-device pair supplied" in result
    assert "median / IQR / MAD" in result and "6.0000 / 5.0000 / 3.0000" in result
    assert "pred as % observed" in result and "| 10.0000 | 12.0000 | 120.00 | 20.00 |" in result
    assert "| 64 |" not in result
    assert not report("--run", "test main", path, "--context", 320)["runs"][0]["missing"]


@pytest.mark.parametrize("duplicate", ["name", "run_id"])
def test_copied_process_or_ambiguous_label_is_not_a_repeat(tmp_path, duplicate):
    p = write_run(tmp_path, fixture(), "r1.jsonl")
    q = write_run(tmp_path, fixture("b" * 32 if duplicate == "name" else "a" * 32), "r2.jsonl")
    result = cli("--run", "r1", p, "--run", "r1" if duplicate == "name" else "r2", q, check=False)
    assert result.returncode == 2 and f"duplicate {duplicate}" in result.stderr


@pytest.mark.parametrize("row, field, value", [(2, "config_sha256", None), (3, "input_ids_sha256", ""),
                                              (3, "last_argmax_id", None)])
def test_success_requires_identifiers_and_observed_last_argmax(tmp_path, row, field, value):
    rows = fixture()
    rows[row][field] = value
    result = cli("--run", "unidentified", write_run(tmp_path, rows), "--json", check=False)
    assert result.returncode == 2 and field in result.stderr


def test_new_process_runs_are_not_pooled_and_disagreeing_last_argmax_is_flagged(tmp_path):
    r1 = write_run(tmp_path, fixture(), "r1.jsonl")
    rows = fixture("b" * 32, event=(20,) * 4)
    rows[5]["last_argmax_id"] = 44
    r2 = write_run(tmp_path, rows, "r2.jsonl")
    report_data = report("--run", "main r1", r1, "--run", "new process r2", r2)
    assert [r["calibration"][-1]["timings"][EVENT]["median"] for r in report_data["runs"]] == [6, 20]
    flag, = report_data["same_device_argmax_flags"]
    assert flag["operation"] == "verify" and flag["observations"] == [
        {"run": "main r1", "line": 6, "last_argmax_id": 42},
        {"run": "new process r2", "line": 6, "last_argmax_id": 44}]


@pytest.mark.parametrize("problem, expected", [("foreign", bench.SCHEMA), ("changed_id", "run_id"),
    ("model_before_device", "model before device"), ("bad_median", "median inconsistent"), ("duplicate", "duplicate cell")])
def test_ambiguous_or_unrelated_rows_are_never_guessed(tmp_path, problem, expected):
    rows = fixture()
    if problem == "foreign":
        rows[3] = {"schema": "some.other.experiment", "latency": 999}
    elif problem == "changed_id":
        rows[4]["run_id"] = "b" * 32
    elif problem == "model_before_device":
        rows[1], rows[2] = rows[2], rows[1]
    elif problem == "bad_median":
        rows[4]["timings"][WALL]["median"] = 999
    else:
        rows.insert(5, rows[4])
    result = cli("--run", "invalid", write_run(tmp_path, rows), "--json", check=False)
    assert result.returncode == 2 and expected in result.stderr and not result.stdout


def test_no_prediction_is_not_zero_error_and_failed_pair_is_not_ratioed(tmp_path):
    rows = fixture("b" * 32, B)
    rows[4].update(bench.base_row(320, "graph", 768, ("calibration", "decode", 1)), status="oom",
                   error="TEST ONLY: simulated failure", failure_stage="cell")
    rows[6].update(predicted_ms=None, prediction_unavailable_reason="missing successful calibration for a held-out length")
    rows.pop()  # no run_end; remove a planned verify so OOM and missing coexist
    del rows[5]
    data = pair_report(tmp_path, rows)
    right = data["runs"][1]
    assert right["validation"][0]["score"][EVENT] == dict(observed_ms=10, predicted_ms=None, pct_of_observed=None, ape_pct=None)
    cells = {c["operation"]: c for c in data["pairs"][0]["cells"]}
    assert (cells["decode"]["right_status"], cells["verify"]["right_status"]) == ("oom", "missing")
    assert cells["decode"]["ratio_4060_over_4090"] is cells["verify"]["ratio_4060_over_4090"] is None
