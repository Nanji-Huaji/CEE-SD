"""Paper rerun design invariants; no weights, torch, network or GPU required."""

from itertools import product

import pytest

from eval.worker import build_argv
from src.experiments.config import EvalDataset, EvalMode
from src.experiments.matrix import (
    build_matrix,
    build_rerun_matrix,
    llama_series,
    paper_table5_datasets,
    paper_table5_modes,
    paper_table5_series,
    qwen_1_5_series,
)


def semantics(c):
    return tuple(
        sorted(
            (k, v)
            for k, v in c.items()
            if k
            not in {
                "exp_name",
                "CUDA_VISIBLE_DEVICES",
            }
        )
    )


def keys(stage):
    configs = build_rerun_matrix(stage)
    distinct = {semantics(c) for c in configs}
    assert len(configs) == len(distinct)
    return distinct


def test_stage_membership_and_no_repeated_controls():
    main, plus, static, low = map(keys, ("main20", "cee-plus20", "static20", "lowbw"))
    assert list(map(len, (main, plus, static, low))) == [45, 9, 9, 90]
    core = keys("core")
    perf = keys("performance")
    assert len(core) == 63 and core == main | plus | static
    assert len(perf) == 153 and perf == core | low
    assert len(main | low) == 135
    assert keys("quality").isdisjoint(perf)
    main_axes = {
        (
            c["target_model"],
            c["eval_dataset"],
            c["eval_mode"],
            c["edge_cloud_bandwidth"],
        )
        for s in ("main20", "lowbw")
        for c in build_rerun_matrix(s)
    }
    assert main_axes == set(
        product(
            [s[-1] for s in paper_table5_series],
            paper_table5_datasets,
            paper_table5_modes,
            (20, 10, 5),
        )
    )
    with pytest.raises(ValueError, match="Unknown rerun stage"):
        build_rerun_matrix("typo")


@pytest.mark.parametrize("name", ["main", "cee-plus", "static"])
def test_46_references_are_opt_in_and_keep_matching_operating_points(name):
    ref = build_rerun_matrix(name + "46")
    assert all(
        c["edge_cloud_bandwidth"] == c["cloud_end_bandwidth"] == 46.0 for c in ref
    )
    assert all(c["min_bandwidth_mbps"] == 4.6 for c in ref)
    assert keys(name + "46").isdisjoint(keys("performance"))
    expected = {
        semantics(
            dict(
                c,
                edge_cloud_bandwidth=20.0,
                cloud_end_bandwidth=20.0,
                min_bandwidth_mbps=2.0,
            )
        )
        for c in ref
    }
    assert keys(name + "20") == expected


def test_default_sweep_matches_paper_and_only_sweep_accepts_overrides(monkeypatch):
    monkeypatch.delenv("EXP_GAMMA_SCHEDULE", raising=False)
    for level, suffix in product((1, 2), ("", "_LLAMA", "_QWEN15", "_QWEN3")):
        monkeypatch.delenv(f"CEESD_GAMMA{level}{suffix}", raising=False)
    assert {semantics(c) for c in build_matrix()} == keys("main20") | keys("lowbw")
    monkeypatch.setenv("EXP_GAMMA_SCHEDULE", "legacy")
    monkeypatch.setenv("CEESD_GAMMA1_LLAMA", "6")
    for c in build_matrix():
        assert c["gamma"] == 3
        if c["target_model"] == llama_series[-1] and c["eval_mode"] == EvalMode.ceesd:
            assert c["gamma1"] == 6


def test_missing_main_window_never_silently_downgrades_dssd(monkeypatch):
    from src.experiments.matrix import GAMMA_BY_MODE_BANDWIDTH

    monkeypatch.delitem(GAMMA_BY_MODE_BANDWIDTH["dist_split_spec"], 20.0)
    with pytest.raises(ValueError, match="dist_split_spec at 20 Mbps"):
        build_rerun_matrix("main20")
    monkeypatch.delitem(GAMMA_BY_MODE_BANDWIDTH, "dist_split_spec")
    with pytest.raises(ValueError, match="dist_split_spec at 20 Mbps"):
        build_rerun_matrix("main20")


def test_table_v_only_cee_uses_the_middle_checkpoint(monkeypatch):
    monkeypatch.delenv("EXP_GAMMA_SCHEDULE", raising=False)
    families = {
        target: (little, middle) for little, middle, target in paper_table5_series
    }
    for configs in (
        build_matrix(),
        build_rerun_matrix("main20") + build_rerun_matrix("lowbw"),
    ):
        for c in configs:
            little, middle = families[c["target_model"]]
            expected = middle if c["eval_mode"] == EvalMode.ceesd else little
            assert c["little_model"] == little
            assert c["draft_model"] == expected
            argv = build_argv(c)
            assert argv[argv.index("--draft_model") + 1] == expected


def test_operating_points_ignore_old_shell_overrides(monkeypatch):
    monkeypatch.setenv("EXP_GAMMA_SCHEDULE", "typo")
    monkeypatch.setenv("CEESD_GAMMA1_LLAMA", "999")
    monkeypatch.setenv("CEESD_GAMMA2", "not-an-int")
    for c in build_rerun_matrix("performance"):
        mode = EvalMode(c["eval_mode"])
        cap = 5 if c["target_model"] == qwen_1_5_series[-1] else 16
        bw = c["edge_cloud_bandwidth"]
        assert c["sample_seed"] == c["seed"] == 1234
        assert (c["eval_data_num"], c["num_shots"], c["max_tokens"]) == (80, 3, 128)
        assert c["random_sample"] and c["use_cuda_graph"] and c["use_stochastic_comm"]
        assert c["comm_bw_model"] == "fluid" and not c["use_early_stopping"]
        assert c["cloud_end_bandwidth"] == bw
        assert c["min_bandwidth_mbps"] == {20: 2.0, 10: 1.0, 5: 0.5}[bw]
        assert c["edge_end_bandwidth"] == 563 and c["comm_trace_mode"] == "static"
        assert (c["ntt_ms_edge_cloud"], c["ntt_ms_edge_end"], c["batch_delay"]) == (
            50,
            0.317,
            0.05,
        )
        assert c["num_samples_per_task"] == 1 and not c["use_precise"]
        assert c["model_source"] == "local" and c["model_dtype"] == "bf16"
        assert all(
            c[role + "_quantization"] == "none"
            for role in ("little", "draft", "target")
        )
        argv = build_argv(c)
        for field in (
            "edge_cloud_bandwidth",
            "cloud_end_bandwidth",
            "min_bandwidth_mbps",
            "gamma",
            "transfer_top_k",
        ):
            assert argv[argv.index("--" + field) + 1] == str(c[field])
        assert argv[:6] == [
            "--protocol",
            "paper_table5",
            "--comm_accounting",
            "honest",
            "--temp",
            "0.0",
        ]
        assert argv.count("--protocol") == 1
        assert ("--humaneval_generate_only" in argv) == (
            c["eval_dataset"] == EvalDataset.humaneval
        )
        if mode in (EvalMode.tridecoding, EvalMode.ceesd):
            assert c["gamma1"] == c["gamma2"] == cap
        for key, value in (("state_bw_scaling", "log"), ("state_latency_scaling", "centi")):
            flag = "--" + key
            if mode == EvalMode.ceesd:
                assert argv.count(flag) == 1
                assert argv[argv.index(flag) + 1] == c[key] == value
            else:
                assert flag not in argv and key not in c
        if mode == EvalMode.ceesd:
            assert c["use_rl_adapter"] and c["disable_rl_update"]
            for role in ("main", "little"):
                path = c[f"{role}_rl_path"]
                assert (
                    path.endswith("/latest.pth") and path == c[f"{role}_rl_best_path"]
                )
        else:
            assert not c["use_rl_adapter"]
        if mode in (EvalMode.dsd, EvalMode.dssd, EvalMode.tk_slt, EvalMode.cuhlm):
            gamma, k = {
                EvalMode.dsd: (3 if bw == 20 else 1, 0),
                EvalMode.dssd: (8, 0),
                EvalMode.tk_slt: (8, 320),
                EvalMode.cuhlm: (3, 300),
            }[mode]
            assert (c["gamma"], c["transfer_top_k"]) == (gamma, k)
        if mode == EvalMode.cuhlm:
            assert c["uncertainty_threshold"] == 0.08
        if mode == EvalMode.tridecoding:
            assert c["transfer_top_k"] == 1024


def test_extension_windows_and_executed_cuhlm_threshold():
    native = {
        c["eval_mode"]: c
        for c in build_rerun_matrix("main20")
        if c["target_model"] == llama_series[-1]
    }
    for c in build_rerun_matrix("cee-plus20"):
        assert (
            c["draft_model"] == llama_series[1] and c["target_model"] == llama_series[2]
        )
        assert not c["use_rl_adapter"]
        if c["eval_mode"] == EvalMode.cee_cuhlm:
            assert (c["gamma1"], c["gamma2"]) == (1, 1)
            assert c["draft_target_threshold"] == c["uncertainty_threshold"] == 0.08
            assert c["transfer_top_k"] == native[EvalMode.cuhlm]["transfer_top_k"]
            argv = build_argv(c)
            assert argv[argv.index("--draft_target_threshold") + 1] == "0.08"
        else:
            is_dsd = c["eval_mode"] == EvalMode.cee_dsd
            assert (c["gamma1"], c["gamma2"]) == ((1, 1) if is_dsd else (4, 3))
            assert c["transfer_top_k"] == 0
            assert (
                c["gamma1"] + 1 + c["gamma2"]
                == native[EvalMode.dsd if is_dsd else EvalMode.dssd]["gamma"]
            )


def test_fixed_five_alternative_is_separate_and_matched():
    static5, full5, main = keys("static5"), keys("full5"), keys("main20")
    assert len(static5) == 9 and len(full5) == 6
    assert len(static5 & keys("static20")) == 3
    assert full5.isdisjoint(main) and full5.isdisjoint(keys("core"))

    def pair(c):
        assert c["edge_cloud_bandwidth"] == c["cloud_end_bandwidth"] == 20.0
        return c["target_model"], c["eval_dataset"], c["gamma1"], c["gamma2"]

    controls = [
        c
        for c in build_rerun_matrix("main20")
        if c["target_model"] == qwen_1_5_series[-1] and c["eval_mode"] == EvalMode.ceesd
    ]
    assert {pair(c) for c in build_rerun_matrix("static5")} == {
        pair(c) for c in controls + build_rerun_matrix("full5")
    }


def test_quality_has_paired_target_prompts_stop_and_separate_denominator():
    quality = build_rerun_matrix("quality")
    assert len(quality) == 24
    for series, task in product(
        paper_table5_series, (EvalDataset.gsm8k, EvalDataset.cnndm)
    ):
        group = [
            c
            for c in quality
            if c["target_model"] == series[-1] and c["eval_dataset"] == task
        ]
        assert {c["eval_mode"] for c in group} == {
            EvalMode.autoregression,
            EvalMode.cuhlm,
            EvalMode.cee_cuhlm,
            EvalMode.ceesd,
        }
        for c in group:
            assert c["eval_data_num"] == 500 and c["seed"] == c["sample_seed"] == 1234
            assert c["max_tokens"] == (1024 if task == EvalDataset.gsm8k else 160)
            argv = build_argv(c)
            assert (
                argv[:2] == ["--protocol", "honest"] and "--use_early_stopping" in argv
            )
            assert "--disable_eos_stop" not in argv
            if c["eval_mode"] == "large":
                assert (
                    c["draft_model"] == series[0]
                )  # template selector, not loaded weights
            if c["eval_mode"] == EvalMode.cee_cuhlm:
                assert c["draft_target_threshold"] == c["uncertainty_threshold"] == 0.08
