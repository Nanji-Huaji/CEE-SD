"""Offline regression tests for the paired GPU experiment report."""

from pathlib import Path

import pytest

from tools.arp_gpu_report import check_run, compare, paired

WEIGHTS = ("rl_main", "rl_little", "acc_head_small_draft", "acc_head_draft_target")


def run_data(arm, scaling=None):
    predictor = "fit.json" if arm == "fit" else "head"
    argv = (
        f"--exp_name {arm} --arp_predictor {predictor} --eval_data_num 32 "
        "--sample_seed 1241 --disable_rl_update --use_cuda_graph"
    ).split()
    if scaling is not None:
        bw, latency = scaling
        argv += ["--state_bw_scaling", bw, "--state_latency_scaling", latency]
    inputs = dict(arm=arm, argv=argv, gpu="GPU", capacity=608, torch="2.6", cuda="12.4")
    metrics = dict(
        eval_mode="adaptive_tridecoding",
        target_model="target",
        rl_arp_summary=False,
        checkpoints={k: dict(source="manifest", sha256=k) for k in WEIGHTS},
    )
    return inputs, metrics


@pytest.mark.parametrize("arm", ["collect", "head", "fit", "target"])
@pytest.mark.parametrize(
    "legacy, bw, latency", [(False, "log", "centi"), (True, "linear", "linear")]
)
def test_experiment_records_v3_scaling(tmp_path, monkeypatch, arm, legacy, bw, latency):
    from src import utils
    from tools.arp_gpu_experiment import LITTLE, MAIN, arguments, build_parser

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(utils, "model_zoo", lambda args: None)
    for role, pair in (("main", MAIN), ("little", LITTLE)):
        ckpt = tmp_path / "checkpoints/rl" / role / pair / "latest.pth"
        ckpt.parent.mkdir(parents=True)
        ckpt.touch()
    cli = [arm, "--out", "run"]
    if arm == "fit":
        cli += ["--predictor", "fit.json"]
    if legacy:
        cli.append("--legacy-linear")
    args, argv = arguments(build_parser().parse_args(cli))
    assert args.temp == 0
    if arm == "target":
        assert "--state_bw_scaling" not in argv and "--state_latency_scaling" not in argv
    else:
        assert (args.state_bw_scaling, args.state_latency_scaling) == (bw, latency)
        assert argv[argv.index("--state_bw_scaling") + 1] == bw
        assert argv[argv.index("--state_latency_scaling") + 1] == latency


def test_ab_eval_command_uses_v3_scaling():
    script = (Path(__file__).resolve().parents[1] / "tools/arp_ab.sh").read_text()
    lines = script.replace("\\\n", "").splitlines()
    argv = next(line.split() for line in lines if "eval/eval_gsm8k.py" in line)
    assert argv[argv.index("--state_bw_scaling") + 1] == "log"
    assert argv[argv.index("--state_latency_scaling") + 1] == "centi"
    assert argv[argv.index("--temp") + 1] == "0"


def test_target_requires_both_correct_arm_and_mode():
    base = run_data("collect", ("log", "centi"))
    inputs, metrics = run_data("head")
    inputs.update(arm="target", argv=[])
    with pytest.raises(ValueError, match="wrong experiment"):
        check_run("target", inputs, metrics, *base)
    metrics["eval_mode"] = "target_only"
    check_run("target", inputs, metrics, *base)
    inputs["arm"] = "head"
    with pytest.raises(ValueError, match="wrong experiment"):
        check_run("target", inputs, metrics, *base)


def test_report_treats_missing_scaling_as_legacy_linear():
    base = run_data("collect")
    check_run("fit1", *run_data("fit", ("linear", "linear")), *base)


@pytest.mark.parametrize("arm", ["head", "fit"])
@pytest.mark.parametrize("scaling", [None, ("linear", "centi"), ("log", "linear")])
def test_report_rejects_changed_state_scaling(arm, scaling):
    base = run_data("collect", ("log", "centi"))
    with pytest.raises(ValueError, match="state scaling"):
        check_run(arm + "1", *run_data(arm, scaling), *base)


def test_fit_can_change_predictor_but_not_graph_mode():
    base = run_data("collect", ("log", "centi"))
    inputs, metrics = run_data("fit", ("log", "centi"))
    check_run("fit2", inputs, metrics, *base)
    inputs["argv"].remove("--use_cuda_graph")
    with pytest.raises(ValueError, match="decoding settings"):
        check_run("fit2", inputs, metrics, *base)


@pytest.mark.parametrize("key", WEIGHTS)
def test_changed_checkpoint_digest_is_rejected(key):
    inputs, metrics = run_data("head")
    metrics["checkpoints"][key]["sha256"] = "changed"
    with pytest.raises(ValueError, match=key):
        check_run("head1", inputs, metrics, *run_data("collect"))


def test_compare_reports_first_different_token_and_truncated_tail():
    a = [dict(index=i, gen_ids=[1, 2, 3]) for i in (7, 13, 21)]
    b = [a[0], dict(index=13, gen_ids=[1, 9, 8]), dict(index=21, gen_ids=[1, 2])]
    assert compare(a, b) == {
        "identical": 1,
        "first_diff": {13: [1, 2, 9], 21: [2, 3, None]},
    }


def test_paired_pools_tokens_and_time_across_questions_and_orders():
    def rows(t1, t2):
        return [
            dict(gen_ids=[1] * n, time=t, wall_time=t + 1, target_forward_times=r)
            for n, t, r in [(2, t1, 1), (6, t2, 2)]
        ]

    runs = dict(
        head1=rows(1, 3), fit1=rows(0.5, 1.5), fit2=rows(2.5, 3.5), head2=rows(5, 7)
    )
    result = paired(runs, 2)
    assert result["decode_tps"]["head"] == 16 / 16
    assert result["decode_tps"]["fit"] == 16 / 8
    assert result["decode_tps"]["question_bootstrap_95_pct"] == [100, 100]
    assert result["protocol_tps"]["fit"] == pytest.approx(16 / 12)
    assert result["tokens_per_round"]["head"] == pytest.approx(16 / 6)
