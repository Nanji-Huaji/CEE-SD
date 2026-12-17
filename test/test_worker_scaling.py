"""eval.worker 命令行构造：温度只能出现一次，缺省仍为 0.0。"""

from eval.worker import build_argv

BASE = {
    "eval_dataset": "eval/eval_gsm8k.py",
    "exp_name": "worker/scaling",
    "draft_model": "qwen/Qwen3-1.7B",
    "target_model": "Qwen/Qwen3-14B",
    "little_model": "qwen/Qwen3-0.6B",
}


def temp_values(argv):
    return [argv[i + 1] for i, arg in enumerate(argv) if arg == "--temp"]


def test_default_temp_is_one_zero_flag():
    argv = build_argv(BASE)
    assert temp_values(argv) == ["0.0"]


def test_zero_temp_from_config_is_not_duplicated():
    argv = build_argv({**BASE, "temp": 0.0})
    assert temp_values(argv) == ["0.0"]


def test_nonzero_temp_replaces_default_instead_of_appending():
    argv = build_argv({**BASE, "temp": 0.7})
    assert temp_values(argv) == ["0.7"]


def test_sampling_params_pass_through_once():
    argv = build_argv({**BASE, "temp": 0.7, "top_k": 50, "top_p": 0.9, "seed": 4321})
    assert temp_values(argv) == ["0.7"]
    assert argv[argv.index("--top_k") + 1] == "50"
    assert argv[argv.index("--top_p") + 1] == "0.9"
    assert argv[argv.index("--seed") + 1] == "4321"


def test_state_scaling_flags_pass_through():
    argv = build_argv(
        {**BASE, "state_bw_scaling": "log", "state_latency_scaling": "centi"}
    )
    assert argv.count("--state_bw_scaling") == 1
    assert argv[argv.index("--state_bw_scaling") + 1] == "log"
    assert argv.count("--state_latency_scaling") == 1
    assert argv[argv.index("--state_latency_scaling") + 1] == "centi"
