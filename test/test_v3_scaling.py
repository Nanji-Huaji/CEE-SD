"""Exercise the paper worker's actual decoder arguments without loading an LLM."""

import json

import pytest

from eval.worker import build_argv
from src import utils
from src.experiments.matrix import build_rerun_matrix
from src.rl_adapter import RLNetworkAdapter


def test_wan20_policy_state_matches_fluid_v3_training(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "model_zoo", lambda args: None)
    configs = [c for c in build_rerun_matrix("main20") if c["use_rl_adapter"]]
    assert len(configs) == 9
    for c in configs:
        args = utils.parse_arguments(build_argv(dict(c, exp_name=str(tmp_path))))
        assert args.temp == 0 and args.disable_rl_update
        # Only the state is under test. Do not open, modify or require real weights.
        adapter = RLNetworkAdapter(
            args,
            model_path=str(tmp_path / "unused.pth"),
            device="cpu",
            frozen=True,
            init_strategy="fresh",
            init_seed=17,
        )
        for bw, ntt, expected in (
            (args.edge_cloud_bandwidth, args.ntt_ms_edge_cloud, (0.440676, 0.5)),
            (args.edge_end_bandwidth, args.ntt_ms_edge_end, (0.91696036, 0.00317)),
        ):
            adapter.select_config(bw, ntt, [0.5], 1.0, "gsm8k", training=False)
            assert adapter.state_history[-1][:2] == pytest.approx(expected, abs=1e-6)


def test_gamma_sweep_uses_same_frozen_policy_and_never_pools_old_cells(tmp_path):
    from scripts import gamma_sweep

    args = gamma_sweep.parse_args(["--modes", "ceesd", "--gammas", "16"])
    (cell,) = gamma_sweep.build_configs(args)
    assert (cell["state_bw_scaling"], cell["state_latency_scaling"]) == ("log", "centi")
    for role in ("main", "little"):
        assert cell[f"{role}_rl_best_path"] == cell[f"{role}_rl_path"]
    previous = {k: v for k, v in cell.items() if not k.startswith("state_")}
    data = [
        dict(status="success", config=c, result={"throughput": 1.0})
        for c in (previous, cell)
    ]
    summary = tmp_path / "sweep.json"
    summary.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="缩放"):
        gamma_sweep.load_cells(summary)
